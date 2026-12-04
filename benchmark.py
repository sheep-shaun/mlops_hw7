import argparse
import csv
import ctypes
import json
import os
import platform
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean, median, quantiles
from threading import Barrier, Event
from urllib.error import URLError
from urllib.request import Request, urlopen

MODEL = "Qwen3.5-0.8B"
CONFIGS = (
    ("q4_f16", "Q4_K_M", "f16"),
    ("q4_q8", "Q4_K_M", "q8_0"),
    ("q8_f16", "Q8_0", "f16"),
)
CASES = (
    ("base", "short", 128, 1),
    ("long", "long", 128, 1),
    ("generation_512", "short", 512, 1),
    ("parallel_2", "short", 128, 2),
    ("parallel_3", "short", 128, 3),
)
TEMPERATURE = 0
PORT = 18179

CHAT_TEMPLATE = (
    "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
TASK = (
    "\nContinue with a numbered list of 600 short observations about the park. "
    "Start at 1 and place each observation on its own line."
)
SHORT = (
    "This is a field notebook from a city park on a sunny morning. There are oak trees "
    "near the north path and shallow ponds near the south entrance. People walk their "
    "dogs, ride bicycles, and stop on benches. Sparrows gather where the grass meets "
    "the path. A gardener checks the flower beds. Each observation should describe "
    "one small detail in plain English."
)
FIELD_NOTES = "\n".join(
    f"Field note {i:03d}: a visitor followed the gravel path past the pond and watched "
    "two ducks swim around the small island under the oak trees."
    for i in range(1, 101)
)
PROMPTS = {
    "short": CHAT_TEMPLATE.format(text=SHORT + TASK),
    "long": CHAT_TEMPLATE.format(text=f"{SHORT}\n{FIELD_NOTES}{TASK}"),
}


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    return urlopen(req, timeout=180)


def query(path, data=None):
    with request(path, data) as response:
        return json.load(response)


@contextmanager
def serve(command, log_path):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LLAMA_ARG_")
    }
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if query("/health")["status"] == "ok":
                        break
                except URLError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"llama-server did not start. See {log_path}")
            yield proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def rss_mib(pid, proc_pidinfo):
    # PROC_PIDTASKINFO returns the resident size in bytes in the second field.
    info = (ctypes.c_uint64 * 12)()
    size = proc_pidinfo(
        pid, 4, ctypes.c_uint64(0), ctypes.byref(info), ctypes.sizeof(info)
    )
    if size != ctypes.sizeof(info):
        raise OSError(ctypes.get_errno(), "proc_pidinfo")
    return info[1] / 2**20


def peak_rss(pid, finished):
    proc_pidinfo = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
    peak = rss_mib(pid, proc_pidinfo)
    while not finished.wait(0.05):
        peak = max(peak, rss_mib(pid, proc_pidinfo))
    return max(peak, rss_mib(pid, proc_pidinfo))


def completion(tokens, output, slot, barrier):
    data = {
        "prompt": tokens,
        "n_predict": output,
        "temperature": TEMPERATURE,
        "seed": 7,
        "stream": True,
        "ignore_eos": True,
        "cache_prompt": True,
        "id_slot": slot,
    }
    barrier.wait(timeout=10)
    started = time.perf_counter()
    first = last = None
    with request("/completion", data) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            stamp = time.perf_counter()
            event = json.loads(line[6:])
            if event["tokens"]:
                if first is None:
                    first = stamp
                last = stamp
            if event["stop"]:
                ended = stamp
                break
        else:
            raise RuntimeError("Completion stream ended early")

    timings = event["timings"]
    generated = event["tokens_predicted"]
    if (
        event["truncated"]
        or generated != output
        or first is None
        or event["id_slot"] != slot
        or timings["prompt_n"] + timings["cache_n"] != len(tokens)
    ):
        raise RuntimeError(f"Unexpected completion: {event}")
    return (
        started,
        ended,
        {
            "slot": slot,
            "output_tokens": generated,
            "cached_tokens": timings["cache_n"],
            "prefill_ms": timings["prompt_ms"],
            "ttft_ms": (first - started) * 1000,
            "tpot_ms": (last - first) * 1000 / (generated - 1),
            "latency_ms": (ended - started) * 1000,
            "decode_tok_s": timings["predicted_per_second"],
            "e2e_tok_s": generated / (ended - started),
        },
    )


def wave(pid, tokens, output, parallel, phase):
    if phase == 1:
        for slot in range(parallel):
            query(f"/slots/{slot}?action=erase", {})

    barrier = Barrier(parallel)
    finished = Event()
    with ThreadPoolExecutor(max_workers=parallel + 1) as pool:
        peak = pool.submit(peak_rss, pid, finished)
        tasks = [
            pool.submit(completion, tokens, output, slot, barrier)
            for slot in range(parallel)
        ]
        try:
            measurements = [task.result() for task in tasks]
        finally:
            finished.set()
    started, ended, rows = zip(*measurements)
    elapsed = max(ended) - min(started)
    throughput = sum(row["output_tokens"] for row in rows) / elapsed
    rss = peak.result()
    for row in rows:
        if (row["cached_tokens"] == 0) != (phase == 1):
            raise RuntimeError(
                f"Unexpected cache usage in phase {phase}: {row['cached_tokens']} tokens"
            )
        row.update(rss_mib=rss, total_tok_s=throughput)
    return rows


def hardware():
    data = json.loads(
        subprocess.check_output(["system_profiler", "SPHardwareDataType", "-json"])
    )
    info = data["SPHardwareDataType"][0]
    return {
        "os": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "chip": info["chip_type"],
        "ram": info["physical_memory"],
    }


def run(server, models, results, log_dir, repeats):
    results.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(
        [server, "--version"], capture_output=True, text=True, check=True
    )
    version_info = (version.stdout + version.stderr).strip().splitlines()
    flags = [
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--device",
        "none",
        "-ngl",
        "0",
        "-fit",
        "off",
        "-t",
        "8",
        "-tb",
        "8",
        "-np",
        "3",
        "-c",
        "12288",
        "-b",
        "2048",
        "-ub",
        "512",
        "-fa",
        "on",
        "--no-kv-unified",
        "--cache-ram",
        "0",
        "--no-context-shift",
        "--slots",
        "--slot-save-path",
        str(log_dir),
    ]
    conditions = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "engine": "llama-server",
        "version": next(
            line.removeprefix("version: ")
            for line in version_info
            if line.startswith("version: ")
        ),
        "hardware": hardware(),
        "model": MODEL,
        "repeats": repeats,
        "temperature": TEMPERATURE,
        "flags": flags,
        "configs": {},
    }
    all_rows = []
    token_lists = None
    for config, quant, kv in CONFIGS:
        model = models / f"{MODEL}-{quant}.gguf"
        conditions["configs"][config] = {
            "quant": quant,
            "kv": kv,
            "file": str(model),
        }
        command = [server, *flags, "-m", str(model), "-ctk", kv, "-ctv", kv]
        with serve(command, log_dir / f"{config}.log") as pid:
            tokens = {
                name: query("/tokenize", {"content": text, "add_special": True})[
                    "tokens"
                ]
                for name, text in PROMPTS.items()
            }
            if not (
                85 <= len(tokens["short"]) <= 120
                and 2000 <= len(tokens["long"]) <= 3968
            ):
                raise RuntimeError(
                    f"Unexpected prompt lengths: {[len(xs) for xs in tokens.values()]}"
                )
            if token_lists is not None and tokens != token_lists:
                raise RuntimeError("These models tokenize the prompts differently")
            token_lists = tokens
            wave(pid, tokens["short"], 16, 1, 1)

            order = random.Random(7)
            for repeat in range(1, repeats + 1):
                for case, prompt, output, parallel in order.sample(CASES, len(CASES)):
                    phases = (1, 2, 3) if case == "long" else (1,)
                    for phase in phases:
                        rows = wave(pid, tokens[prompt], output, parallel, phase)
                        for row in rows:
                            all_rows.append(
                                {
                                    "config": config,
                                    "case": case,
                                    "repeat": repeat,
                                    "phase": phase,
                                    "input_tokens": len(tokens[prompt]),
                                    "parallel": parallel,
                                    **row,
                                }
                            )
                    print(f"{config} {repeat}/{repeats} {case}", flush=True)

    conditions["input_tokens"] = {name: len(ids) for name, ids in token_lists.items()}
    (results / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n")
    with (results / "requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


def summarize(results):
    with (results / "requests.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    conditions = json.loads((results / "conditions.json").read_text())
    host = conditions["hardware"]
    hardware_label = ", ".join(
        host[key] for key in ("chip", "ram", "os") if key in host
    )

    def values(group, key):
        return [float(row[key]) for row in group]

    def pair(group, key):
        sample = values(group, key)
        return f"{mean(sample):.2f} / {median(sample):.2f}"

    lines = [
        "# Результаты замеров",
        "",
        f"{conditions['model']}, {conditions['engine']} {conditions['version'].removeprefix('version: ')}, {hardware_label}.",
        "",
        (
            "Парные значения метрик приведены как среднее / медиана. "
            "Параметры запуска в [conditions.json](conditions.json)."
        ),
        "",
    ]
    for config, quant, kv in CONFIGS:
        lines += [
            f"## Веса {quant}, KV {kv}",
            "",
            f"Файл `{Path(conditions['configs'][config]['file']).name}`.",
            "",
            (
                "| Опыт | Вход | Выход | Запросов сразу | Волн / запросов | Токенов из кеша | TTFT, мс | TPOT, мс | "
                "Полная, мс | Decode, ток/с | E2E, ток/с | p50 / p95 полной, мс | Всего, ток/с | Пик RSS, МиБ |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for case, _, _, _ in CASES:
            phases = (1, 2, 3) if case == "long" else (1,)
            for phase in phases:
                group = [
                    r
                    for r in rows
                    if (r["config"], r["case"], r["phase"])
                    == (config, case, str(phase))
                ]
                waves = [r for r in group if r["slot"] == "0"]
                first = group[0]
                label = f"long #{phase}" if case == "long" else case
                latency = values(group, "latency_ms")
                p = (
                    f"{median(latency):.2f} / {quantiles(latency, n=100, method='inclusive')[94]:.2f}"
                    if int(first["parallel"]) > 1
                    else "-"
                )
                cached = sorted({int(row["cached_tokens"]) for row in group})
                cached_display = (
                    str(cached[0]) if len(cached) == 1 else f"{cached[0]}–{cached[-1]}"
                )
                cells = [
                    label,
                    first["input_tokens"],
                    first["output_tokens"],
                    first["parallel"],
                    f"{len(waves)} / {len(group)}",
                    cached_display,
                    *[
                        pair(group, key)
                        for key in (
                            "ttft_ms",
                            "tpot_ms",
                            "latency_ms",
                            "decode_tok_s",
                            "e2e_tok_s",
                        )
                    ],
                    p,
                    pair(waves, "total_tok_s"),
                    pair(waves, "rss_mib"),
                ]
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (results / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Regenerate summary.md without running inference",
    )
    args = parser.parse_args()
    if not args.summarize:
        if args.repeats < 3:
            parser.error("--repeats must be at least 3")
        run(args.server, args.models, args.results, Path(".runtime"), args.repeats)
    summarize(args.results)


if __name__ == "__main__":
    main()
