"""Replay archived results locally or run the pinned benchmarks inside the A5 image."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from analysis import records
from prepare import ROOT, DG, LOCK, SOURCES, sha, verify

CASES = ("B", "M", "S", "MS")
STUDIES = ("e2e", "op")
OPERATORS = ("ep4", "ep8", "cp4", "cp2", "cp1")
SECOND_PASS = [
    "--rows",
    "65536",
    "32768",
    "16384",
    "8192",
    "4096",
    "1024",
    "--rounds",
    "5",
    "--pairs",
    "24",
    "--warmup",
    "5",
]
PROFILE = dict(
    AFD_MBT="8192",
    AFD_MAX_MBT="8192",
    NATIVE_MBT="4096",
    AFD_STEPS="120",
    AFD_INITIAL_GIB="4",
    AFD_MARGIN_GIB="4",
    AFD_DG_MERGE_LIMIT="4",
    INPUT_LEN="4096",
    DP_INPUT_LENS="",
    DP_BATCH_SIZES="",
    MAX_JOBS="4",
)
IDLE_SECONDS = 300
MODEL_HASHES = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
}


def check(condition, error):
    if not condition:
        raise RuntimeError(error)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def idle():
    proc = subprocess.run(
        ["npu-smi", "info"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    check(proc.returncode == 0, proc.stdout[-1200:])
    return proc.stdout.count("No running processes found in NPU") == 8


def wait_for_idle():
    start = None
    last = None
    print("Waiting for all 8 NPUs to be idle for 300s", flush=True)
    while True:
        empty = idle()
        now = time.monotonic()
        if last is not None and now - last > 20:
            start = None
        last = now
        if not empty:
            if start is not None:
                print("Busy, resetting idle interval", flush=True)
            start = None
        elif start is None:
            start = now
            print("8 idle devices observed", flush=True)
        elif now - start >= IDLE_SECONDS and idle():
            return
        time.sleep(5)


def check_model(model):
    for name, digest in MODEL_HASHES.items():
        check(
            sha((model / name).read_bytes()) == digest,
            f"Unexpected model file {model / name}",
        )
    shards = set(read(model / "model.safetensors.index.json")["weight_map"].values())
    check(
        len(shards) == 48 and all((model / name).stat().st_size > 8 for name in shards),
        "Need all 48 Flash 1017 shards",
    )
    print("MODEL_OK", model, flush=True)


def verify_copy(src, case):
    # Build output is intentionally untracked. Compare every pinned input.
    pristine = SOURCES / case
    for p in pristine.rglob("*"):
        if p.is_file():
            other = src / p.relative_to(pristine)
            check(
                other.read_bytes() == p.read_bytes(),
                f"Changed build input {other}. Use a new TRIAL.",
            )


def execute(directory, label, args, env, device=False):
    if device:
        check(idle(), "NPU occupied between stages. Resume this TRIAL when idle.")
    log = directory / (label + "-" + str(time.time_ns()) + ".log")
    print("START", directory.name, *args, "log", log, flush=True)
    with log.open("w") as out:
        proc = subprocess.run(
            ["bash", *args],
            cwd=directory,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    text = log.read_text(errors="replace")
    if proc.returncode:
        print(text[-5500:], file=sys.stderr)
        raise RuntimeError(f"{label} exited {proc.returncode}. See {log}")
    print("SUCCESS", label, flush=True)
    return text


def field(text, key):
    values = [
        s.removeprefix(key + "=") for s in text.splitlines() if s.startswith(key + "=")
    ]
    check(len(values) == 1, f"Expected one {key}, found {values}")
    return Path(values[0])


def build(work, choices, env):
    for case in choices:
        dest = work / case
        state = dest / "built.json"
        if dest.exists():
            verify_copy(dest, case)
        else:
            shutil.copytree(SOURCES / case, dest)
        if state.exists():
            check(
                read(state)["commit"] == LOCK[case]["commit"],
                "Different build. Use another TRIAL.",
            )
            print("REUSE", case, flush=True)
            continue
        data = dict(commit=LOCK[case]["commit"])
        if case == "op":
            log = execute(dest, "build", [str(DG / "build_sweep.sh")], env)
            check(
                "BS_BUILD_OK 65536" in log and "ASYNC_BUILD_OK" in log,
                "Missing 64K build confirmation",
            )
            data["BS_BUILD"] = str(field(log, "BS_BUILD"))
        elif case != "native":
            log = execute(
                dest,
                "build",
                ["afd_va035_offline.sh", "build", "inside"],
                dict(env, AFD_RUN_ROOT=str(dest / "runs")),
            )
            check(
                "ASYNC_BUILD_OK" in log
                and "BUILD_OK DG max_mbt=8192 rows_per_slot=4096" in log,
                "Unconfirmed DG build",
            )
        save(state, data)


def launch(work, case, mode, env):
    dest = work / case
    marker = dest / (mode + ".ok.json")
    if marker.exists():
        directory = Path(read(marker)["run"])
        print("RESUME", case, mode, directory, flush=True)
    else:
        log = execute(
            dest,
            mode,
            ["afd_va035_offline.sh", mode, "inside"],
            dict(env, AFD_RUN_ROOT=str(dest / "runs")),
            device=True,
        )
        directory = field(log, "RUN_DIR").resolve()
    check(directory.is_relative_to(dest / "runs"), f"Moved trial {directory}")
    result = read(directory / "summary.json")
    check(result["mode"] == mode, "Mode mismatch")
    save(marker, {"run": str(directory)})
    print(
        case,
        mode,
        directory,
        result.get("input_tps", result.get("kv_bytes")),
        flush=True,
    )
    return directory


def end_to_end(work, env, out):
    native = launch(work, "native", "native-benchmark", env)
    baseline = read(native / "summary.json")
    sync = records.select(
        baseline,
        "mode signature compare_key common_ns completed completed_tokens input_tps per_card including_drain_tps dp_latency",
    )
    save(out / "native_dp8.json", sync)
    attrs = read(native / "preflight.json")
    for case in CASES:
        runs = {m: launch(work, case, m, env) for m in ("calibrate", "benchmark")}

        def load(key):
            mode, file = key.split("/")
            return read(runs[mode] / (file + ".json"))

        actual = load("benchmark/preflight")
        # Launcher revisions use different compare_key recipes. Compare common inputs.
        for key in (
            "manifest",
            "model",
            "config",
            "index",
            "tokenizer",
            "template",
            "weights",
            "max_model_len",
            "chunked_prefill",
            "rootinfo",
            "force",
            "steps",
            "hw",
        ):
            check(
                actual[key] == attrs[key],
                f"Native vs {case} differ in {key}. Use a new TRIAL.",
            )
        records.e2e(out / (case + ".zip"), case, LOCK[case], load)


def sweep(work, env, out):
    dest = work / "op"
    built = read(dest / "built.json")
    for index, modes, args in [
        (1, OPERATORS, []),
        (2, ("ep8", "cp4", "cp2"), SECOND_PASS),
    ]:
        name = f"pass{index}"
        marker = dest / (name + ".ok.json")
        if not marker.exists():
            log = execute(
                dest,
                name,
                [str(DG / "sweep_bs.sh"), *args],
                dict(env, BS_BUILD=built["BS_BUILD"], BS_MODES=" ".join(modes)),
                device=True,
            )
            run = field(log, "RUN_DIR")
            check(
                "SWEEP_DONE" in log and (run / "raw.zip").is_file(), "Sweep incomplete"
            )
            save(marker, {"run": str(run)})
        run = Path(read(marker)["run"])
        records.op(run / "raw.zip", out / (name + ".zip"))


def compare_csv(file, expected):
    def values(p):
        with p.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    a, b = values(file), values(expected)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        check(x.keys() == y.keys(), f"{file}: columns changed")
        for k, v in x.items():
            if v != y[k]:
                check(
                    math.isclose(float(v), float(y[k]), rel_tol=1e-9, abs_tol=1e-7),
                    f"{file}:{i} {k} differs",
                )


def analyze(study, src, out, reference=False):
    out.mkdir(exist_ok=True, parents=True)

    def call(name, *args):
        subprocess.run(
            [sys.executable, "-B", ROOT / "analysis" / name, *args], check=True
        )

    if study == "e2e":
        call("analyze.py", src, out)
        call("rounds.py", src, out)
    else:
        call("sweep_report.py", src / "pass1.zip", src / "pass2.zip", "--out", out)
        with (out / "summary.csv").open() as stream:
            actual = {
                (r["mode"], int(r["rows"])): int(r["run_count"])
                for r in csv.DictReader(stream)
            }
        expected = {
            (m, 128 << i): 1
            + int(
                m in ("ep8", "cp4", "cp2")
                and (128 << i) in (1024, 4096, 8192, 16384, 32768, 65536)
            )
            for m in OPERATORS
            for i in range(10)
        }
        check(actual == expected, "Incomplete 50-point sweep or missing repeats")
    if reference:
        for ref in sorted((ROOT / "reference" / study).glob("*.csv")):
            compare_csv(out / ref.name, ref)
        print("REFERENCE_MATCH", study, flush=True)
    print("REPORT", out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "build", "run", "report"))
    parser.add_argument("study", choices=(*STUDIES, "all"), default="all", nargs="?")
    args = parser.parse_args()
    studies = STUDIES if args.study == "all" else (args.study,)
    if args.action == "replay":
        for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
            expected, path = line.split(maxsplit=1)
            check(
                sha((ROOT / path).read_bytes()) == expected, f"Corrupted record {path}"
            )
        for study in studies:
            analyze(study, ROOT / "data" / study, ROOT / "reports/replay" / study, True)
        return
    trial = os.environ.get("TRIAL", "trial01")
    check(re.fullmatch("[a-zA-Z0-9_-]+", trial), "Use a simple TRIAL name")
    work = ROOT / "work" / trial
    if args.action == "report":
        for study in studies:
            analyze(study, work / "records" / study, ROOT / "reports" / trial / study)
        return
    check(trial != "replay", "TRIAL=replay is reserved")
    choices = (["native", *CASES] if "e2e" in studies else []) + (
        ["op"] if "op" in studies else []
    )
    env = dict(os.environ, **PROFILE)
    env.setdefault("MODEL_PATH", "/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1")
    for case in choices:
        verify(SOURCES / case, case)
    work.mkdir(exist_ok=True, parents=True)
    if args.action == "build":
        build(work, choices, env)
        return
    if "e2e" in studies:
        check_model(Path(env["MODEL_PATH"]))
    for case in choices:
        check(
            read(work / case / "built.json")["commit"] == LOCK[case]["commit"],
            "Run build first",
        )
        verify_copy(work / case, case)
    wait_for_idle()
    for study in studies:
        out = work / "records" / study
        out.mkdir(parents=True, exist_ok=True)
        (end_to_end if study == "e2e" else sweep)(work, env, out)
        analyze(study, out, ROOT / "reports" / trial / study)


if __name__ == "__main__":
    main()
