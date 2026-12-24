"""Keep only measurement fields for later analysis, never weights or local paths."""

import json
from zipfile import ZipFile, ZIP_DEFLATED


def select(record, names):
    return {key: record[key] for key in names.split()}


def write(z, name, obj):
    z.writestr(name, json.dumps(obj, separators=(",", ":"), allow_nan=False))


def e2e(path, case, spec, read):
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        write(z, "manifest.json", dict(case=case, **spec))
        preflight = read("benchmark/preflight")
        write(
            z,
            "benchmark/preflight.json",
            select(preflight, "steps force chunked_prefill"),
        )
        write(
            z,
            "calibrate/summary.json",
            select(read("calibrate/summary"), "signature kv_bytes"),
        )
        summary = select(
            read("benchmark/summary"),
            "mode signature compare_key workload dg_build merge_limit A_free_GiB F_free_GiB steady_routes_per_F steady_merge common_ns completed completed_tokens input_tps including_drain_tps dp_latency",
        )
        write(z, "benchmark/summary.json", summary)
        for i in range(4):
            a = read("benchmark/A" + str(i))
            config = select(
                a["config"],
                "force engram dbo bounded async_scheduling depth slots budget",
            )
            steady = select(
                a["steady"], "first_task end_task completed_ns calls input_len"
            )
            write(
                z,
                f"benchmark/A{i}.json",
                dict(rank=a["rank"], config=config, steady=steady),
            )
            f = read("benchmark/F" + str(i))
            write(
                z, f"benchmark/F{i}.json", select(f, "rank receipts claim_sizes memory")
            )


def op(src, dest):
    with ZipFile(src) as raw, ZipFile(dest, "w", ZIP_DEFLATED) as out:
        for name in sorted(raw.namelist()):
            record = json.loads(raw.read(name))
            record["extension"] = record["extension"].rsplit("/", 1)[-1]
            write(out, name, record)
