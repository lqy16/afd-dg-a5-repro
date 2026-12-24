"""Recalculate throughput and FFN claim statistics from the original VA035 records."""

import csv
import json
import math
from collections import Counter
from statistics import median, mean
from pathlib import Path
from zipfile import ZipFile
import sys

if not __debug__:
    raise RuntimeError("Disable Python optimization to retain evidence checks.")
D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(exist_ok=True, parents=True)
LOCK = json.loads(
    (Path(__file__).resolve().parents[1] / "sources.lock.json").read_text()
)
cases = ["B", "M", "S", "MS"]
base = json.loads((D / "native_dp8.json").read_text())


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def save(name, data):
    if not data:
        return
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for d in data:
            w.writerow(
                {k: round(v, 7) if isinstance(v, float) else v for k, v in d.items()}
            )


def merge_counts(key, phase, owner, claims):
    counts = Counter(len(c) for c in claims)
    widths = Counter(len(set(row[1] // 2 for row in c)) for c in claims)
    total = sum(counts.values())
    tickets = sum(k * v for k, v in counts.items())
    cross = sum(widths[k] for k in [2, 3, 4])
    merged = total - counts[1]
    cross_tasks = both_tasks = both_cross = cross_routes = routes = 0
    for c in claims:
        nr = sum(sumrow[4] for sumrow in c)
        routes += nr
        d = len({row[1] // 2 for row in c})
        if d > 1:
            cross_tasks += len(c)
            cross_routes += nr
        if len(c) > d:
            both_tasks += 1
            both_cross += int(d > 1)
    return dict(
        case=key,
        phase=phase,
        owner=owner,
        claims=total,
        tickets=tickets,
        **{f"width_{k}": counts[k] for k in range(1, 5)},
        **{f"unique_dp_{k}": widths[k] for k in range(1, 5)},
        mean_width=tickets / total,
        merged=merged,
        merge_pct=100 * merged / total,
        cross_dp=cross,
        cross_pct=100 * cross / total,
        intra_only=merged - cross,
        contains_both_slots=both_tasks,
        mixed=both_cross,
        tickets_in_merged_pct=100 * (tickets - counts[1]) / tickets,
        cross_ticket_pct=100 * cross_tasks / tickets,
        saved_claim_pct=100 * (1 - total / tickets),
        routes=routes,
        cross_route_pct=100 * cross_routes / routes,
    )


def metrics(v, report):
    tps = report["input_tps"]
    return dict(
        case=v,
        tps=tps,
        per_card=tps / 8,
        relative_dp8_pct=tps / base["input_tps"] * 100,
        vs_dp8_pct=(tps / base["input_tps"] - 1) * 100,
        wall_tps=report["including_drain_tps"],
        tokens=report["completed_tokens"],
        duration_s=(report["common_ns"][1] - report["common_ns"][0]) / 1e9,
        fwd_ms=median(x["forward_ms"]["p50"] for x in report["dp_latency"]),
        fwd_p95_ms=median(x["forward_ms"]["p95"] for x in report["dp_latency"]),
        gap_ms=median(x["gap_real_ms"]["p50"] for x in report["dp_latency"]),
        gap_p95_ms=median(x["gap_real_ms"]["p95"] for x in report["dp_latency"]),
    )


def get_summary(v, report):
    out = metrics(v, report)
    for name, layers in [
        ("all", ["layers_0_19", "layers_20_39"]),
        ("front", ["layers_0_19"]),
        ("tail", ["layers_20_39"]),
    ]:
        parts = [r[i] for r in report["steady_merge"] for i in layers]
        n, t, x = [sum(p[k] for p in parts) for k in ("claims", "tickets", "cross_dp")]
        out[name + "_merged_pct"] = 100 * (
            1 - sum(p["by_width"]["1"] for p in parts) / n
        )
        out[name + "_cross_pct"] = 100 * x / n
        out[name + "_mean"] = t / n
        out[name + "_claim_cut_pct"] = 100 * (1 - n / t)
    return out


def parse(v, z):
    def read(name):
        return json.loads(z.read(name + ".json"))

    artifact = read("manifest")
    assert artifact == dict(case=v, **LOCK[v]), f"{v}: wrong source version"
    cfg = read("benchmark/preflight")
    result = read("benchmark/summary")
    cal = read("calibrate/summary")
    assert result["mode"] == "benchmark"
    assert result["signature"] == cal["signature"] and result["merge_limit"] == 4
    assert cfg["steps"] == 120 and cfg["force"] and cfg["chunked_prefill"]
    assert result["dg_build"]["max_mbt"] == 8192
    assert result["workload"] == dict(mbt=8192, lengths=[4096] * 4, batches=[2] * 4)
    a = [read(f"benchmark/A{i}") for i in range(4)]
    f = [read(f"benchmark/F{i}") for i in range(4)]
    phases = [r["steady"] for r in a]
    lo = max(b["completed_ns"][0] for b in phases)
    hi = min(b["completed_ns"][-1] for b in phases)
    counts = [sum(lo < t <= hi for t in b["completed_ns"]) for b in phases]
    assert counts == result["completed"] and [lo, hi] == result["common_ns"]
    assert sum(counts) * 4096 == result["completed_tokens"]
    tps = sum(counts) * 4096 * 1e9 / (hi - lo)
    assert math.isclose(result["input_tps"], tps)
    assert len({r["rank"] for r in a}) == 4
    for i, r in enumerate(a):
        config = r["config"]
        assert (
            config["force"] and config["engram"] and config["dbo"] and config["bounded"]
        )
        assert (
            config["async_scheduling"]
            and config["depth"] == 2
            and config["slots"] == 4
            and config["budget"] == 8192
        )
        b = phases[i]
        real = [p for p in b["calls"] if p["tokens"]]
        assert len(real) == 120 and all(
            p["tokens"] == 8192 and p["rows"] == [4096, 4096] for p in real
        )
        assert len(b["completed_ns"]) == 240 and b["input_len"] == 4096
        assert b["end_task"] - b["first_task"] == 9600
        for j in range(0, 120, 10):
            r10 = real[j : j + 10]
            windows.append(
                dict(
                    case=v,
                    dp=i,
                    begin=j + 1,
                    end=j + 10,
                    mean_fwd_ms=mean(p["ms"] for p in r10),
                    p50_fwd_ms=median(p["ms"] for p in r10),
                    max_fwd_ms=max(p["ms"] for p in r10),
                    mean_gap_ms=mean(
                        p["real_gap"] for p in r10 if p["real_gap"] is not None
                    ),
                )
            )
    start = sum(b["first_task"] for b in phases)
    stop = sum(b["end_task"] for b in phases)
    assert stop - start == 38400
    merged = []
    tids = None
    for i, r in enumerate(f):
        assert r["rank"] == i
        tickets = [t for t in r["receipts"] if t[0]]
        allclaims = []
        idx = 0
        for width in r["claim_sizes"]:
            end = idx + width
            assert not idx < start < end and not idx < stop < end
            if start <= idx < stop:
                claim = tickets[idx:end]
                assert (
                    1 <= width <= artifact["limit"]
                    and len({x[2] for x in claim}) == 1
                    and len({x[1] for x in claim}) == width
                )
                for gen, lane, layer, rows, routes in claim:
                    assert 0 <= lane < 8 and 0 <= layer < 40
                    assert (
                        rows == (4096 if layer < 20 else 128)
                        and routes == rows * 6 // 4
                    )
                allclaims.append(claim)
            idx = end
        assert idx == len(tickets)
        tasks = tickets[start:stop]
        assert len(tasks) == len({tuple(r[:4]) for r in tasks}) == 38400
        assert all(k == 120 for k in Counter((r[1], r[2]) for r in tasks).values())
        assert sum(t[4] for t in tasks) == result["steady_routes_per_F"][i] == 121651200
        keys = {tuple(t[:4]) for t in tasks}
        if tids is None:
            tids = keys
        assert keys == tids
        merged.extend(allclaims)
        for phase in ("all", "front", "tail"):
            sub = [
                c
                for c in allclaims
                if phase == "all" or (phase == "front") == (c[0][2] < 20)
            ]
            s = merge_counts(v, phase, i, sub)
            by_f.append(s)
            if phase == "all":
                continue
            cached = result["steady_merge"][i][
                "layers_0_19" if phase == "front" else "layers_20_39"
            ]
            for k in ("claims", "tickets", "cross_dp"):
                assert cached[k] == s[k]
            for w in range(1, 5):
                assert cached["by_width"][str(w)] == s[f"width_{w}"]
    for name in ("all", "front", "tail"):
        sub = [
            c for c in merged if name == "all" or (name == "front") == (c[0][2] < 20)
        ]
        combined.append(merge_counts(v, name, "all", sub))
    for layer in range(40):
        sub = [c for c in merged if c[0][2] == layer]
        by_layer.append(merge_counts(v, layer, "all", sub))
    row = get_summary(v, result)
    row.update(
        kv_bytes=cal["kv_bytes"],
        min_free_a=min(result["A_free_GiB"]),
        min_free_f=min(result["F_free_GiB"]),
        tasks_per_f=stop - start,
        framework_sha=artifact["framework"],
        compare_key=result["compare_key"],
        commit=artifact["commit"],
    )
    return row


def main():
    assert math.isclose(
        base["input_tps"],
        base["completed_tokens"] * 1e9 / (base["common_ns"][1] - base["common_ns"][0]),
    )
    assert base["mode"] == "native-benchmark" and len(base["completed"]) == 8
    assert sum(base["completed"]) * 4096 == base["completed_tokens"]
    assert len(base["dp_latency"]) == 8 and all(
        x["forwards"] == 120 for x in base["dp_latency"]
    )
    print("Native DP8", round(base["input_tps"], 2), "tokens/s")
    table = []
    for v in cases:
        path = D / (v + ".zip")
        with ZipFile(path) as z:
            table.append(parse(v, z))
    if not table:
        raise SystemExit("No result archives")
    assert len({x["framework_sha"] for x in table}) == 1
    assert len({x["compare_key"] for x in table}) == 1
    sync = metrics("native", base)
    sync["commit"] = LOCK["native"]["commit"]
    save("throughput.csv", [*table, sync])
    print(
        "case TPS TPS/card %native fwd_ms gap_ms merge_pct cross_dp_pct tickets_per_call"
    )
    save("claims.csv", combined)
    save("claims_by_f.csv", by_f)
    save("layers.csv", by_layer)
    save("windows.csv", windows)
    for row in table:
        print(
            row["case"],
            *(
                f"{row[k]:.4f}"
                for k in (
                    "tps",
                    "per_card",
                    "relative_dp8_pct",
                    "fwd_ms",
                    "gap_ms",
                    "all_merged_pct",
                    "all_cross_pct",
                    "all_mean",
                )
            ),
        )
    if len(table) == 4:
        d = {r["case"]: r["tps"] for r in table}
        contrasts = []
        for a, b in [("B", "M"), ("S", "MS"), ("B", "S"), ("M", "MS"), ("B", "MS")]:
            contrasts.append(
                dict(
                    before=a,
                    after=b,
                    delta_tps=d[b] - d[a],
                    delta_pct=100 * (d[b] / d[a] - 1),
                )
            )
        save("contrasts.csv", contrasts)
        print("TPS interaction", d["MS"] - d["M"] - d["S"] + d["B"])


combined = []
by_f = []
by_layer = []
windows = []
if __name__ == "__main__":
    main()
