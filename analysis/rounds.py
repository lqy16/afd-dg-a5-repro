"""Attribute each physical ticket to an A forward by its lane-local ordinal."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean
from zipfile import ZipFile

from analyze import D, save, cases, require


def corr(a, b):
    x = [u - mean(a) for u in a]
    y = [v - mean(b) for v in b]
    denom = math.sqrt(sum(u * u for u in x) * sum(v * v for v in y))
    return sum(u * v for u, v in zip(x, y)) / denom if denom else None


def run():
    allrows = []
    summary = []
    for v in cases:
        if not (D / f"{v}.zip").exists():
            continue
        with ZipFile(D / f"{v}.zip") as z:

            def read(name):
                return json.loads(z.read("benchmark/" + name + ".json"))

            a = [read(f"A{i}")["steady"] for i in range(4)]
            start = sum(b["first_task"] for b in a)
            stop = sum(b["end_task"] for b in a)
            marks = defaultdict(Counter)
            for f in range(4):
                r = read(f"F{f}")
                ts = [t for t in r["receipts"] if t[0]]
                offset = 0
                local = Counter()
                for width in r["claim_sizes"]:
                    current = ts[offset : offset + width]
                    offset += width
                    if offset <= start or offset > stop:
                        continue
                    dp_count = len({lane // 2 for _, lane, _, _, _ in current})
                    for _, lane, layer, _, routes in current:
                        call, expected = divmod(local[lane], 40)
                        require(
                            layer == expected and call < 120,
                            f"{v} {f} {lane} {layer} {expected}",
                        )
                        local[lane] += 1
                        acc = marks[lane // 2, call]
                        phase = "front" if layer < 20 else "tail"
                        acc["total"] += 1
                        acc[phase] += 1
                        acc["routes"] += routes
                        acc["merged"] += int(width > 1)
                        acc["cross"] += int(dp_count > 1)
                        acc["crossed_routes"] += routes * int(dp_count > 1)
                        acc[phase + "_cross"] += int(dp_count > 1)
                        acc[phase + "_merged"] += int(width > 1)
                        # Count one claim fraction per participating ticket.
                        acc["fraction"] += 1 / width
                assert list(sorted(local.values())) == [4800] * 8
            for dp, b in enumerate(a):
                real = [c for c in b["calls"] if c["tokens"]]
                group = []
                for i, c in enumerate(real):
                    m = marks[dp, i]
                    assert m["total"] == 320 and m["front"] == m["tail"] == 160
                    group.append(
                        dict(
                            case=v,
                            dp=dp,
                            forward=i + 1,
                            fw_ms=c["ms"],
                            real_gap_ms=c["real_gap"],
                            merged_ticket_pct=100 * m["merged"] / 320,
                            cross_ticket_pct=100 * m["cross"] / 320,
                            cross_routes_pct=100 * m["crossed_routes"] / m["routes"],
                            front_cross_ticket_pct=100 * m["front_cross"] / 160,
                            tail_cross_ticket_pct=100 * m["tail_cross"] / 160,
                            front_merged_ticket_pct=100 * m["front_merged"] / 160,
                            tail_merged_ticket_pct=100 * m["tail_merged"] / 160,
                            claim_equiv=m["fraction"],
                        )
                    )
                allrows += group
                fw = [r["fw_ms"] for r in group]
                summary.append(
                    dict(
                        case=v,
                        dp=dp,
                        first10_ms=mean(fw[:10]),
                        last10_ms=mean(fw[-10:]),
                        fastest_ms=min(fw),
                        slowest_ms=max(fw),
                        mean_ms=mean(fw),
                        cross_ticket_corr=corr(
                            fw, [r["cross_ticket_pct"] for r in group]
                        ),
                        cross_route_corr=corr(
                            fw, [r["cross_routes_pct"] for r in group]
                        ),
                        claim_equiv_corr=corr(fw, [r["claim_equiv"] for r in group]),
                    )
                )
    save("rounds.csv", allrows)
    save("stability.csv", summary)
    wr = []
    for v in ["M", "MS"]:
        if not any(x["case"] == v for x in allrows):
            continue
        for i in range(0, 120, 10):
            ts = [x for x in allrows if x["case"] == v and i < x["forward"] <= i + 10]
            assert len(ts) == 40
            wr.append(
                dict(
                    case=v,
                    first=i + 1,
                    last=i + 10,
                    **{
                        k: mean(x[k] for x in ts)
                        for k in (
                            "fw_ms",
                            "merged_ticket_pct",
                            "cross_ticket_pct",
                            "front_cross_ticket_pct",
                            "tail_cross_ticket_pct",
                            "cross_routes_pct",
                            "claim_equiv",
                        )
                    },
                )
            )
    save("window_merge.csv", wr)
    for v in cases:
        r = [row for row in allrows if row["case"] == v]
        if not r:
            continue
        r.sort(key=lambda x: x["fw_ms"])
        print(
            v,
            "fast/slow quartile mean [ms,merged %,cross %,cross routes %,claim equiv]",
        )
        for g in (r[:120], r[-120:]):
            print(
                [
                    round(mean(t[k] for t in g), 3)
                    for k in (
                        "fw_ms",
                        "merged_ticket_pct",
                        "cross_ticket_pct",
                        "cross_routes_pct",
                        "claim_equiv",
                    )
                ]
            )


if __name__ == "__main__":
    run()
