#!/usr/bin/env python3
"""Build docs/free-form/results.json from the raw rows in notes/group_h/runs/."""
import collections, glob, json, pathlib, statistics as st

root = pathlib.Path(__file__).resolve().parent.parent
rows = []
for p in sorted(glob.glob(str(root / "notes/group_h/runs/*.jsonl"))):
    rows += [json.loads(l) for l in open(p)]

cells = collections.defaultdict(list)
for r in rows:
    if r["exp"] == "frontier":
        cells[r["data"], r["budget"], r["arm"], r["lr"]].append(r)
best = {}
# Lowest rate first, so an exact tie on validation goes to the lower rate.
for (d, b, a, lr), rs in sorted(cells.items()):
    v = round(st.mean(r["val"] for r in rs), 6)
    if (d, b, a) not in best or v > best[d, b, a][0]:
        best[d, b, a] = v, lr, rs
frontier = [
    {"data": d, "budget": b, "arm": a, "lr": lr,
     "params": round(st.mean(r["params"] for r in rs)),
     "depth": round(st.mean(r["depth"] for r in rs), 1),
     "test": round(100 * st.mean(r["test"] for r in rs), 2),
     "sd": round(100 * st.stdev(r["test"] for r in rs), 2), "n": len(rs)}
    for (d, b, a), (_, lr, rs) in sorted(best.items())
]
ab = collections.defaultdict(dict)
for r in rows:
    if r["exp"] == "ablation":
        ab[r["pop"], r["init"], r["arm"]][r["seed"]] = r["test_val_best"] * 100
ablation = []
for (pop, init, arm), v in sorted(ab.items()):
    base = ab[pop, init, "no_evolution"]
    diff = [v[s] - base[s] for s in v]
    ablation.append({"pop": pop, "init": init, "arm": arm, "n": len(v),
                     "test": round(st.mean(v.values()), 2),
                     "gain": round(st.mean(diff), 2),
                     "se": round(st.stdev(diff) / len(diff) ** 0.5, 2)})
out = {"frontier": frontier, "ablation": ablation}
(root / "docs/free-form/results.json").write_text(json.dumps(out, indent=0) + "\n")
for r in frontier + ablation:
    print(r)
