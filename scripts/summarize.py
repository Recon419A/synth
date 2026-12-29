#!/usr/bin/env python3
"""Summarise `lab frontier` rows: per (budget, arm), pick the learning rate with
the best mean validation accuracy, then report test accuracy at that rate.

usage: summarize.py runs/*.jsonl
"""
import collections, json, statistics as st, sys

cells = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        if r["exp"] == "frontier":
            cells[r["data"], r["budget"], r["arm"], r["lr"]].append(r)
best = {}
for (data, budget, arm, lr), rows in cells.items():
    v = st.mean(r["val"] for r in rows)
    key = data, budget, arm
    if key not in best or v > best[key][0]:
        best[key] = v, lr, sorted(rows, key=lambda r: r["seed"])
for (data, budget, arm), (_, lr, rows) in sorted(best.items()):
    t = [r["test"] * 100 for r in rows]
    sd = st.stdev(t) if len(t) > 1 else 0
    params = st.mean(r["params"] for r in rows)
    depth = st.mean(r["depth"] for r in rows)
    print(f"{data:8} {budget:6} {arm:22} lr={lr:<6} params={params:7.0f} depth={depth:5.1f} test={st.mean(t):6.2f} sd={sd:4.2f} n={len(t)}")
