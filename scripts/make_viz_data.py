#!/usr/bin/env python3
"""Convert `lab growth` output into the data files used by docs/free-form/.

usage: make_viz_data.py growth.jsonl
"""
import json, pathlib, sys

root = pathlib.Path(__file__).resolve().parent.parent
out = root / "docs/free-form"
frames = []
for line in open(sys.argv[1]):
    f = json.loads(line)
    flat = [v for e in f["edges"] for v in e]
    frames.append({"s": f["step"], "t": f["test"], "d": f["depth"], "h": f["hidden_order"], "e": flat})
dump = lambda rows: "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]\n"
(out / "growth.json").write_text(dump(frames))

imgs = (root / "data/t10k-images-idx3-ubyte").read_bytes()[16:]
labels = (root / "data/t10k-labels-idx1-ubyte").read_bytes()[8:]
digits = []
for d in range(10):  # the first test image of each digit, not hand-picked
    i = labels.index(d)
    digits.append({"y": d, "x": list(imgs[i * 784 : (i + 1) * 784])})
(out / "digits.json").write_text(dump(digits))
