# Group H: held-out scores, fair controls, and moving wires

Opened 2026-12-28, seven months after Group G. Three questions:

1. **H1.** What do the MNIST networks score on images they have not seen, and how
   much of that does evolution contribute?
2. **H2.** At equal parameter counts, does a sparse, self-rewiring network beat a
   dense rectangle? Including a rectangle that has been given a fair chance.
3. **H3.** Does the G1 "199x" speciation ratio need evolution?

Protocol: 55,000 training images, 5,000 validation images for every choice, the
official 10,000 test images for every number quoted. Same seeds across arms.

- `journal.md`: what was tried, in order, including what was wrong
- `experiments.md`: structured records
- `runs/`: raw rows, one JSON object per run
- Code: `src/bin/lab.rs`, `src/genome/rewire.rs`, `src/network/probe.rs`
- Interactive page: `docs/free-form/`

Reproduce:

```bash
./scripts/fetch_data.sh
cargo run --release --bin lab -- frontier 600000 5 mnist
cargo run --release --bin lab -- ablation 600000 3 200 32
python3 scripts/make_results.py
```
