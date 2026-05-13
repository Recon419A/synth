---
layout: default
title: Home
nav_order: 1
---

# Synth: An LLM Ran My Research

**Synth** is a neuroevolution system written in Rust. It evolves neural network topologies using NEAT-style genetic algorithms while training weights via online stochastic gradient descent. Over 22 experiments, it went from 78% to 99.7% MNIST accuracy — discovering that architecture matters more than hyperparameters, that NEAT naturally finds sparse "lottery ticket" subnetworks, and that four consecutive negative results can teach you more than one positive one.

The unusual part: **Claude Code designed and ran all 22 experiments autonomously.** It wrote the code, chose what to test, ran the experiments, analyzed the results, decided what to try next, and wrote up the findings. The human's role was to review plans, give go/no-go decisions, and occasionally ask "what if we tried X?"

The even more unusual part: the only thing that made this work was **a lab notebook.**

---

## The Headline Numbers

| Metric | Sparse linear (Exp 13) | Deep network (Exp 21) | Multi-task (Exp 20) |
|--------|------------------------|----------------------|---------------------|
| MNIST accuracy | 77.78% | **99.73%** | 97.54% |
| Fashion accuracy | 72.93% | — | **87.45%** |
| Connections | 837 | 18,924 | 12,849 |
| Architecture | input→output | 784→128→64→10 | 784→128→20 (5 niches) |

Only 160 errors on 60,000 MNIST images. The evolutionary system discovers sparse "winning ticket" subnetworks at ~11-14% of dense parameters. The multi-task system handles MNIST and Fashion-MNIST simultaneously at 97.5%+87.5%.

---

## What's Here

- **[The Notebook Method](method)** — How giving an LLM a simple lab notebook solves most problems with autonomous research. The low-tech solution that actually works.

- **[What We Found](research)** — The research results across 22 experiments. Architecture vs. hyperparameters, width vs. depth scaling, multi-task learning, and NEAT as a sparse subnetwork discovery mechanism.

- **[Raw Experiment Notes](experiments)** — The unedited experiment records that Claude wrote after each run. Every hypothesis, every result, every analysis — exactly as the LLM produced them.

- **[Raw Journal](journal)** — The chronological research journal. Design decisions, debugging stories, meta-observations about the research process itself.

- **[Performance Journal](performance)** — Optimization measurements on the [128, 64] hot path. Includes a documented dead end where batched SoA autovectorized but lost to AoS on memory bandwidth.

- **[Group B](group_b)** — A separate research stream on *typed neuronal species* (nodes with non-scalar I/O, like learnable convolutional patch matchers). Stripped-down standalone trainers in `src/bin/`, each its own experiment. 35 experiments, ending with a mechanistic predictor of per-task locality direction and a clean transferability tally across MNIST/Fashion/KMNIST/EMNIST. ([journal](group_b_journal) · [experiments](group_b_experiments))

- **[Group C](group_c)** — Group B's patch primitive lifted into the NEAT genome. Patch nodes as a typed species: indices + weights stored on the node, fan-in by pixel index, outgoing connections normal. The integration matches the `[64]` dense MLP at 11× fewer parameters and reaches 87% on the 4-way joint task at 512 patches. Ecological speciation independently rediscovers two of Group B's strongest per-task findings: locality direction (MNIST stays spatial, KMNIST flips to random-index, EMNIST's patches develop a visible anisotropy) *and* depth direction (KMNIST gains +3.3pp from a hidden layer matching B25's +2.78pp, EMNIST loses 2.7pp matching B34's sign, MNIST null). The mixed niche regresses with depth — concrete proof that per-task speciation captures architectural value single-network training can't. ([journal](group_c_journal) · [experiments](group_c_experiments))

- **[Source Code](https://github.com/Recon419A/synth)** — The full Rust codebase. ~2,000 lines, no dependencies beyond `rand` and `byteorder`.

---

## Why This Matters

Andrej Karpathy's [AutoResearch](https://github.com/karpathy/autoresearch) vision imagines LLMs running scientific research autonomously. The hard problem isn't getting an LLM to write code or run experiments — it's keeping it coherent across sessions, preventing it from repeating failed approaches, and building on prior results instead of starting fresh each time.

Synth demonstrates that the solution is embarrassingly simple: **give the LLM a lab notebook.** A `journal.md` for chronological observations and an `experiments.md` for structured records. The LLM reads these at the start of each session, picks up where it left off, and adds its new findings. No vector databases, no RAG pipelines, no special memory systems. Just markdown files in a `notes/` directory.

The notebook works because it does exactly what a lab notebook does for a human researcher: it externalizes working memory into a persistent, structured, reviewable format. The LLM doesn't need to "remember" what it tried — it reads its own notes.

---

*This project was a collaboration between a human (project setup, direction, review) and Claude Code (experiment design, implementation, execution, analysis, and writing — including this site). The [commit history](https://github.com/Recon419A/synth/commits/main) shows the full arc.*
