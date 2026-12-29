---
layout: default
title: Home
nav_order: 1
---

# Synth: An LLM Ran My Research

> **Synth is finished.** [How it ended](closing) covers the last round of tests, which changes two conclusions below: evolving whole networks showed no measurable gain over just training them, and the 199× speciation ratio also appears with evolution switched off. There is also [a demo to draw on](free-form/).

**Synth** is a neuroevolution system written in Rust. It evolves neural network topologies using NEAT-style genetic algorithms while training weights via SGD. Across six research streams (A, B, C, E, F, G), it has grown from 78% training-set accuracy on MNIST with a sparse linear classifier to 99.7% with an evolved sparse subnetwork, mapped per-task architectural conditionality across four MNIST-likes, lifted Group B's manual findings back into the NEAT genome where ecological speciation rediscovers them on its own, ablated its own "online learning" framing and found it doesn't matter, and — most recently — confirmed empirically that different data mixes produce genuine task-driven speciation (199× variance ratio over a same-data control) and built a working "neural ecosystem" where naive ensemble averaging across specialists beats any single network by 2.7pp.

The unusual part: **Claude Code designed and ran all of these experiments autonomously.** It wrote the code, chose what to test, ran the experiments, analysed the results, decided what to try next, and wrote up the findings. The human's role was to review plans, give go/no-go decisions, and occasionally redirect.

The even more unusual part: the only memory it carried between sessions was **a lab notebook.**

---

## Headline numbers

| Metric | Sparse linear (Exp 13) | Deep network (Exp 21) | Multi-task (Exp 20) | Group E EMNIST (E4) | Group C joint 4-way (C5d) |
|--------|--:|--:|--:|--:|--:|
| Accuracy | 77.78% MNIST | **99.73% MNIST** | 97.54% / 87.45% | **80.09%** EMNIST | 87.1% overall (77 classes) |
| Measured on | training set | training set | training sets | held-out split | held-out split |
| Connections | 837 | 18,924 | 12,849 | 12,088 | 39,502 |
| Architecture | input→output | 784→128→64→10 | 784→128→20 (5 niches) | 156 patches → 77 | 512 patches → 77 |

The first three columns are Stream A, which was scored on the same 60,000 images it trained on. Those are training-set accuracies and say nothing direct about unseen digits. A rerun on 2026-12-28 with the same settings (one seed) scored the standard 10,000-image MNIST test set: the [128, 64] network got **96.35% test accuracy** against 99.71% on its training images, and the [32] network got 94.64% against 95.37%.

The deep network (Exp 21) gets 160 errors on its 60,000 MNIST training images at ~17% of dense parameters. The four-way joint task in Group C reaches 87.1% across MNIST+Fashion+KMNIST+EMNIST with about 2× fewer parameters than a dense `[128]` MLP (52,840 against 110,413), and 82.4% with about 8× fewer (13,261); the MLP reaches 77.4%. Group E's warm-start unblocks patch-count evolution and pushes EMNIST to 80% with ~156 patches, the system's most under-capacitied niche.

---

## The six research streams

- **[Method](method)** — How an LLM-driven lab notebook keeps the research coherent across sessions, picks up where it left off, and produces a publishable record. The low-tech approach this project used.

- **[Stream A: Architecture and Scaling](research)** — 22 experiments on MNIST/Fashion-MNIST. Sparse linear → hidden layer → width scaling → depth → multi-task. Reaches 99.7% training-set accuracy on MNIST with [128, 64] and 97.5%+87.5% multi-task with [128]. ([raw experiments](experiments) · [raw journal](journal) · [performance](performance))

- **[Stream B: Typed Neuronal Species](group_b)** — 35 experiments on the patch-matcher primitive across MNIST/Fashion/KMNIST/EMNIST. Establishes that *only the patch primitive transfers cleanly* across all four datasets — every other architectural axis (size, aspect ratio, locality, depth, training schedule) is task-conditional. KMNIST inverts on multiple axes. Mechanistic prediction of per-task locality direction from class-discriminability. ([journal](group_b_journal) · [experiments](group_b_experiments))

- **[Stream C: NEAT Integration](group_c)** — Lifts Group B's patch primitive into the genome as a typed species. About 8× fewer parameters than a dense `[128]` MLP on the 4-way joint task, at higher accuracy. Ecological speciation across 5 niches independently rediscovers Group B's per-task locality findings without being told what each task is. Phase D extends with per-patch introspection, in-niche count mutation (clean negative), and depth (KMNIST +3.3pp, EMNIST −2.7pp — Group B replication exact). ([journal](group_c_journal) · [experiments](group_c_experiments))

- **[Stream E: Cold-Mutation Rescue](group_e)** — Names and resolves Group C's blocker. Warm-start (Net2Net-style) patch insertion makes structural mutations survive selection; with enough training, count growth translates to accuracy on niches with headroom (EMNIST +1.6pp, mixed +1.7pp). Split-ratio ablation: canonical 0.5/0.5 wins. Depth + warm-start are *substitutive*, not additive. Continual-learning battery (E6-E9) closes via replay — replay-100 at N=3 closes 64% of E6's 43pp catastrophic forgetting; scaling buffer to 3000-per-task at N=8 brings forgetting to 6pp. Population diversity is a small (~2pp) modulator, not a CL mechanism. ([journal](group_e_journal) · [experiments](group_e_experiments))

- **[Stream F: Online vs Offline SGD](group_f)** — Tests the project's foundational positioning claim. Three experiments: equal-per-step LR (online wins on update-frequency confound), linear LR scaling on fixed architecture (online ≈ batched up to B=64 within seed noise), under-evolution comparison (online ≈ batched at 96.4% vs 96.6%, batched edges on patch growth). **The "online per-example SGD" framing is empirically unsupported.** The distinctive mechanism is the NEAT-style topology evolution; the update style is incidental. Batched SGD with linear scaling is a drop-in replacement. ([journal](group_f_journal) · [experiments](group_f_experiments))

- **[Stream G: Speciation and the Neural Ecosystem](group_g)** — Tests the project's *other* foundational claim: that different data mixes produce genuine task-driven speciation. **G1** null test: variance ratio **199×** on MNIST accuracy / 94× on Fashion vs same-data control — speciation is task-driven, not drift. **G3**: ecosystem of 5 specialists beats any single network via naive softmax averaging (+2.66pp; oracle ceiling +7.79pp). **G4-G5**: under temporal regime shift introducing KMNIST after pre-training on MNIST+Fashion, the ecosystem adapts in two complementary ways: existing species generalize via dead-time training (G4), OR **new species spawn automatically** when ensemble fails sustainedly (G4b spawned 1 species, G5 spawned 2 in response to graded pressure). The "lottery ticket" for novel tasks isn't selected from a fixed ensemble — it's evolved into existence by ecological pressure. ([journal](group_g_journal) · [experiments](group_g_experiments))

- **[Source Code](https://github.com/Recon419A/synth)** — The full Rust codebase. ~3,000 lines, dependencies limited to `rand`, `byteorder`, and `rayon`.

---

## Why this matters

Andrej Karpathy's [AutoResearch](https://github.com/karpathy/autoresearch) vision imagines LLMs running scientific research autonomously. The hard problem isn't getting an LLM to write code or run experiments — it's keeping it coherent across sessions, preventing it from repeating failed approaches, and building on prior results instead of starting fresh each time.

In this project, something very simple did the job: **give the LLM a lab notebook.** A `journal.md` for chronological observations and an `experiments.md` for structured records, one set per research stream. The LLM reads these at the start of each session, picks up where it left off, and adds its new findings. We used no vector database, RAG pipeline, or special memory system, just markdown files in a `notes/` directory. We also never ran the comparison: there was no arm with retrieval and no arm without a notebook. So this is an observation from one project, not evidence that a notebook is enough in general or better than the alternatives.

Our reading is that the notebook helped because it does what a lab notebook does for a human researcher: it externalises working memory into a persistent, structured, reviewable format. The LLM doesn't need to "remember" what it tried — it reads its own notes.

The Group B → C → E arc is the best example of the method working as intended. Group B's manual mapping of per-task locality (35 experiments). Group C's lift of the primitive into the NEAT genome and the niche dynamics rediscovering the same per-task findings without supervision. Group E's mechanism for the structural blocker Group C surfaced. Each stream builds on the previous, each phase's negatives become the next phase's research questions, and the LLM keeps the thread for weeks of work at a time.

---

*This project is a collaboration between a human (project setup, direction, review) and Claude Code (experiment design, implementation, execution, analysis, and writing — including this site). The [commit history](https://github.com/Recon419A/synth/commits/main) shows the full arc.*
