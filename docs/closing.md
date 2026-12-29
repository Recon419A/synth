---
layout: default
title: How it ended
nav_order: 22
---

# Is the big dumb rectangle bad? Synth, finished

Most neural networks are built the same way: neurons in rows, every neuron wired to everything in the next row. On a diagram that is a rectangle. Synth was built on a hunch that the rectangle is wasteful, and that a network should be allowed to find its own shape.

It half held up. Small networks that rewire themselves beat rectangles of the same size. The part Synth was built around, evolving whole networks, added nothing measurable once it was tested against a fair control.

**[Draw a digit and watch it run through a network with no layers](free-form/)**

## What was tried

Synth is a Rust program that starts with sparse, randomly wired networks, trains them one example at a time, and breeds the best. The thesis came from a person, who also steered the research directions and the order of experiments. Claude, an AI model, designed and ran the experiments, often several in a row and choosing the next step itself, with a lab notebook as its memory between sessions.

The early rounds varied the evolution, or set it aside to test parts by hand. The last round, in December 2026, compared evolved networks with the same networks simply trained. It also compared networks with rectangles of equal size, over repeated runs, on test images they had never seen.

## What happened

Test accuracy on handwritten digits (MNIST), average of 5 runs. Every network in a column has about the same number of parameters.

| Network | 1,500 | 6,000 | 24,000 |
|---|--:|--:|--:|
| Rectangle | 66.8% | 93.2% | 97.0% |
| Rectangle, half-size image | 92.0% | 96.95% | 98.15% |
| Sparse, wiring never changes | 92.45% | 96.3% | 97.7% |
| Sparse, rewires itself | 95.8% | 97.4% | 98.15% |
| Sparse, rewires itself, half-size image | **96.45%** | **97.9%** | **98.3%** |

The rewiring rule is simple. Every so often, cut the connections carrying the least signal and add the same number at random. Useful ones grow; the rest are cut next time. The idea is not Synth's: it is sparse evolutionary training (SET), published by [Mocanu and colleagues in 2018](https://arxiv.org/abs/1707.04780).

Given the same image, rewiring beat the rectangle at all five sizes tested, on digits, clothing (Fashion-MNIST) and Japanese characters (KMNIST).

## Where the thesis broke

- **The rectangle has an easy fix.** Much of its waste was spent on pixels. Halving the image's width and height took the smallest one from 66.8% to 92.0%. On Japanese characters, that shrunken rectangle beat full-image rewiring from 12,000 parameters up.
- **The gap closes with size.** With both on the small image, rewiring's lead at 24,000 parameters was 0.15 to 0.6 points. Nothing larger was tested. The counts also leave out the list of connections a sparse network has to store.
- **Breeding whole networks did not help.** Against the same networks simply trained, evolution changed test accuracy by 0.0 ± 0.1 points with 40 networks (5 runs) and −0.1 ± 0.1 with 200 (3 runs). This used one small design, about 2,900 connections, on digits.
- **The speciation result needed no evolution.** An earlier headline said that groups fed different data diverged 199 times more than groups fed the same data. That large gap also appears with evolution switched off, in one run of each. A network never shown clothing cannot recognise clothing.
- **Having no layers did not help either.** Networks free to wire anything to anything scored slightly below rewired networks with a single layer.
- **The clever version lost.** Choosing new connections by error gradient, similar to [RigL](https://arxiv.org/abs/1911.11134), did worse than choosing at random in all 30 comparisons. RigL's authors report the opposite on much larger networks trained on photographs.

## What survived

Trial and error worked on single connections and not on whole networks. A likely reason, though not tested directly, is feedback. A connection's own strength shows whether it is being used. A whole network gets one noisy score, shared among thousands of connections.

## What it leaves open

Synth also assumed that a network should learn continuously, one example at a time, without forgetting. Its own experiments had already weakened that. Learning in batches of up to 64 did as well as learning one by one (3 runs). And when a network learned eight tasks in a row (the same digits, with the pixels in a different order each time), breeding did little to stop it forgetting. Keeping old examples and rehearsing them did: with 100 saved per task it lost 28 points on earlier tasks, and with 3,000 it lost 6 (one run each). The price is storage: 3,000 per task is a lot to keep.

What helped was a record kept outside the network. The lab notebook did the same job for the AI running the project, although that was never tested against working without one.

That suggests a better question than how to never forget: what belongs in the network, what belongs in the notes, and what should be thrown away? Synth answers it only for connections. The rest is for another project.

---

*Details: [experiment records](https://github.com/Recon419A/synth/blob/main/notes/group_h/experiments.md), [results file](https://github.com/Recon419A/synth/blob/main/docs/free-form/results.json), [experiment code](https://github.com/Recon419A/synth/blob/main/src/bin/lab.rs), [demo source](https://github.com/Recon419A/synth/tree/main/docs/free-form). Learning rates were chosen on 5,000 validation images, and scores are from the official 10,000-image test sets. The forgetting and batching results come from earlier streams, scored on held-out splits: [forgetting](group_e), [batching](group_f).*
