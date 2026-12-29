# Group H Journal

## 2026-12-28: reading the old work with fresh eyes

**The Stream A MNIST scores are training scores.** `main.rs` evaluated on the same
60,000 images it trained on. Streams B, C, E, F and G do hold data out. `main.rs`
now prints the official test score first and labels the training score.

**The population was never compared with itself minus evolution.** Group B
set evolution aside to test parts by hand, and Groups E and F ran some single
networks, but no stream compared an evolved population with the same founders
simply trained. (Corrected 2026-12-29: this first said that no stream had switched
evolution off, which was wrong.)

**The engine did a lot of work on zeros.** 81% of MNIST pixels are zero, and an
edge from a zero pixel adds nothing forward and has zero gradient. Grouping
input edges by source lets both passes skip them, and inactive ReLUs can be
skipped the same way. This is exact: `matches_naive_reference_with_zero_inputs`
checks 50 SGD steps against a plain f64 implementation. Best-of-8 blocks on a
shared 4-core VM, one thread:

| network | before | after |
|---|--:|--:|
| [32] | 4.3 us | 3.8-4.8 us |
| [128] | 12.1 us | 6.8-8.3 us |
| [128, 64] | 24.0 us | 13.0-13.4 us |

So nothing for the small network and about 1.5-1.8x for the others. The March
note that 1,667 steps/s was "the practical optimum" was about memory layout; the
gain here came from not touching the data at all.

## H1: switching evolution off

Same founders, same images in the same order; the arms differ only in what
happens every 10,000 steps. Picking the best individual on validation images,
evolution gained 0.0 +/- 0.1 points at population 40 (He weights, 5 seeds) and
-0.1 at population 200 (3 seeds). No measurable effect in this setup.

Better starting weights did matter: scaling uniform(-1, 1) weights to He variance
was worth 0.5 to 1.3 points everywhere. The old initialization is several times
too large for a 78-input neuron.

Why selection can't see: fitness is accuracy over 1,000 images. At 94% that has a
standard error of about 0.75 points. One edge out of 3,000 is worth far less.

## H2: my "smart" idea lost

I expected gradient-guided growth (ask the loss which missing edge it wants) to
be the good version and random growth to be the control. Random won at all five
sizes, with layers and without. A likely reason, not tested: the gradient keeps
nominating the same few bright, correlated pixels, while random growth explores
and lets SGD plus the next cull decide.

That is mutation and selection after all, just on synapses rather than whole
networks. A synapse has a sharp, private fitness signal (its own weight times the
activity of its source). A network shares one noisy number among 3,000 parts.

Removing layers entirely cost 0.0 to 0.2 points on MNIST. Free-form networks grew
10 to 70 steps deep by themselves, mostly by chaining neurons that also have
direct routes. Depth was allowed, not useful.

**A trap I walked into.** The `growth` command ignored its new arm argument after
a scripted edit silently failed to match. Two runs reporting the identical score
and depth gave it away.

## H3: the 199x ratio does not need evolution

Re-ran G1 with evolution on and off (one seed each). Ratio of cross-niche spread,
varied mixes over uniform mixes:

| metric | evolution on | evolution off |
|---|--:|--:|
| MNIST accuracy | 67x | 224x |
| Fashion accuracy | 90x | 69x |
| edge_frac | 1.7x | no spread |
| row_std | 3.6x | no spread |

A niche that never sees Fashion scores 0% on it whether or not anything evolves,
and that alone produces the headline ratio. The ratio is also unstable because
its denominator is a very small spread among five runs. What evolution does
produce is the modest geometric divergence, 1.7x to 3.6x here on a single seed.

## The rectangle's best trick, and taking it away

A dense network on a 14x14 image was the baseline I expected to be annoying, and
it was: it ties full-image rewiring on MNIST at 24K parameters and beats it on
KMNIST from 12K up. Shrinking the image is available to everyone, so I gave it to
the rewired network too. That combination beat the small-image rectangle at every
size on all three datasets, by 11 points at the smallest KMNIST size and 0.15 to
0.6 points at 24K.

Next, if picked up: several seeds of G1 geometry without the accuracy metric;
rewiring as the mutation operator inside a population; a population that evolves
distortions against the networks.
