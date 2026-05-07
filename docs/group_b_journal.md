---
layout: default
title: Group B Journal
nav_order: 8
---

*Raw, unedited Group B journal — typed-species research stream, separate from the main NEAT work. Reproduced exactly as produced.*

# Group B Journal

Chronological observations on the typed-species research stream.

---

## Origin

Started 2026-05-07. The main NEAT stream had reached a plateau on [128, 64] at 99.73% MNIST with no obvious next architectural lever. Conversation about biological realism — real neurons aren't identical, ReLU/Sigmoid/Tanh are convenient fictions — led to the "typed neuronal species" idea: nodes with non-scalar I/O, e.g. a "patch matcher" that takes a vector of pixels and a vector of weights and emits a scalar dot product.

The minimal version of the patch matcher *is* a learnable convolutional filter as a single node. Letting evolution discover where to place them, what size, etc., is the long-term target. But before building any of that machinery, prove the inductive bias actually pays.

Decision: spin up Group B as a separate research stream with its own binaries and journal. Trainers live in `src/bin/` and don't share the genome/phenotype machinery with main. If Group B produces a strong result, the relevant primitive gets lifted into the main system later.

---

## Experiment B1: Prototype matcher (calibration baseline)

**Hypothesis**: a single dot product against the per-class mean training image carries enough signal to classify MNIST meaningfully. This is the dumbest possible "neuron" — no learning beyond computing the mean — and sets the floor for any patch-matcher work.

**Setup**: 50K MNIST training images → 10 prototypes (per-class pixel mean). 10K held-out test images. For each test image, compute dot product against all 10 prototypes, predict argmax.

### Result: 64.99% accuracy

There's signal — well above 10% chance — but the per-class breakdown is the interesting part:

| Class | Accuracy | Note |
|-------|---------:|------|
| 0     | 97.3%    | Round, distinctive, large self/nearest margin (+22.5) |
| 1     | 48.1%    | Loses to "8" prototype 539/1064 of the time |
| 2     | 70.9%    | |
| 3     | 73.0%    | |
| 4     | 53.6%    | |
| **5** | **0.0%** | **Predicts "0" 465/915 times — never gets a single 5 right** |
| 6     | 80.1%    | |
| 7     | 64.8%    | |
| 8     | 92.2%    | |
| 9     | 65.7%    | |

### The pathology: raw dot product is biased toward dense prototypes

Look at the mean score table — the "8" prototype scores ~45 against *every* class, not because everything looks like an 8 but because the "8" prototype has the most active pixels. Dot product with any digit lights up many of those pixels. Same for "0", which is also dense.

The "5" prototype is sparser (less total ink). When a test 5 is presented, dot product with "0" beats dot product with "5" because:
- score(5_image, 0_proto) ≈ count of bright pixels that overlap with the round 0 stencil
- score(5_image, 5_proto) ≈ count of bright pixels that overlap with the sparser 5 stencil

The 0 stencil is a strict superset of the 5 stencil in places — anywhere both have ink, the 0 wins on raw mass.

**This is exactly the magnitude-bias problem dot-product classifiers always have.** Cosine similarity (normalize by ||proto|| × ||image||) eliminates it. Centered prototypes (subtract the global mean image first) also help by removing the "ink everywhere" bias.

### What B1 establishes

1. Raw dot product carries signal — 65% on 10-way classification is real.
2. The signal is heavily distorted by prototype magnitude. Some classes hit 0% not because the dot product is uninformative but because the *unnormalized* version is dominated by ink mass.
3. Calibration target for patch matchers: **whatever Group B builds has to outperform the cosine-normalized prototype matcher on the same train/test split**, otherwise we're not exceeding the floor of "dumb template matching with magnitude awareness."

Next step: B2 should measure the cosine-normalized version to set a fair floor, then move toward localized patches.

---

## Experiment B2: Normalized prototype matcher

**Hypothesis**: cosine similarity (dot product divided by ||proto|| × ||image||) removes the magnitude confound from B1 and gives us an honest calibration floor.

**Setup**: same 50K/10K split, same per-class mean prototypes. Three scoring variants compared head-to-head:
- B2a: cosine similarity
- B2b: centered prototypes (subtract grand mean) + cosine

### Result: B2a hits 83.53%

| Variant | Accuracy | vs. B1 |
|---------|---------:|-------:|
| B1 raw dot product       | 64.99% | — |
| **B2a cosine**           | **83.53%** | **+18.5pp** |
| B2b centered + cosine    | 58.89% | -6.1pp |

Per-class accuracy for B2a: 0:89.2, 1:94.5, 2:81.6, 3:83.1, 4:81.5, **5:69.1**, 6:91.5, 7:84.5, 8:78.0, 9:80.4. The 0% catastrophe on class 5 is resolved — it's now the *worst* class but still functional. No class below 69%. Confusion is now mostly local: 5↔3 (125 errors), 4↔9 (125), 8↔3 (76). Real shape similarity, not magnitude bias.

### Why B2b actually got worse

Centering the prototype without also centering the image creates a mismatched comparison. Centered prototypes have negative values in regions where the average digit has ink but this class doesn't (e.g., the center hole of a 0). Raw test images are non-negative everywhere — they have no way to "score" against those negative regions. The dot product loses signal where it should gain it. The principled fix would be to subtract the grand mean from the image too; not pursuing because B2a already gave us the clean answer.

### Calibration floor established

**83.53% with cosine-normalized prototype matching** is the floor any Group B work has to clear to mean anything. For reference points we don't have yet but might want:
- Trained linear classifier (10 dense outputs, SGD, no hidden layer) — probably ~92%
- Single hidden layer MLP with O(100) units — ~98%
- Single conv layer + small dense head — >98%

Next decision: do we set those reference floors first (cheap, ~couple hundred lines) or jump straight to patch-matcher experiments? Setting the linear-classifier floor would tell us whether our patch matchers are beating "any trained linear thing" or just "untrained means" — a stronger claim.

---

## Experiment B3: Prototype features → trained discriminator

**Hypothesis**: take the 10 cosine-similarity scores from B2 as a 10-dim feature vector, train a linear softmax classifier on top of them with SGD. If the prototypes are useful features, downstream learning should comfortably exceed the 83.5% argmax floor.

**Setup**: 784 input → 10 frozen cosine-prototype nodes → 10×10 linear classifier + bias, softmax, cross-entropy loss, online SGD (lr=0.5, 5 epochs, shuffled).

### Result: 84.85%

Only **+1.32pp** over B2's argmax. Barely a lift.

Per-class: 0:92.2 1:97.6 2:73.5 3:78.5 4:92.4 5:**68.5** 6:94.5 7:94.1 8:76.7 9:77.7. Class 5 still the worst, no qualitative shift in failure structure.

### What the learned weights reveal

The W matrix is strongly diagonal — feature `c` mostly predicts class `c`. Diagonal entries are +39 to +57, off-diagonals mostly small and negative. The classifier basically rediscovered argmax, with minor corrections like row 5 (+51 on f5, −20 on f7 — "subtract 7-similarity when scoring 5"). Those corrections earn the 1.3pp; nothing else.

### The bottleneck is dimensionality, not training

Cosine similarity already produces calibrated, comparable-across-classes scores. Once you've reduced 784 pixels to 10 numbers, a linear classifier on those 10 numbers can't recover information that isn't there. The 10 features answer "how much does this look like class c?" — and given those 10 answers, argmax is nearly optimal.

To break ~85% with a frozen first layer, we need either:
- **More features** — multiple prototypes per class (k-means on each class), or random projections, or eigen-prototypes
- **Local features** — many small templates each looking at part of the image (this is the patch-matcher hypothesis)
- **Non-linear discriminator** — small MLP on top of the same 10 features. Unlikely to help much, since the features are already well-separated; would test whether interaction terms exist.

The patch-matcher path is more interesting: it's the original Group B hypothesis, and the failure structure of B2/B3 (5↔3, 4↔9, 8↔3) is exactly the kind of confusion that local feature detectors should help with — those pairs differ in *where* the strokes are, not in *whether* they're digit-shaped on average.

### Net of B1-B3

| Experiment | Setup | Accuracy |
|------------|-------|---------:|
| B1  | Raw dot product, argmax            | 64.99% |
| B2a | Cosine similarity, argmax          | 83.53% |
| B2b | Centered prototypes + cosine       | 58.89% |
| B3  | Cosine features → linear softmax   | 84.85% |

Three calibration points, one clear takeaway: **whole-image dot products against class means cap around 85%**. To climb higher we need *different* features, not better discrimination over the same 10.

---

## Experiment B4: Random local patches (frozen) → trained discriminator

**Hypothesis**: locality + nonlinearity are the inductive bias that breaks the 85% bottleneck. 32 random 5×5 patches at random positions, ReLU-activated and frozen, fed into a trained linear classifier should clear B3's 84.85%. If it doesn't, the *content* of the filters matters and learning the patches is necessary.

**Setup**: 32 patches, 5×5 each, He-init random weights, bias=0, placed at uniformly random (top, left) positions in [0..23]×[0..23]. ReLU on patch outputs. Patches frozen. 32→10 linear softmax classifier on top, online SGD, lr=0.1, 10 epochs.

### Result: 67.56% (best across epochs: 68.60%)

**Worse than whole-image cosine.** The local features hypothesis loses badly when the features are random.

Per-class accuracy: 0:78.8 1:91.6 2:62.3 3:58.0 4:46.7 5:64.7 6:65.8 7:82.8 8:50.4 9:71.6. Class 4 is the new worst at 46.7% — it gets confused with 9 (218 out of 983) and 6 (93). The failure structure is different from B2/B3: more spread-out errors, no single dominant confusion.

### Why random patches lose

Three diagnostics tell the story:

1. **Only 10.9/32 patches fire per image on average.** Two-thirds of feature capacity sits silent because their random positions land on the dark MNIST background. Wasted parameters.
2. **Total patch params = 832 vs. B3's 7840 in the prototype layer.** An order of magnitude less raw capacity, *most of which doesn't engage*.
3. **Random weights have no semantic content.** A random 5×5 vector detects "this specific random linear combination of pixels exceeds zero" — uncorrelated with anything visually meaningful. The downstream classifier sees 32 noisy, unstructured features.

### What B4 actually establishes

Locality + nonlinearity is *not* enough on its own. The content of the filters matters. Random local features at this count and size cap around 68% — well below whole-image cosine (84%).

This matches the historical finding that motivated LeNet: hand-designed Gabor-like filters worked, random conv weights didn't, and *learned* conv weights matched or beat hand-designed ones. Group B is rediscovering that on a small scale.

### Implications for the next step

The original Group B hypothesis is "patch matchers as a typed neuronal species." B4 is a hard "no" if the patches are random. The right test is whether **trained** patches — backprop through the patch weights too, not just the discriminator — clear the 85% ceiling. That's B5.

Two design choices to settle for B5:
- **Same architecture as B4 but with patch weights trainable.** Cleanest comparison — only the gradient flow changes.
- **Patch count and size**: keep 32 and 5×5 for now, since changing those simultaneously with adding learning would conflate two effects. Vary count/size in a follow-up after we know learning helps.

(Plan diverted: instead of jumping straight to trained patches, did a cheaper intermediate check first — what if the patches are *meaningful* but still frozen? See B5 below.)

---

## Experiment B5: Prototype-slice patches (frozen) → trained discriminator

**Hypothesis**: B4 failed because random patches are content-free, not because locality is wrong. If we make the patches *literal slices of the class-mean prototypes*, frozen, and train only the discriminator on top — that should clear the 85% bottleneck. Sweeping the number of slices per class will show the scaling curve.

**Setup**: for each class c and slice index i (0..N), pick a random (top, left) in [0..23]×[0..23], copy that 5×5 region of `prototype[c]` as the patch weights. Cosine similarity at that position when applied to a test image. Frozen patches → 10×(10N) linear softmax classifier, online SGD lr=0.1, 10 epochs, seed=0xB5. Sweep N ∈ {1, 2, 4, 8, 12, 16, 24, 32, 48, 64}.

### Result: clean monotonic scaling, peaks at 93.67% with N=64

| N/class | Features | Best test acc |
|--:|--:|--:|
| 1  | 10  | 55.27% |
| 2  | 20  | 75.58% |
| 4  | 40  | 85.18% |
| 8  | 80  | 89.77% |
| 12 | 120 | 90.43% |
| 16 | 160 | 91.24% |
| 24 | 240 | 91.11% |
| 32 | 320 | 92.22% |
| 48 | 480 | 92.76% |
| 64 | 640 | **93.67%** |

### What this tells us

1. **Local + meaningful beats global + meaningful.** At N=4 (40 features), B5 already matches B3's 85% with whole-image prototypes. Beyond that B5 keeps climbing while B3 hit a wall.
2. **Local + meaningful destroys local + random.** B4 (32 random patches, 32 features) was 68%. B5 at N≈3 (30 features) is around 80%. The filter *content* is what was missing.
3. **No magic number.** The curve is smooth log-shaped. Most of the lift comes by N=12-16, then small gains continue. Phi/num_pixels intuition didn't materialize — it's just diminishing returns.
4. **93.67% is the best Group B result so far** — and the only learning happening is in the linear discriminator. The patches are dumb fixed copies.

### The capacity confound

At N=32 we have 320 patches × 25 weights = 8,000 patch params. B4 had 32 random patches × 25 = 800 — roughly 10× less. Some of B5's win is just having more parameters. To disentangle the inductive-bias effect from the raw-capacity effect:

- **B6 candidate**: 320 random patches, 5×5, frozen, trained discriminator. Same feature count as B5 N=32. If B6 hits ~85-90%, most of B5's lift was capacity. If B6 stays in the 70s, the meaningful content is doing the real work.

That's the cleanest single follow-up before we go to trained patches. Costs nothing to run (~30 seconds).

---

## Experiments B6 and B7: random sweep + trained patches

Ran both in parallel: B6 sweeps random-patch count to control for capacity, B7 makes the patches trainable via backprop (the original Group B hypothesis).

### B6: random patches at varied count

| Patches | Params | Avg firing | Best test |
|--:|--:|--:|--:|
| 32  | 800    | 9.2   | 66.26% |
| 80  | 2000   | 22.6  | 82.07% |
| 160 | 4000   | 51.2  | 88.85% |
| 320 | 8000   | 98.5  | 92.65% |
| 640 | 16000  | 189.7 | **94.01%** |

### B7: trained patches (random init, backprop)

| Patches | Total params | Best test |
|--:|--:|--:|
| 32  | 1162  | 85.64% |
| 80  | 2890  | 93.46% |
| 160 | 5770  | 96.04% |
| 320 | 11530 | 97.13% |
| 640 | 23050 | **97.27%** |

### The combined picture, side-by-side

| Features | B6 random | B5 proto-slice | B7 trained |
|--:|--:|--:|--:|
| 80  | 82.07% | 89.77% | 93.46% |
| 160 | 88.85% | 91.24% | 96.04% |
| 320 | 92.65% | 92.22% | 97.13% |
| 640 | 94.01% | 93.67% | 97.27% |

### B5's "meaningful content matters" claim was partially an illusion

At small feature counts, prototype-slice patches beat random patches by 5-8pp. **At ≥320 features, random patches catch up — and at 640 they slightly *beat* prototype-slice patches.**

What B5 was actually measuring at large N was something close to "any sufficiently dense local feature set works." The semantic content of the prototype slices gave a sample-efficiency boost that vanished once feature count was high enough that the linear classifier could find good combinations from noise.

This wouldn't have shown up without B6. The right reading of B5 alone would have been "meaningful local features are great" — false at scale. The right reading of B5+B6 together is "meaningful local features have a head start that disappears with enough capacity."

### B7 validates the original Group B hypothesis

Trained patches dominate at every feature count, but the gap is biggest at small N:

- 32 patches: trained = 85.6% vs random = 66.3% (**+19.4pp**)
- 80 patches: trained = 93.5% vs random = 82.1% (+11.4pp)
- 320 patches: trained = 97.1% vs random = 92.7% (+4.5pp)
- 640 patches: trained = 97.3% vs random = 94.0% (+3.3pp)

SGD finds filters that are dramatically more sample-efficient per parameter than random or prototype-slice. The asymptotic gap is smaller (because random + huge gets pretty good) but never disappears in this range. **97.27% with 640 5×5 trained patches** is close to the main NEAT system's [128] dense-hidden result (98.7%) — but with locality as the inductive bias rather than dense connectivity.

### Net of B1–B7

| Experiment | Setup | Best % |
|---|---|--:|
| B1 | Raw dot product, argmax | 64.99% |
| B2 | Cosine, argmax | 83.53% |
| B3 | 10 cosine features → linear classifier | 84.85% |
| B4 | 32 random patches, frozen | 67.56% |
| B5 | Prototype-slice patches, frozen, sweep N | 93.67% (N=64) |
| B6 | Random patches, frozen, sweep count | 94.01% (640 patches) |
| **B7** | **Trained patches, sweep count** | **97.27% (640 patches)** |

### What this means for the main stream

The original idea — typed neuronal species, with patch-matchers as the first species — is well-supported. The architectural ingredients for a strong MNIST classifier without a dense hidden layer are:

1. **Many** local feature detectors (640 ~ same order as the [128] hidden layer's input fan-in).
2. **Trained**, not random. Sample efficiency depends on it.
3. **A learnable downstream discriminator** that combines the local features.

For the main NEAT stream, this maps to: a "patch matcher" mutation that adds a typed node with bundled inputs (a 5×5 region of input layer) and learnable weights, plus existing connection mutations to wire its scalar output into hidden/output layers. NEAT then evolves *which patches* to keep and *where* to place them, rather than evolving from scratch.

A natural next experiment would be a hand-built bake-off in the main system: take a known-good NEAT architecture and replace some hidden nodes with patch matchers, see if matched-parameter-count beats matched-parameter-count without them. But that's the integration step, and we said we'd save it for after Group B produced a clear signal. **It has now.**
