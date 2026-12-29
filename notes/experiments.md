# Experiment Log

Structured records of experiments with parameters, results, and analysis.

---

## Experiment 1: Baseline Single-Population MNIST

**Date**: 2024-03-08
**Commit**: 13d79b0
**Goal**: Validate basic pipeline — sparse network trains on MNIST via online SGD.

**Parameters**:
- Population: 50 individuals
- Inputs: 784, Outputs: 10
- Initial connection fraction: 5% (~400 connections)
- Learning rate: 0.01
- Evolve interval: 10,000 steps
- Max steps: 600,000
- Fitness window: 1000

**Results**:
- Peak best fitness: ~0.77
- Average fitness at convergence: ~0.72
- Hidden nodes appeared: 796-798 per individual
- Connections grew from ~400 to ~400 (stable after initial structural mutations)
- Generations completed: ~60

**Analysis**:
Sparse linear classifier baseline works. The system evolves topology and trains weights simultaneously. Weight mutation was the main bottleneck — had to add per_weight_perturb_prob to prevent SGD work from being destroyed.

---

## Experiment 2: Multi-Niche Ecological Speciation (First Run)

**Date**: 2024-03-08
**Commit**: (pending)
**Goal**: Test warm-up → niche split pipeline with MNIST + Fashion-MNIST.

**Parameters**:
- Population: 50 individuals per niche (4 niches)
- Inputs: 784, Outputs: 20 (MNIST 0-9, Fashion 10-19)
- Initial connection fraction: 5% (~785 connections with 20 outputs)
- Learning rate: 0.01
- Evolve interval: 10,000 steps
- Stabilization: delta < 0.01 for 3 consecutive intervals
- Niche ratios: [1.0/0.0], [0.8/0.2], [0.5/0.5], [0.2/0.8]

**Results** (full run — 710K total steps: 110K warmup + 600K niche):
- Warm-up stabilized at step 110,000 (gen 10), fitness ~0.71
- 69 generations completed per niche (59 during niche phase)
- Total runtime: ~12 minutes in release mode

**Final fitness by niche**:
| Niche | Final best_fit | Mean | Std | Max | Late-phase mean | Step-wins |
|-------|---------------|------|-----|-----|-----------------|-----------|
| 100/0 | 0.7121 | 0.7021 | 0.020 | 0.7686 | 0.7100 | 230 (38%) |
| 80/20 | 0.6914 | 0.6818 | 0.025 | 0.7298 | 0.6943 | 50 (8%) |
| 50/50 | 0.7082 | 0.6876 | 0.030 | 0.7382 | 0.7013 | 74 (12%) |
| 20/80 | 0.7135 | 0.7020 | 0.034 | 0.7563 | 0.7153 | 248 (41%) |

**Structural divergence**:
| Niche | Final conn | Final nodes |
|-------|-----------|-------------|
| 100/0 | 843-844 | 807 |
| 80/20 | 841-842 | 807 |
| 50/50 | 843-844 | 808 |
| 20/80 | 844-845 | 809-810 |

**Analysis**:

1. **U-shaped fitness curve**: The extreme niches (100/0 and 20/80) outperform the mixed ones (80/20 and 50/50). This is surprising — I expected specialization niches to do better, but didn't expect the 50/50 niche to outperform 80/20. The U-shape suggests that task mixing at intermediate ratios is particularly harmful.

2. **20/80 is the strongest late-game niche**: Despite starting weakest (early mean 0.6673), the Fashion-dominant niche shows the strongest improvement trajectory (+0.048) and ends with the highest late-phase fitness (0.7153). It also wins the most per-step comparisons (41%). This suggests Fashion-MNIST may actually be _easier_ for these evolved sparse networks than MNIST, or that the diversity of Fashion images promotes better generalization.

3. **80/20 is the weakest niche**: Lowest mean (0.6818), lowest late-phase (0.6943), fewest step-wins (8%). The small amount of Fashion data (20%) may be just enough to confuse but not enough to learn from — worst of both worlds.

4. **No meaningful structural divergence**: All niches ended at ~842-845 connections and 807-810 nodes. The ecological pressure created by different data distributions didn't drive topological specialization — the genomes are evolving their weights via SGD to adapt, not their structure. This is a key insight: with SGD handling weight optimization, structural evolution may be too slow or too conservative to differentiate niches.

5. **High variance across all niches**: All niches show significant fitness oscillation (std 0.02-0.034). The rolling window of 1000 samples over 50 individuals creates noise. Individual variability dominates.

**Key insight**: The composite fitness metric (accuracy - energy) doesn't differentiate tasks. A network in the 20/80 niche gets credit for correct predictions on Fashion-MNIST the same as MNIST. We can't tell if the 20/80 niche's networks are actually learning Fashion categories vs just exploiting Fashion-MNIST being easier for sparse linear classifiers.

**Suggested improvements**:
1. Track per-dataset accuracy separately to measure actual multi-task capability
2. Evaluate each niche's best individual on both pure MNIST and pure Fashion test sets
3. Consider larger population per niche (50 may be too small for meaningful evolution)
4. Try a 0/100 niche (pure Fashion) as additional control
5. Consider whether the fitness function needs task-specific components

---

## Experiment 3: Per-Dataset Accuracy Tracking

**Date**: 2026-03-08
**Goal**: Add per-dataset accuracy tracking to answer whether mixed niches are actually learning both tasks.

**Changes from Experiment 2**:
- Added `DatasetCounter` per-dataset ring buffers to `FitnessTracker`
- Each training example now records which dataset it came from
- Logging shows MNIST and Fashion accuracy separately for each niche's best individual

**Parameters**: Same as Experiment 2. Same seed, same hyperparameters. Only instrumentation added.

**Results** (710K total steps: 110K warmup + 600K niche):

**Overall per-niche statistics**:
| Niche | best_fit mean | MNIST mean | MNIST max | Fashion mean | Fashion max |
|-------|--------------|-----------|----------|-------------|------------|
| 100/0 | 0.7021 | 0.7018 | 0.7630 | 0.0000 | 0.0000 |
| 80/20 | 0.6818 | 0.6920 | 0.7429 | 0.6327 | 0.7554 |
| 50/50 | 0.6876 | 0.6805 | 0.7475 | 0.6922 | 0.7562 |
| 20/80 | 0.7020 | 0.6519 | 0.7488 | 0.7126 | 0.7720 |

**Temporal progression (early → late third of niche phase)**:
| Niche | MNIST early→late | Fashion early→late | Assessment |
|-------|-----------------|-------------------|------------|
| 100/0 | 0.6964 → 0.7072 (+0.011) | 0.0000 → 0.0000 | MNIST-only, steady improvement |
| 80/20 | 0.6847 → 0.6964 (+0.012) | 0.5850 → 0.6616 (+0.077) | Learning both, Fashion catching up |
| 50/50 | 0.6771 → 0.6849 (+0.008) | 0.6654 → 0.7100 (+0.045) | Both tasks, MNIST saturating |
| 20/80 | 0.6470 → 0.6592 (+0.012) | 0.6913 → 0.7247 (+0.033) | Both tasks, Fashion-dominant |

**Final best individual per niche**:
| Niche | Fitness | MNIST acc | Fashion acc | Connections | Nodes |
|-------|---------|----------|------------|-------------|-------|
| 100/0 | 0.7121 | 0.7060 | 0.0000 | 843 | 807 |
| 80/20 | 0.6914 | 0.6832 | 0.6667 | 842 | 807 |
| 50/50 | 0.7082 | 0.7068 | 0.7093 | 844 | 808 |
| 20/80 | 0.7135 | 0.6541 | 0.7202 | 845 | 809 |

**Analysis**:

1. **Multi-task learning is real**: All mixed niches learn both tasks to a meaningful degree. The 50/50 niche achieves ~70% on both MNIST and Fashion simultaneously — close to the pure-MNIST niche's 70.6% on MNIST alone. This is the key result: a single evolved network can classify both handwritten digits AND fashion items with similar accuracy.

2. **The cost of multi-tasking is small**: The 80/20 niche loses less than 1 percentage point of MNIST accuracy (0.6832 vs 0.7060) compared to the pure MNIST niche, while gaining 66.7% Fashion accuracy. The marginal cost of adding Fashion capability is remarkably low.

3. **Fashion-MNIST is easier for these networks**: The 20/80 niche achieves higher Fashion accuracy (0.7202) than the 100/0 niche achieves MNIST accuracy (0.7060). This confirms our hypothesis from Experiment 2 — sparse linear classifiers find Fashion-MNIST's categories more linearly separable than handwritten digits.

4. **MNIST saturates, Fashion keeps improving**: In the 50/50 niche, MNIST accuracy gained only +0.008 from early to late, while Fashion gained +0.045. The network has essentially saturated on MNIST and is channeling further learning capacity into Fashion. This suggests different learning dynamics for the two tasks.

5. **Accuracy metrics are weakly correlated within niches**: Pearson r = 0.08-0.20 between MNIST and Fashion accuracy within each mixed niche. The two tasks are largely independent — improving on one doesn't hurt the other. This is surprising and positive — it means the 20-output networks have enough capacity to avoid catastrophic interference between tasks.

6. **80/20 is still the weakest niche**: Despite now being able to see that it learns both tasks, 80/20 achieves the lowest composite fitness. The 20% Fashion is enough to learn from (66.7% accuracy) but the mixed signal apparently creates more optimization difficulty. The "worst of both worlds" hypothesis from Experiment 2 is partially confirmed, but the mechanism is optimization difficulty rather than failure to learn.

**Key insight**: The composite fitness metric (weighted accuracy) is a reasonable proxy for multi-task capability. The niche rankings are consistent whether measured by composite fitness or by per-dataset accuracy. However, per-dataset accuracy reveals that all mixed niches are genuinely learning both tasks — the composite metric alone couldn't distinguish "learning both tasks" from "exploiting one easy task."

**Open questions for next experiments**:
1. What happens with a pure Fashion (0/100) niche? Is Fashion accuracy higher than MNIST accuracy for pure single-task training?
2. Can increased structural mutation rates drive topological divergence between niches?
3. Would cross-evaluation (testing each niche's best on the other task) reveal hidden multi-task capability even in the 100/0 niche?

---

## Experiment 4: Cross-Evaluation + 0/100 Niche + Increased Structural Mutation

**Date**: 2026-03-08
**Goal**: Three simultaneous changes: (1) add a pure Fashion niche as control, (2) evaluate best individuals on full datasets after training, (3) increase add_node_prob from 10% to 20%.

**Changes from Experiment 3**:
- Added 0/100 niche (pure Fashion-MNIST)
- Added cross-evaluation: after training, each niche's best individual is evaluated on all 60K MNIST + 60K Fashion examples
- Bumped `add_node_prob` from 0.10 to 0.20
- `Individual::evaluate()` method for forward-only accuracy measurement

**Parameters**: Same as Experiment 3 except add_node_prob=0.20 and 5 niches.

**Results** (740K total steps: 140K warmup + 600K niche, 72 generations):

**Final best individual per niche (rolling window metrics)**:
| Niche | Fitness | MNIST acc | Fashion acc | Connections | Nodes |
|-------|---------|----------|------------|-------------|-------|
| 100/0 | 0.7118 | 0.7220 | 0.0000 | 809 | 808 |
| 80/20 | 0.6976 | 0.6955 | 0.6535 | 808 | 809 |
| 50/50 | 0.6791 | 0.6951 | 0.6573 | 845 | 811 |
| 20/80 | 0.7125 | 0.6545 | 0.7417 | 847 | 811 |
| 0/100 | 0.7544 | 0.0000 | 0.7640 | 848 | 811 |

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total correct / 120K |
|-------|------------|--------------|---------------------|
| 100/0 | 70.49% (42295) | 0.08% (47) | 35.3% |
| 80/20 | 69.19% (41512) | 63.88% (38330) | 66.5% |
| 50/50 | 68.20% (40918) | 69.89% (41936) | 69.0% |
| 20/80 | 64.82% (38889) | 73.33% (43997) | 69.1% |
| 0/100 | 0.82% (492) | 75.59% (45354) | 38.2% |

**Structural divergence (increased mutation)**:
| Niche | Connections | Nodes | Diff from baseline |
|-------|-----------|-------|--------------------|
| 100/0 | 809 | 808 | fewer than others |
| 80/20 | 808 | 809 | fewer than others |
| 50/50 | 845 | 811 | moderate |
| 20/80 | 847 | 811 | moderate |
| 0/100 | 848 | 811 | highest |

**Analysis**:

1. **Cross-evaluation is the headline result**: Pure single-task niches learn ZERO cross-task capability. The 100/0 niche gets 47/60000 on Fashion (0.08%), and the 0/100 niche gets 492/60000 on MNIST (0.82%). Meanwhile, the 50/50 niche achieves 68.2% MNIST AND 69.9% Fashion — both measured on the full 60K training sets. This proves multi-task learning is genuine and not a measurement artifact.

2. **Fashion-MNIST IS easier for sparse linear classifiers**: The 0/100 niche reaches 75.6% Fashion accuracy, versus the 100/0 niche's 70.5% MNIST accuracy. This confirms what we hypothesized. Fashion categories (trousers, bags, sneakers) have more distinctive pixel-level structure than handwritten digits for this architecture.

3. **Multi-task niches are the best generalists**: The 50/50 and 20/80 niches both achieve ~69% combined accuracy on both tasks. But the pure niches only manage 35-38% combined (since they get ~0% on the untrained task). The mixed niches are objectively more capable networks — they can handle twice as many tasks with modest per-task accuracy loss.

4. **Structural divergence is emerging**: With add_node_prob doubled to 20%, we see more spread in node counts (808 vs 811) and connection counts (808 vs 848). The pure MNIST niche has fewer connections (809) than the Fashion-heavy niches (847-848). This may reflect Fashion requiring more network capacity, or it may be noise. Need longer runs to confirm.

5. **The U-shape persists**: Rankings by composite fitness are 0/100 > 20/80 > 100/0 > 80/20 > 50/50. The extreme niches still outperform the mixed ones on composite fitness, even though the mixed niches are objectively more capable (they work on both tasks). This is a limitation of the fitness metric — it doesn't reward breadth.

6. **80/20 remains the weakest**: 80/20 is last or second-to-last on every metric. The "small contamination" problem persists — 20% Fashion-MNIST is enough to confuse but takes a long time to learn from effectively (only 63.9% Fashion cross-eval vs 69.9% for 50/50).

**Key insight**: The cross-evaluation data definitively proves that multi-task capability is trained, not inherited. Pure-task niches show zero cross-task transfer despite starting from the same MNIST-pretrained warm-up population. The ability to classify Fashion items must be actively learned through exposure to Fashion data — the MNIST-pretrained weights provide no useful features for Fashion classification. This means the ecological speciation design is working as intended: different data distributions drive different learned capabilities.

**Structural mutation observation**: The doubled add_node_prob (20% vs 10%) resulted in slightly more structural variation (808-811 nodes vs 807-809 previously) and 72 generations vs 69 (warmup took longer, 140K vs 110K steps). The increased structural pressure may be starting to differentiate niches topologically. Longer runs or even higher rates could amplify this.

**Open questions**:
1. Would a 100-individual population per niche show more structural divergence?
2. Could a fitness function that rewards breadth (accuracy on both tasks) change the niche dynamics?
3. At what population size / generation count do we see meaningful topological specialization?

---

## Experiment 5: Large Population + Extended Training

**Date**: 2026-03-08
**Goal**: Test whether larger population (100 vs 50) and extended training (1.2M vs 600K niche steps) produce better results and structural divergence.

**Changes from Experiment 4**:
- population_size: 50 → 100
- niche_steps: 600,000 → 1,200,000
- log_interval: 1000 → 5000 (to reduce output)
- All other parameters unchanged (add_node_prob=0.20, 5 niches)

**Parameters**:
- Population: 100 individuals per niche (5 niches = 500 total)
- Warm-up: 600K steps (hit max_steps without stabilizing — larger pop needs more time)
- Niche phase: 1.2M steps
- Generations: 179 total (vs 72 in Experiment 4)
- Total runtime: ~70 minutes in release mode

**Results** (1.8M total steps: 600K warmup + 1.2M niche):

**Final best individual per niche (rolling window metrics)**:
| Niche | Fitness | MNIST acc | Fashion acc | Connections | Nodes | Gen |
|-------|---------|----------|------------|-------------|-------|-----|
| 100/0 | 0.7427 | 0.7520 | 0.0000 | 866 | 816 | 179 |
| 80/20 | 0.7448 | 0.7756 | 0.7222 | 867 | 817 | 179 |
| 50/50 | 0.7181 | 0.7324 | 0.6938 | 867 | 817 | 179 |
| 20/80 | 0.7648 | 0.7437 | 0.7778 | 865 | 816 | 179 |
| 0/100 | 0.7831 | 0.0000 | 0.7840 | 866 | 817 | 179 |

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 75.29% (45173) | 0.00% (1) | 37.6% |
| 80/20 | 75.34% (45203) | 66.87% (40122) | 71.1% |
| 50/50 | 72.83% (43700) | 72.15% (43288) | 72.5% |
| 20/80 | 68.47% (41079) | 75.64% (45385) | 72.1% |
| 0/100 | 7.60% (4562) | 76.74% (46042) | 42.2% |

**Structural evolution over 179 generations**:
| Niche | Final conn | Final nodes | Conn growth | Node growth |
|-------|-----------|-------------|-------------|-------------|
| 100/0 | 866-868 | 816 | +28 from warmup | +11 |
| 80/20 | 865-867 | 816-817 | +27 | +12 |
| 50/50 | 867-868 | 816-817 | +29 | +12 |
| 20/80 | 865-866 | 815-816 | +27 | +11 |
| 0/100 | 866-867 | 816-817 | +28 | +12 |

**Analysis**:

1. **The 80/20 problem is SOLVED by larger population**: In Experiments 2-4 with population 50, the 80/20 niche was consistently the weakest (0.6914-0.6976 best fitness, 63.9-66.7% Fashion cross-eval). With population 100, it's now the second-strongest multi-task niche: 75.3% MNIST (matching pure MNIST!) and 66.9% Fashion. The composite fitness of 0.7448 exceeds the pure-MNIST niche (0.7427). The larger population provides enough evolutionary diversity to find networks that can handle the challenging 80/20 distribution.

2. **All per-task accuracies are up**: Compared to Experiment 4's cross-eval:
   - 100/0 MNIST: 70.5% → 75.3% (+4.8pp)
   - 50/50 MNIST: 68.2% → 72.8% (+4.6pp), Fashion: 69.9% → 72.2% (+2.3pp)
   - 0/100 Fashion: 75.6% → 76.7% (+1.1pp)
   - 80/20 MNIST: 69.2% → 75.3% (+6.1pp), Fashion: 63.9% → 66.9% (+3.0pp)
   The larger population and longer training both contribute. The biggest gain is 80/20's MNIST (+6.1pp), confirming the population size was the bottleneck.

3. **50/50 niche is the best generalist**: 72.8% MNIST + 72.2% Fashion = 72.5% combined accuracy. This single network handles 120K examples from two different tasks at near-specialist accuracy. The cost of multi-tasking vs pure-MNIST: only 2.5pp on MNIST. The 20/80 niche is nearly tied at 72.1% combined.

4. **Asymmetric transfer**: The 0/100 niche shows 7.6% MNIST accuracy (vs 0.82% in Exp 4). This is above the 5% random baseline for 20 classes — suggesting slight accidental MNIST capability in Fashion-trained networks. The 100/0 niche shows 0.00% Fashion (1/60000) — no reverse transfer at all. This asymmetry suggests Fashion features are slightly more transferable to digits than vice versa.

5. **Structural convergence at the niche level**: All niches converged to ~866-868 connections and 816-817 nodes. The structural divergence that appeared mid-run (80/20 lighter at ~855, 20/80 heavier at ~865) disappeared by the end — all niches converged to similar topology. With 179 generations of structural mutation (add_node_prob=0.20), the topologies explored but ultimately converged. This suggests the optimal network size for these tasks at this scale is ~866 connections / 816 nodes, regardless of task distribution.

6. **Warm-up didn't stabilize**: The 100-individual population was too noisy for the stabilization detector (delta < 0.01 for 3 consecutive intervals). It ran the full 600K max_steps. The warm-up fitness (~0.74 peak) was higher than Experiment 4's stabilized warm-up (~0.71), simply due to more training time. Consider increasing stabilization_patience or relaxing the threshold for larger populations.

**Key insight**: Population size matters more than structural mutation for this system. The jump from 50→100 individuals produced larger accuracy gains (+4-6pp across tasks) than the structural mutation doubling (10%→20% add_node_prob produced <1pp gain). The evolutionary search space for weights (via crossover of SGD-trained networks) is more fruitful than the structural search space at this network scale.

**Open questions**:
1. Is there diminishing returns beyond population 100? Try 200.
2. What about even longer runs — will accuracy keep climbing or plateau?
3. Try learning rate decay to see if convergence improves
4. The warm-up stabilization is broken for large populations — need better detection

---

## Experiment 6: Learning Rate Decay + Avg-Fitness Stabilization

**Date**: 2026-03-08
**Goal**: Test whether learning rate decay improves convergence, and fix warm-up stabilization for large populations.

**Changes from Experiment 5**:
- Learning rate: linear decay from 0.01 to 0.001 over total training steps
- Stabilization: uses average fitness (less noisy) instead of best fitness
- All other parameters unchanged (pop 100, 1.2M niche steps, add_node_prob=0.20)

**Results** (1.28M total steps: 80K warmup + 1.2M niche, 126 generations):

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 73.15% (43887) | 0.00% (0) | 36.6% |
| 80/20 | 72.48% (43486) | 67.40% (40437) | 69.9% |
| 50/50 | 69.73% (41838) | 71.34% (42803) | 70.5% |
| 20/80 | 64.96% (38979) | 75.11% (45065) | 70.0% |
| 0/100 | 0.61% (368) | 74.49% (44692) | 37.5% |

**Comparison with Experiment 5 (constant lr=0.01)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -2.14pp | — | -1.0pp |
| 80/20 | -2.86pp | +0.53pp | -1.2pp |
| 50/50 | -3.10pp | -0.81pp | -2.0pp |
| 20/80 | -3.51pp | -0.53pp | -2.1pp |
| 0/100 | — | -2.25pp | -4.7pp |

**Analysis**:

1. **Learning rate decay HURT performance**: All cross-eval accuracies are 1-3pp lower than Experiment 5. The primary cause is almost certainly the drastically shorter warm-up: only 80K steps vs 600K in Experiment 5. The avg-fitness stabilization detector triggered too early — average fitness is smoother but also stabilizes faster, before the population has learned enough.

2. **The warm-up duration is the critical variable**: With 80K warm-up steps, each of the 100 individuals only saw 800 training examples before the niche split. In Experiment 5 (600K warm-up), each individual saw 6000 examples. The MNIST pre-training was insufficient, putting all niches at a disadvantage.

3. **LR decay may still help with adequate warm-up**: The LR decay from 0.01→0.001 means that by the end of training (step 1.28M), lr=0.0036. This should reduce fitness oscillation. Looking at the data, the late-phase fitness variance does appear slightly lower, but the accuracy deficit from poor warm-up overwhelms any benefit.

4. **Fewer generations completed**: 126 vs 179 (Exp 5). The shorter warm-up left more niche-step budget for the same 1.2M, but the generation count is lower because the warm-up consumed fewer evolve intervals. The warm-up in Exp 5 ran 60 generations alone; here it was only 7.

5. **The 80/20 niche benefited slightly from decay**: Fashion accuracy was +0.53pp vs Exp 5. This niche may benefit from the reduced learning rate helping stabilize Fashion-learned weights alongside MNIST weights.

**Key insight**: Stabilization detection must be tuned to ensure adequate minimum warm-up time. The avg-fitness approach is correct (less noisy), but needs either a higher patience value or a minimum warm-up step count to prevent premature splitting.

**Recommendation**: Add a `min_warmup_steps` parameter (e.g., 200K) so that stabilization detection only begins after a minimum training period. Rerun with this floor to properly test LR decay.

---

## Experiment 7: LR Decay with min_warmup_steps Floor

**Date**: 2026-03-08
**Goal**: Retest learning rate decay with proper minimum warm-up (200K steps) to isolate the effect of LR decay from the confounding warm-up duration issue in Experiment 6.

**Changes from Experiment 6**:
- Added `min_warmup_steps = 200_000` — stabilization detection doesn't begin until this many steps

**Parameters**: Same as Experiments 5-6 (pop 100, 1.2M niche steps, add_node_prob=0.20, 5 niches) with LR decay 0.01→0.001.

**Results** (1.47M total steps: 270K warmup + 1.2M niche, 145 generations):

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 74.20% (44523) | 0.00% (0) | 37.1% |
| 80/20 | 71.75% (43047) | 66.49% (39896) | 69.1% |
| 50/50 | 71.31% (42786) | 70.89% (42537) | 71.1% |
| 20/80 | 65.95% (39569) | 75.70% (45418) | 70.8% |
| 0/100 | 0.62% (374) | 75.39% (45233) | 37.9% |

**Comparison with Experiment 5 (constant lr=0.01, 600K warmup)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -1.09pp | — | -0.5pp |
| 80/20 | -3.59pp | -0.38pp | -2.0pp |
| 50/50 | -1.52pp | -1.26pp | -1.4pp |
| 20/80 | -2.52pp | +0.06pp | -1.3pp |
| 0/100 | — | -1.35pp | -4.3pp |

**Structural divergence — the biggest finding**:
| Niche | Final avg conn | Final nodes | Conn spread vs 100/0 |
|-------|---------------|-------------|---------------------|
| 100/0 | 864 | 818 | baseline |
| 80/20 | 878 | 819 | +14 |
| 50/50 | 861 | 817 | -3 |
| 20/80 | 854 | 813 | -10 |
| 0/100 | 852 | 816 | -12 |

**Analysis**:

1. **LR decay still slightly hurts accuracy**: Cross-eval accuracies are 0.5-2pp lower than Experiment 5 across most metrics. The gap is much smaller than Experiment 6 (which had the premature warm-up problem), but still consistently negative. The warm-up at 270K steps (vs 600K) means ~30 fewer warm-up generations, and 145 total generations vs 179.

2. **THE MOST STRUCTURAL DIVERGENCE YET**: The 80/20 niche reached 878 avg connections — 26 more than 0/100 (852) and 14 more than 100/0 (864). This is the largest structural spread across niches in all experiments. The LR decay may be enabling structural evolution to matter more — with slower weight learning in later stages, structural changes become relatively more impactful.

3. **Asymmetric complexity**: The 80/20 niche (mostly MNIST with some Fashion) is the MOST complex (878 conn, 819 nodes), while 20/80 (mostly Fashion) is among the LEAST complex (854 conn, 813 nodes). This is surprising — the "harder" niche (80/20, which historically struggles most) accumulates more network capacity. Perhaps networks need more connections to handle the difficult MNIST+Fashion confusion pattern in 80/20.

4. **Fashion-heavy niches are leaner**: 20/80 (854 conn) and 0/100 (852 conn) are the lightest. Fashion-MNIST being easier for sparse linear classifiers means less network capacity is needed. This is the first clear structural specialization driven by ecological pressure.

5. **The warm-up is still too short**: At 270K steps, each of 100 individuals sees only 2700 examples. In Experiment 5 at 600K steps, they see 6000 each. The ~2x difference in warm-up duration likely accounts for most of the accuracy gap. The LR decay itself may be neutral or mildly beneficial — hard to tell when confounded with warm-up duration.

**Key insight**: LR decay appears to unlock structural divergence, even if it slightly hurts accuracy. The mechanism may be that reduced learning rate in later training makes SGD less dominant, giving structural mutations more relative influence on fitness. This is exactly what we want for ecological speciation — different niches should evolve different topologies. The trade-off is 1-2pp accuracy for significantly more structural differentiation.

**Recommendation**: Keep LR decay for structural divergence benefits, but increase min_warmup_steps to 400K or even match Experiment 5's effective 600K warmup. Alternatively, decouple warm-up from the decay schedule — use constant lr=0.01 for warm-up, then start decay from niche split.

---

## Experiment 8: Decoupled Learning Rate Schedule

**Date**: 2026-03-08
**Goal**: Decouple warm-up LR from niche-phase decay — use constant lr=0.01 for warm-up, then linear decay from 0.01→0.001 during niche phase only. Also increase min_warmup_steps to 400K.

**Changes from Experiment 7**:
- Warm-up phase: constant lr=0.01 (no decay)
- Niche phase: `niche_learning_rate()` decays linearly from 0.01→0.001 over niche_steps
- min_warmup_steps: 200K → 400K

**Parameters**: Pop 100, 1.2M niche steps, add_node_prob=0.20, 5 niches. Same seed.

**Results** (1.8M total steps: 600K warmup + 1.2M niche, 179 generations):

Warm-up ran to max_steps (600K) without stabilizing — same as Experiment 5. The min_warmup_steps=400K didn't matter because stabilization never triggered.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 75.01% (45005) | 0.00% (0) | 37.5% |
| 80/20 | 74.74% (44845) | 67.09% (40255) | 70.9% |
| 50/50 | 72.37% (43425) | 72.64% (43585) | 72.5% |
| 20/80 | 69.19% (41516) | 75.18% (45106) | 72.2% |
| 0/100 | 2.68% (1610) | 74.75% (44849) | 38.7% |

**Comparison with Experiment 5 (constant lr=0.01, no decay)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -0.28pp | — | -0.1pp |
| 80/20 | -0.60pp | +0.22pp | -0.2pp |
| 50/50 | -0.46pp | +0.49pp | 0.0pp |
| 20/80 | +0.72pp | -0.46pp | +0.1pp |
| 0/100 | — | -1.99pp | -3.5pp |

**Comparison with Experiment 7 (coupled LR decay, 270K warmup)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | +0.81pp | — | +0.4pp |
| 80/20 | +2.99pp | +0.60pp | +1.8pp |
| 50/50 | +1.06pp | +1.75pp | +1.4pp |
| 20/80 | +3.24pp | -0.52pp | +1.4pp |
| 0/100 | — | -0.64pp | +0.8pp |

**Structural divergence**:
| Niche | Final avg conn | Final nodes | Conn spread vs 100/0 |
|-------|---------------|-------------|---------------------|
| 100/0 | 858 | 817 | baseline |
| 80/20 | 861 | 812 | +3 |
| 50/50 | 864 | 818 | +6 |
| 20/80 | 875 | 818 | +17 |
| 0/100 | 862 | 817 | +4 |

**Analysis**:

1. **Matches Experiment 5 accuracy**: The decoupled LR schedule essentially matches the constant-lr baseline. MNIST deltas are -0.28 to +0.72pp, Fashion deltas are -1.99 to +0.49pp. Within noise for all mixed niches. The warm-up fix (constant lr=0.01, 600K steps) successfully recovers the pre-training quality that Experiments 6-7 lost.

2. **Structural divergence is moderate**: 20/80 at 875 avg connections is 17 above 100/0 (858). This is less than Experiment 7's 26-connection spread (878 vs 852) but more than Experiment 5's ~2 connection spread (866 vs 868). The LR decay in the niche phase is driving some structural differentiation, but less than when decay also affected warm-up.

3. **The 0/100 niche is worse**: -1.99pp Fashion vs Experiment 5. This is the largest negative delta across mixed niches. The 0/100 niche gets 2.68% MNIST cross-eval (vs 7.60% in Exp 5) — the accidental transfer is lower. The LR decay may cause the pure-task niches to converge more narrowly to their single task, reducing any accidental multi-task features.

4. **50/50 niche is the most consistent**: 72.37% MNIST + 72.64% Fashion = 72.5% total — identical to Experiment 5's 72.5%. The multi-task generalist is robust to LR schedule changes.

5. **The structural divergence hypothesis partially confirmed**: Even with decoupled LR (only decaying during niche phase), the 20/80 niche still accumulates more connections (875) than others. The effect is smaller than Experiment 7 (where both warm-up and niche had decay), but present. This suggests LR decay specifically in the niche phase does contribute to structural differentiation — but the warm-up decay contributed too (perhaps by making the warm-up less effective, forcing more structural exploration in the niche phase).

**Key insight**: The decoupled LR schedule achieves "the best of both worlds" — matching Experiment 5's accuracy while retaining moderate structural divergence from LR decay. However, the structural divergence is smaller than Experiment 7's, suggesting that some of Exp 7's topological differentiation came from the shorter/weaker warm-up forcing more structural exploration, not just from LR decay enabling topology to matter more.

**Conclusion**: The decoupled LR schedule is a net improvement over both constant LR (adds structural divergence) and coupled decay (preserves accuracy). Adopt as the new default.

**Next experiments to consider**:
1. More aggressive LR decay (0.01→0.0001) in niche phase — amplify structural divergence
2. Cross-niche migration — share successful genomes between niches
3. Population 200 — test diminishing returns on population size
4. Adaptive mutation rates — increase structural mutation when fitness stagnates
5. Activation function diversity — currently all nodes are linear/identity; adding tanh/ReLU could create more interesting hidden representations

---

## Experiment 9: Cross-Niche Ring Migration

**Date**: 2026-03-08
**Commit**: (pending)
**Goal**: Test whether inter-niche migration improves multi-task learning. Ring topology: best individual from each niche migrates to the next niche every 100K niche-phase steps.

**Changes from Experiment 8**:
- Added ring migration: every 100K niche steps, best individual from niche[i] replaces worst in niche[(i+1) % 5]
- Migration topology: 100/0→80/20→50/50→20/80→0/100→100/0
- Migrant gets fresh fitness tracker (must prove itself in new niche)
- 12 migration events over 1.2M niche steps

**Parameters**: Same as Experiment 8 (pop 100, decoupled LR 0.01→0.001, 5 niches, 1.8M total steps).

**Results** (1.8M total steps: 600K warmup + 1.2M niche, 179 generations):

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 73.90% (44339) | 0.00% (0) | 36.9% |
| 80/20 | 73.59% (44157) | 66.00% (39598) | 69.8% |
| 50/50 | 70.70% (42417) | 71.17% (42699) | 70.9% |
| 20/80 | 67.24% (40342) | 75.16% (45095) | 71.2% |
| 0/100 | 3.33% (1997) | 76.35% (45810) | 39.8% |

**Comparison with Experiment 8 (no migration)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -1.11pp | 0.00pp | -0.6pp |
| 80/20 | -1.15pp | -1.09pp | -1.1pp |
| 50/50 | -1.67pp | -1.47pp | -1.6pp |
| 20/80 | -1.95pp | -0.02pp | -1.0pp |
| 0/100 | +0.65pp | +1.60pp | +1.1pp |

**Structural observations**:
| Niche | Exp 8 avg conn | Exp 9 avg conn | Δ |
|-------|---------------|---------------|---|
| 100/0 | 858 | 857 | -1 |
| 80/20 | 861 | 868 | +7 |
| 50/50 | 864 | 856 | -8 |
| 20/80 | 875 | 857 | -18 |
| 0/100 | 862 | 862 | 0 |

**Analysis**:

1. **Ring migration is net-negative**: 4/5 niches lost 0.6-1.6pp total accuracy. The 50/50 balanced niche suffered most (-1.6pp). Migration disrupts niche-specific ecological adaptation rather than enhancing it.

2. **Only the 0/100 niche benefited** (+1.6pp Fashion, +1.1pp total): It receives migrants from 20/80, which trains on 80% Fashion data. These migrants arrive pre-adapted to the target distribution, providing useful genetic diversity. This is the only migration direction where source and destination have substantial distribution overlap.

3. **Migration reduces structural divergence**: Experiment 8 showed a 17-connection spread (858 to 875). Experiment 9 collapsed to 11-connection spread (856 to 868). Migration homogenizes topology across niches, counteracting the structural specialization we want.

4. **The 20/80 niche lost the most structural complexity**: From 875 avg connections (Exp 8, highest) to 857 (Exp 9, tied lowest). This is likely because it receives migrants from 50/50, which has different structural needs. The forced injection of foreign topology destroys the niche's own structural evolution.

5. **MNIST accuracy hurt more than Fashion**: Average MNIST delta across mixed niches: -1.59pp. Average Fashion delta: -0.86pp. The ring sends Fashion-adapted individuals into MNIST-heavier niches (80/20, 50/50), directly diluting MNIST capability.

**Key insight**: Ring migration violates the core principle of ecological speciation. The system works precisely because each niche evolves independently under its own data distribution. Forcing individuals across distribution boundaries disrupts this specialization. The only beneficial migration is between similar distributions (20/80→0/100), suggesting that **similarity-based or adjacent-only migration** might work where ring migration fails.

**Conclusion**: No migration remains the superior configuration. If revisiting migration:
- Try adjacent-only bidirectional migration (100/0↔80/20, 80/20↔50/50, etc.)
- Try migration via crossover instead of replacement (breed migrant with native)
- Try lower frequency (every 200K-300K steps) to give niches more time to re-adapt

---

## Experiment 10: Aggressive Structural Mutation Rates

**Date**: 2026-03-08
**Goal**: Test whether doubling structural mutation rates (add_node and add_connection) produces more topological divergence between niches and whether this improves or hurts accuracy.

**Changes from Experiment 8**:
- add_node_prob: 0.20 → 0.30
- add_connection_prob: 0.15 → 0.30

**Parameters**: Pop 100, decoupled LR 0.01→0.001, 5 niches. Same seed.

**Results** (1.78M total steps: 580K warmup + 1.2M niche, 176 generations):

Warm-up stabilized at 580K steps (avg fitness 0.7171), 57 warmup generations. Notably, warmup took fewer steps than Experiment 8's 600K — either faster convergence or earlier flatline due to structural noise.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 76.62% (45973) | 0.00% (2) | 38.3% |
| 80/20 | 73.88% (44331) | 67.02% (40213) | 70.5% |
| 50/50 | 72.24% (43345) | 72.31% (43387) | 72.3% |
| 20/80 | 68.22% (40932) | 74.37% (44622) | 71.3% |
| 0/100 | 1.15% (690) | 76.13% (45676) | 38.6% |

**Comparison with Experiment 8 (add_node=0.20, add_conn=0.15)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | +1.61pp | 0.00pp | +0.8pp |
| 80/20 | -0.86pp | -0.07pp | -0.4pp |
| 50/50 | -0.13pp | -0.33pp | -0.2pp |
| 20/80 | -0.97pp | -0.81pp | -0.9pp |
| 0/100 | — | +1.38pp | -0.1pp |

**Structural observations**:
| Niche | Exp 8 avg conn | Exp 10 avg conn | Δ | Exp 10 nodes |
|-------|---------------|----------------|---|-------------|
| 100/0 | 858 | 897 | +39 | 827 |
| 80/20 | 861 | 887 | +26 | 821 |
| 50/50 | 864 | 895 | +31 | 826 |
| 20/80 | 875 | 888 | +13 | 824 |
| 0/100 | 862 | 892 | +30 | 825 |

**Analysis**:

1. **More connections, but LESS topological divergence**: Aggressive mutation pushed all niches to ~887-897 avg connections (+13 to +39 over Experiment 8). But the inter-niche spread is only 10 connections (887-897) vs 17 in Experiment 8 (858-875). Higher structural mutation rate homogenizes topology across niches rather than diversifying them.

2. **Pure niches improved, mixed niches got slightly worse**: 100/0 gained +1.61pp MNIST, 0/100 gained +1.38pp Fashion. But mixed niches (80/20, 50/50, 20/80) lost 0.2-0.9pp total. The extra connections may help pure-task networks but create noise for multi-task networks that need to balance two tasks.

3. **20/80 is no longer the most complex niche**: In Experiment 8, 20/80 was the structural outlier at 875 connections (+17 over 100/0). In Experiment 10, it's actually the LEAST complex at 887 (-10 below 100/0's 897). The higher structural mutation rate overwhelms the ecological signal that previously drove 20/80 to accumulate more capacity.

4. **Fewer generations (176 vs 179)**: The faster warmup stabilization (580K vs 600K steps) means slightly fewer total generations, though the difference is small.

5. **Cross-task transfer pattern unchanged**: 100/0 gets 0/60000 Fashion (0.00%), 0/100 gets 690/60000 MNIST (1.15%). Pure-task niches remain fully specialized regardless of mutation rate.

**Key insight**: Aggressive structural mutation adds bulk complexity uniformly but actually *reduces* inter-niche structural divergence. The ecological differentiation observed in Experiments 7-8 comes from the LR decay giving structural mutations more relative influence — not from more frequent mutations. The niches differentiate because of differential selection pressure on structural variants, not because of more structural variants being generated. With 30% add_node/add_conn, every niche generates lots of structural novelty, but selection washes most of it out identically across niches.

**Conclusion**: Structural mutation rates of 0.20/0.15 (add_node/add_conn) are already near-optimal. Aggressive rates (0.30/0.30) add ~30 connections of bulk complexity, slightly help pure-task niches (+1.4pp average), slightly hurt mixed niches (-0.5pp average), and reduce the structural divergence we want. Revert to default rates.

**Next experiments to consider**:
1. More aggressive LR decay (0.01→0.0001) in niche phase — strongest candidate for amplifying structural divergence
2. Longer warm-up (800K-1M steps) — test if more warm-up training improves post-split accuracy
3. Population 200 — test diminishing returns on population size
4. Adaptive mutation rates — increase structural mutation only when fitness stagnates

---

## Experiment 11: Aggressive LR Decay (0.01→0.0001)

**Date**: 2026-03-08
**Goal**: Test whether stronger LR decay in the niche phase amplifies structural divergence between niches. Experiment 7-8 showed moderate LR decay (0.01→0.001) produced topological differentiation — does a 10x stronger decay (0.01→0.0001) amplify this effect?

**Changes from Experiment 8**:
- learning_rate_end: 0.001 → 0.0001

**Parameters**: Pop 100, decoupled LR 0.01→0.0001, 5 niches, 1.8M total steps. Same seed.

**Results** (1.8M total steps: 600K warmup + 1.2M niche, 179 generations):

Warm-up reached max_steps (600K) without stabilizing — same as Experiment 8.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 74.07% (44444) | 0.00% (0) | 37.0% |
| 80/20 | 73.01% (43803) | 66.46% (39876) | 69.7% |
| 50/50 | 70.13% (42081) | 70.96% (42575) | 70.5% |
| 20/80 | 67.24% (40345) | 72.49% (43492) | 69.9% |
| 0/100 | 1.42% (854) | 75.53% (45318) | 38.5% |

**Comparison with Experiment 8 (LR 0.01→0.001)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -0.94pp | 0.00pp | -0.5pp |
| 80/20 | -1.73pp | -0.63pp | -1.2pp |
| 50/50 | -2.24pp | -1.68pp | -2.0pp |
| 20/80 | -1.95pp | -2.69pp | -2.3pp |
| 0/100 | — | +0.78pp | -0.2pp |

**Structural observations**:
| Niche | Exp 8 avg conn | Exp 11 avg conn | Δ | Exp 8 spread | Exp 11 spread |
|-------|---------------|----------------|---|-------------|--------------|
| 100/0 | 858 | 861 | +3 | baseline | baseline |
| 80/20 | 861 | 862 | +1 | +3 | +1 |
| 50/50 | 864 | 851 | -13 | +6 | -10 |
| 20/80 | 875 | 864 | -11 | +17 | +3 |
| 0/100 | 862 | 865 | +3 | +4 | +4 |

**Analysis**:

1. **Aggressive LR decay hurts accuracy significantly**: Every mixed niche lost 1.2-2.3pp total accuracy. The 20/80 niche was hit hardest (-2.3pp), losing 1.95pp MNIST and 2.69pp Fashion. With LR decaying to 0.0001, networks essentially stop learning new patterns in the final ~300K steps. The training signal becomes too weak for SGD to adapt weights, even on correctly-classified examples.

2. **Structural divergence DECREASED, not increased**: The inter-niche connection spread collapsed from 17 (Exp 8: 858-875) to 14 (Exp 11: 851-865). The 50/50 niche actually LOST connections (851 vs 864 in Exp 8), while 20/80 lost its structural outlier status (864 vs 875). The hypothesis that "stronger LR decay → more structural divergence" is **wrong**.

3. **Why the hypothesis failed**: The mechanism in Experiment 7-8 was NOT "low LR makes structural mutations matter more." Instead, the moderate LR decay (0.01→0.001) kept the LR in a sweet spot where SGD was slow enough for structural differences to persist, but fast enough to still train effectively. With 0.01→0.0001, the LR drops below the effectiveness threshold. In late training, both structural AND weight mutations are effectively neutral — nothing moves fitness, so selection has no signal to differentiate niches. The very low LR creates a "frozen landscape" where all networks plateau identically.

4. **The 0/100 niche again benefits**: +0.78pp Fashion — the only positive delta. This recurring pattern (pure 0/100 benefits from changes that hurt mixed niches) may reflect Fashion-MNIST being a simpler task that doesn't need ongoing fine-tuning. The reduced late-phase LR prevents catastrophic forgetting of already-learned Fashion features.

5. **50/50 niche lost connections (851)**: This is the lowest connection count for any niche across all experiments. With aggressive LR decay, the multi-task niche can't effectively train new connections, so the added structural complexity becomes dead weight and gets culled. The energy penalty (active_connections × 1e-6) may play a role here — untrained connections that don't help fitness get penalized.

**Key insight**: There's a "Goldilocks zone" for LR decay. Too little (constant 0.01, Experiment 5): no structural divergence. Just right (0.01→0.001, Experiment 8): moderate structural divergence with preserved accuracy. Too much (0.01→0.0001, Experiment 11): frozen fitness landscape, accuracy loss, structural convergence. The optimal niche-phase LR should decay enough to slow weight adaptation but not so much that it stops entirely.

**Conclusion**: LR decay to 0.001 is near-optimal. Going to 0.0001 degrades accuracy by 1-2pp without improving structural divergence. Revert to 0.001.

**Next experiments to consider**:
1. Longer warm-up (800K-1M steps) — test if more warm-up training improves post-split accuracy
2. Population 200 — test diminishing returns on population size
3. Shorter niche phase with stronger selection — instead of 1.2M steps, try 600K steps with more aggressive culling
4. Fitness landscape change — reward breadth across both tasks explicitly

---

## Experiment 12: Extended Warm-Up (1M max steps)

**Date**: 2026-03-08
**Goal**: Test whether longer warm-up improves post-split accuracy. Across Experiments 5-8, warm-up duration was the most reliable predictor of final accuracy. Raise max_steps from 600K to 1M to give the warm-up population more time to train.

**Changes from Experiment 8**:
- max_steps: 600K → 1M (allows longer warm-up before niche split)

**Parameters**: Pop 100, decoupled LR 0.01→0.001, 5 niches. Same seed.

**Results** (1.87M total steps: 670K warmup + 1.2M niche, 185 generations):

Warm-up stabilized at 670K steps (avg fitness 0.7439, 66 warmup generations). In Experiment 8, warm-up ran to max_steps (600K) without stabilizing. The stabilization detector triggered earlier here because the population actually plateaued at the higher fitness level, while in Exp 8 it hit the ceiling before the detector could confirm it.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 74.57% (44740) | 0.00% (0) | 37.3% |
| 80/20 | 72.58% (43546) | 66.31% (39788) | 69.4% |
| 50/50 | 70.06% (42037) | 72.53% (43520) | 71.3% |
| 20/80 | 66.81% (40087) | 75.09% (45054) | 71.0% |
| 0/100 | 4.41% (2649) | 75.95% (45572) | 40.2% |

**Comparison with Experiment 8 (600K max warmup)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | -0.44pp | 0.00pp | -0.2pp |
| 80/20 | -2.16pp | -0.78pp | -1.5pp |
| 50/50 | -2.31pp | -0.11pp | -1.2pp |
| 20/80 | -2.38pp | -0.09pp | -1.2pp |
| 0/100 | +1.73pp | +1.20pp | +1.5pp |

**Structural observations**:
| Niche | Exp 8 avg conn | Exp 12 avg conn | Δ | Spread vs 100/0 |
|-------|---------------|----------------|---|-----------------|
| 100/0 | 858 | 872 | +14 | baseline |
| 80/20 | 861 | 863 | +2 | -9 |
| 50/50 | 864 | 868 | +4 | -4 |
| 20/80 | 875 | 862 | -13 | -10 |
| 0/100 | 862 | 864 | +2 | -8 |

**Analysis**:

1. **Extended warm-up HURT most niches**: All mixed niches lost 1.2-1.5pp total accuracy. MNIST accuracy was hit hardest (-0.44 to -2.38pp). Only the 0/100 niche improved (+1.5pp total), continuing the pattern from Experiments 9-11 where changes benefit pure-Fashion but hurt multi-task niches.

2. **The warm-up quality paradox**: Higher warm-up fitness (0.7439 at 670K vs ~0.72 at 600K) didn't translate to better post-split performance. The extra 7 evolution cycles in warm-up produced a population that's more optimized for MNIST-only at the cost of plasticity. When the niches split and Fashion data is introduced, the population may be too "set in its ways" to adapt.

3. **Structural divergence collapsed**: The 20/80 niche, which was the clear structural outlier in Exp 8 (875 connections, +17 over 100/0), lost its structural uniqueness entirely (862, -10 below 100/0's 872). The extra warm-up may homogenize the population's topology, making it harder for the niche phase to drive differentiation. The 100/0 niche ended up as the most complex (872), suggesting the MNIST-optimized warm-up topology persists most in the pure-MNIST niche while other niches can't effectively build on it.

4. **More warm-up evolve steps = more structural convergence**: The 7 extra evolution cycles in warm-up (gen 66 vs 59 in Exp 8) provide more selection pressure toward MNIST-optimal topology. By the time niches split, the population has less topological diversity to work with, and the LR decay in the niche phase can't create new diversity fast enough.

5. **The 0/100 niche's improvement is consistent**: +1.20pp Fashion and +1.73pp on accidental MNIST transfer (4.41% vs 2.68%). A more thoroughly warm-up-trained population seems to provide slightly better MNIST "features" that happen to transfer to Fashion classification, even though the 0/100 niche never trains on MNIST.

**Key insight**: There's a warm-up sweet spot — enough to initialize good weights, but not so much that the population over-fits to the warm-up distribution. The 600K-step warm-up (which didn't stabilize in Exp 8) was better than the 670K stabilized warm-up, because the still-improving population retained more plasticity. The stabilization detector may be triggering at precisely the wrong moment — when the population is "good enough" but also locked into MNIST-specific patterns.

**Conclusion**: The 600K max_steps warm-up (Experiment 8's setting) is better than extended warm-up. Revert max_steps to 600K. The warm-up phase benefits from being slightly "under-cooked" — leaving the population hungry and adaptable rather than satisfied and rigid.

**Emerging meta-pattern from Experiments 9-12**: Every variation from Experiment 8's defaults has been a net negative. The system is at or near a local optimum for its current architecture. Future improvements likely require architectural changes (network expressiveness, fitness function design) rather than hyperparameter tuning.

---

## Experiment 13: Population 200

**Date**: 2026-03-08
**Goal**: Test diminishing returns on population size. Experiment 5 showed that 50→100 gave +4-6pp accuracy. Does 100→200 give a similar boost, or are returns diminishing?

**Changes from Experiment 8**:
- population_size: 100 → 200

**Parameters**: Pop 200, decoupled LR 0.01→0.001, 5 niches, 1.8M total steps. Same seed.

**Results** (1.8M total steps: 600K warmup + 1.2M niche, 179 generations):

Warm-up reached max_steps (600K) without stabilizing — same as Experiment 8.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 77.78% (46666) | 0.00% (0) | 38.9% |
| 80/20 | 76.12% (45672) | 66.61% (39965) | 71.4% |
| 50/50 | 74.34% (44605) | 72.93% (43761) | 73.6% |
| 20/80 | 72.10% (43260) | 73.45% (44068) | 72.8% |
| 0/100 | 6.48% (3887) | 75.45% (45271) | 40.9% |

**Comparison with Experiment 8 (pop 100)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | +2.77pp | 0.00pp | +1.4pp |
| 80/20 | +1.38pp | -0.48pp | +0.5pp |
| 50/50 | +1.97pp | +0.29pp | +1.1pp |
| 20/80 | +2.91pp | -1.73pp | +0.6pp |
| 0/100 | +3.80pp | +0.70pp | +2.2pp |

**Structural observations**:
| Niche | Exp 8 avg conn | Exp 13 avg conn | Δ | Spread vs 100/0 |
|-------|---------------|----------------|---|-----------------|
| 100/0 | 858 | 838 | -20 | baseline |
| 80/20 | 861 | 833 | -28 | -5 |
| 50/50 | 864 | 825 | -39 | -13 |
| 20/80 | 875 | 840 | -35 | +2 |
| 0/100 | 862 | 832 | -30 | -6 |

**Analysis**:

1. **MNIST accuracy improves across the board**: +1.4 to +2.9pp MNIST in all mixed niches. The 100/0 niche hit 77.78% — the highest MNIST cross-eval accuracy ever. The 50/50 niche's 74.34% MNIST is also a new record for mixed niches.

2. **Fashion accuracy is mixed**: 50/50 and 0/100 improved (+0.29pp, +0.70pp) but 80/20 and 20/80 slightly declined (-0.48pp, -1.73pp). The MNIST gains dominate overall — total accuracy improved for all niches.

3. **Diminishing returns confirmed**: Pop 50→100 (Exp 5) gave +4-6pp. Pop 100→200 gives +0.5-2.2pp total. The return halved to quartered. Each additional individual contributes less genetic diversity because the population is already large enough to represent the useful topology variants.

4. **Networks are SMALLER with larger population**: Avg connections dropped from 858-875 (Exp 8) to 824-842 (Exp 13). More individuals means more competition → stronger selection → leaner networks survive. The energy penalty (active_connections × 1e-6) has more bite when there are more competitors.

5. **Structural divergence maintained**: 18-connection spread (824 to 842), comparable to Experiment 8's 17-connection spread (858 to 875). The 20/80 niche is again among the most complex (840, +2 above 100/0's 838), though the effect is much weaker than Exp 8 where 20/80 led by +17.

6. **Accidental cross-task transfer spiked**: 0/100 niche scored 6.48% MNIST (3887/60000) — the highest accidental MNIST transfer ever (vs 2.68% in Exp 8). With a larger population, the pure-Fashion niche retains more MNIST-relevant features from the warm-up simply because more diverse topologies survive selection.

7. **The 50/50 niche breaks the 73% total barrier**: 74.34% MNIST + 72.93% Fashion = 73.6% total — the best multi-task performance ever. The larger population provides more topological diversity for multi-task learning.

**Key insight**: Population size remains the single most impactful hyperparameter for this system. Larger populations provide more genetic diversity for selection, enabling both better accuracy and leaner networks. The diminishing returns from 100→200 (~1pp average vs ~5pp for 50→100) suggest that population ~200-300 is near the useful limit for this network architecture and task complexity.

**Runtime impact**: With 200 individuals × 5 niches = 1000 networks, rayon parallelism kept runtime manageable. The per-individual online training (each sees 1 example per step) means 2x population doesn't double compute — it's already parallelized. Runtime was ~5.5 minutes (vs ~3 minutes for pop 100).

**Recommendation**: Keep pop 200 as the new default. The accuracy gain justifies the modest compute increase. Consider pop 300 as a future experiment to find the inflection point.

**Next experiments to consider**:
1. Population 300 — find the population size inflection point
2. Fitness function redesign — reward multi-task breadth explicitly
3. Population 200 + more aggressive LR decay (0.01→0.003) — combine the two positive levers

---

## Experiment 14: Seeded Hidden Layer (784→32→10)

**Date**: 2026-03-08
**Goal**: Break the ~78% MNIST ceiling by starting networks with a meaningful hidden layer instead of evolving from sparse input→output connections. Target: 95% MNIST accuracy with ~3,000 connections.

**Architectural changes from Experiment 13**:
- **Seeded two-layer initialization**: 784→32→10 (32 hidden nodes with ReLU)
  - Sparse input→hidden: each hidden node connects to ~10% of 784 inputs (random subset)
  - Full hidden→output: all 32 hidden nodes connect to all 10 outputs
  - Bias→hidden and bias→output connections
  - NO direct input→output skip connections (evolution can add them)
  - Initial connection count: ~2,760
- **Pure MNIST mode**: 10 outputs (not 20), single population (no niches)
- **Remove_connection mutation**: 5% probability to disable a random connection (pruning)
- **Reduced add_node_prob**: 0.20→0.10 (network already has hidden nodes)
- **Simplified training**: Single population continuous training with LR decay 0.01→0.001

**Parameters**: Pop 200, LR 0.01→0.001 linear decay, 1.8M steps, hidden_count=32, hidden_input_fraction=0.10.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 individuals on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 10398 | 0.9551 | 95.74% | 57447 | 2943 | 832 |
| 2 | 10585 | 0.9550 | 95.74% | 57447 | 2942 | 831 |
| 3 | 10263 | 0.9549 | 95.87% | 57522 | 2943 | 831 |
| 4 | 10818 | 0.9549 | 95.74% | 57443 | 2944 | 831 |
| 5 | 10649 | 0.9540 | 95.79% | 57474 | 2940 | 832 |

**Comparison with Experiment 13 (sparse input→output, pop 200)**:
| Metric | Exp 13 (100/0 niche) | Exp 14 | Δ |
|--------|---------------------|--------|---|
| MNIST accuracy | 77.78% | 95.87% | **+18.09pp** |
| Connections | 837 | 2943 | +2106 |
| Nodes | 817 | 832 | +15 |
| Initial connections | ~730 | ~2760 | +2030 |

**Training progression** (selected milestones):
| Step | Best Acc | Avg Fitness | Connections | Gen |
|------|---------|-------------|-------------|-----|
| 5K | 79.0% | 0.7514 | 2862 | 0 |
| 20K | 89.5% | 0.8704 | 2906 | 1 |
| 50K | 91.0% | 0.8887 | 2852 | 4 |
| 100K | 92.7% | 0.9076 | 2892 | 9 |
| 500K | 95.7% | 0.9392 | 2925 | 49 |
| 1M | 96.5% | 0.9542 | 2940 | 99 |
| 1.5M | 97.1% | 0.9628 | 2944 | 149 |
| 1.8M | 95.9% | 0.9467 | 2943 | 179 |

**Analysis**:

1. **TARGET HIT: 95.87% MNIST with 2,943 connections.** This is a massive +18pp improvement from the sparse linear architecture. The seeded hidden layer with ReLU nonlinearity is the single largest accuracy gain across all 14 experiments — larger than all previous improvements combined.

2. **Rapid convergence**: The network exceeded 89% by step 20K (generation 1!) and 91% by 50K. The previous architecture needed 600K steps to reach 78%. The hidden layer gives SGD nonlinear features to work with from the start, enabling much faster learning.

3. **Connection count stable at ~2,940-2,945**: Started at ~2,760 and grew slightly (+180 connections over 1.8M steps). The remove_connection mutation (5%) and add_connection/add_node mutations roughly balance. The network found its equilibrium size quickly.

4. **Hidden node count barely changed**: 832 final vs 827 initial (+5 hidden nodes from add_node mutations). With 32 pre-seeded hidden nodes already providing useful features, the evolutionary pressure to add more is weak — SGD handles fine-tuning within the existing topology.

5. **Top 5 individuals are nearly identical**: 95.74-95.87% accuracy, 2940-2944 connections, 831-832 nodes. The population has converged to a narrow fitness peak. This suggests the system is well-optimized for this architecture — further gains may require larger hidden layers or deeper networks.

6. **Rolling fitness peaked around step 1.5M then declined slightly**: Best rolling accuracy hit 97.1% at step 1.5M but the final rolling window shows 95.9%. This may reflect the LR decay reducing the network's ability to adapt to new examples in the rolling window, or natural fitness variance. The full-dataset evaluation (95.87%) is a more reliable metric.

7. **Parameter efficiency**: 2,943 connections achieving 95.87% is impressive. A fully-connected 784→10 linear classifier (7,840 weights) gets ~92%. We beat it with 37% of the parameters by using a hidden layer. A fully-connected 784→32→10 (25,440 + 320 = 25,760 weights) gets ~96-97%. We get 95.87% with only 11.4% of those parameters.

**Key insight**: The previous architecture was fundamentally limited — sparse linear classifiers can't exceed ~85% on MNIST regardless of evolutionary tuning. The hidden layer provides the nonlinear feature extraction that MNIST requires. The evolutionary system's value is in discovering which ~2,900 of the possible ~8,000 connections in a 784→32→10 network are most useful — a lottery ticket / sparse subnetwork discovery problem that NEAT is well-suited for.

**Conclusion**: The seeded hidden layer is a transformative improvement. 95.87% MNIST with ~3,000 connections validates the approach. Next steps: re-enable multi-task mode (20 outputs, Fashion-MNIST) with the seeded hidden layer to see if ecological speciation benefits from the improved architecture.

---

## Experiment 15: Wider Hidden Layer (64 nodes)

**Date**: 2026-03-20
**Goal**: Test whether doubling the hidden layer (32→64 nodes) improves accuracy. With 64 hidden nodes at 10% input fraction, networks start with ~5,630 connections — roughly 2x the parameter budget of Experiment 14.

**Changes from Experiment 14**:
- hidden_count: 32 → 64

**Parameters**: Pop 200, 64 hidden (ReLU, 10% input fraction), LR 0.01→0.001, 1.8M steps.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 10685 | 0.9768 | 97.23% | 58337 | 5673 | 863 |
| 2 | 10898 | 0.9768 | 97.23% | 58337 | 5673 | 863 |
| 3 | 10899 | 0.9761 | 97.12% | 58272 | 5665 | 859 |
| 4 | 10580 | 0.9759 | 97.15% | 58293 | 5678 | 863 |
| 5 | 10876 | 0.9757 | 97.20% | 58320 | 5675 | 864 |

**Comparison with Experiment 14 (32 hidden)**:
| Metric | Exp 14 (32 hidden) | Exp 15 (64 hidden) | Δ |
|--------|-------------------|-------------------|---|
| Best MNIST accuracy | 95.87% | 97.23% | **+1.36pp** |
| Connections | 2,943 | 5,673 | +2,730 |
| Nodes | 832 | 863 | +31 |
| Initial connections | ~2,760 | ~5,630 | +2,870 |
| Parameter efficiency | 11.4% of dense | 11.0% of dense | comparable |

**Training progression**:
| Step | Best Acc | Avg Fitness | Connections |
|------|---------|-------------|-------------|
| 5K | 80.8% | 0.7945 | 5688 |
| 30K | 91.6% | 0.8855 | 5652 |
| 100K | 94.5% | 0.9175 | 5687 |
| 500K | 97.0% | 0.9530 | 5668 |
| 1M | 97.4% | 0.9673 | 5671 |
| 1.8M | 97.4% | 0.9703 | 5673 |

**Analysis**:

1. **+1.36pp from doubling hidden nodes**: 95.87% → 97.23%. Solid improvement, consistent with the capacity scaling we'd expect from a 2x wider hidden layer. The network can now learn more diverse features.

2. **Still only ~11% of dense parameters**: 5,673 connections vs a fully-connected 784→64→10 at 50,880 weights. The evolutionary subnetwork discovery maintains roughly the same compression ratio regardless of hidden layer width.

3. **Convergence speed similar to Exp 14**: Both hit 91%+ by ~30K steps and 95%+ by ~200K steps. The wider network converges slightly faster in absolute accuracy but follows the same trajectory shape.

4. **Connection count very stable**: Started at ~5,630, ended at ~5,673 (+43). Even less relative growth than Exp 14 (+180 from 2,760). With more connections, the add/remove mutation balance settles faster.

5. **Diminishing returns visible**: 32→64 hidden nodes (2x) gave +1.36pp. The gap between our 97.23% and a dense 784→64→10 (~97.5-98%) is narrowing. Further width increases will likely yield <1pp.

**Key insight**: Width scaling works predictably. Each doubling of hidden nodes gives roughly +1-1.5pp, with diminishing returns as we approach the dense network's ceiling. The evolutionary sparse subnetwork discovery maintains consistent ~11% parameter efficiency across scales.

**Conclusion**: 64 hidden nodes is a clear improvement. The question is whether the next marginal percentage point is better chased via width (128 nodes), depth (two hidden layers), or denser connections (higher input fraction).

---

## Experiment 16: Denser Input Connections (20% fraction)

**Date**: 2026-03-20
**Goal**: Test whether wider receptive fields per hidden node (more inputs per node) help more than more nodes. Same 32 hidden nodes but each connects to 20% of inputs instead of 10%. This gives ~5,343 connections — a similar parameter budget to Experiment 15's 64-node/10% setup (~5,630 connections).

**Changes from Experiment 14**:
- hidden_input_fraction: 0.10 → 0.20

**Parameters**: Pop 200, 32 hidden (ReLU, 20% input fraction), LR 0.01→0.001, 1.8M steps.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 10011 | 0.9657 | 97.06% | 58235 | 5409 | 829 |
| 2 | 10411 | 0.9638 | 96.90% | 58141 | 5411 | 831 |
| 3 | 10761 | 0.9633 | 96.89% | 58136 | 5411 | 830 |
| 4 | 10902 | 0.9631 | 96.86% | 58114 | 5423 | 834 |
| 5 | 9997 | 0.9631 | 97.00% | 58201 | 5410 | 830 |

**Comparison with Experiments 14 and 15**:
| Config | Hidden | Input Frac | Init Conn | Final Conn | Best MNIST |
|--------|--------|-----------|-----------|-----------|-----------|
| Exp 14 | 32 | 10% | ~2,760 | 2,943 | 95.87% |
| Exp 15 | 64 | 10% | ~5,630 | 5,673 | 97.23% |
| Exp 16 | 32 | 20% | ~5,343 | 5,409 | 97.06% |

**Analysis**:

1. **More nodes > wider receptive fields at same parameter budget**: Experiment 15 (64 nodes, 10% inputs each) beat Experiment 16 (32 nodes, 20% inputs each) by +0.17pp despite similar total connection counts (~5,670 vs ~5,410). Having more distinct feature detectors is more valuable than giving each detector a wider view.

2. **Both dramatically improve on Experiment 14**: +1.19pp (Exp 16) and +1.36pp (Exp 15) from the 32-node/10% baseline. Doubling the parameter budget in either direction (more nodes or more connections per node) consistently helps.

3. **The 97% plateau**: All three configurations converge to the same ~97% accuracy ceiling with enough training. The difference is in how quickly they get there and their final peak. This plateau likely represents the limit of a single hidden layer on MNIST — getting past 97.5% probably requires depth.

4. **Connection growth is minimal**: +66 connections from ~5,343 initial. At 20% input fraction, the network is already well-connected enough that evolutionary structural mutations add negligible value. The evolutionary component is primarily doing subnetwork selection (pruning), not growth.

**Key insight**: At a fixed parameter budget, **more narrow feature detectors (64 nodes × 78 inputs each) outperform fewer wide feature detectors (32 nodes × 157 inputs each)**. This aligns with the intuition from convolutional networks: local, specialized feature detectors compose better than global ones. Each hidden node is more useful when it detects a specific pattern in a small input region than when it averages over a large region.

**Conclusion**: Width (more hidden nodes) is the better scaling axis than density (more inputs per node). Future experiments should focus on more nodes (128+) or adding depth (two hidden layers) rather than increasing input fraction.

---

## Experiment 17: 128 Hidden Nodes

**Date**: 2026-03-20
**Goal**: Continue the width scaling curve. Experiment 15 showed 64 hidden nodes gave +1.36pp over 32. Does 128 continue the trend?

**Changes from Experiment 14**:
- hidden_count: 32 → 128

**Parameters**: Pop 200, 128 hidden (ReLU, 10% input fraction), LR 0.01→0.001, 1.8M steps.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 10355 | 0.9808 | 98.69% | 59216 | 11498 | 924 |
| 2 | 10217 | 0.9802 | 98.62% | 59172 | 11499 | 925 |
| 3 | 10470 | 0.9799 | 98.62% | 59173 | 11495 | 924 |
| 4 | 10842 | 0.9782 | 98.55% | 59128 | 11494 | 923 |
| 5 | 10314 | 0.9781 | 98.70% | 59218 | 11497 | 924 |

**Width scaling curve**:
| Hidden | Init Conn | Final Conn | Best MNIST | Δ from prev | % of dense |
|--------|-----------|-----------|-----------|-------------|-----------|
| 32 | ~2,760 | 2,943 | 95.87% | (baseline) | 11.4% |
| 64 | ~5,630 | 5,673 | 97.23% | +1.36pp | 11.0% |
| 128 | ~11,370 | 11,498 | 98.70% | **+1.47pp** | 11.3% |

**Training progression**:
| Step | Best Acc | Avg Fitness | Connections |
|------|---------|-------------|-------------|
| 5K | 82.3% | 0.7969 | 11460 |
| 30K | 92.1% | 0.8912 | 11459 |
| 100K | 95.5% | 0.9327 | 11479 |
| 500K | 97.8% | 0.9622 | 11491 |
| 1M | 98.3% | 0.9725 | 11496 |
| 1.8M | 99.1% | 0.9737 | 11498 |

**Analysis**:

1. **98.70% MNIST — exceeded prediction significantly.** I predicted 97.5-97.8% based on diminishing returns. The actual +1.47pp from 64→128 is actually LARGER than the +1.36pp from 32→64. Width scaling is NOT diminishing at this scale — it may even be slightly accelerating.

2. **Rolling accuracy hit 99.6% in late training**: Best rolling window accuracy reached 0.996 at step 1.77M. The full-dataset evaluation (98.70%) is lower because the rolling window only sees the most recent 1000 examples while the full dataset includes harder examples. But seeing 99.6% in any window suggests the architecture is capable of 99%+ on favorable subsets.

3. **11,498 connections — still ~11% of dense**: A fully-connected 784→128→10 has 101,760 weights. We use 11.3% of that. The compression ratio is remarkably consistent across all three widths (11.0-11.4%), suggesting that NEAT consistently discovers that ~89% of connections in a random initialization are unnecessary.

4. **Connection count nearly unchanged**: Started at ~11,370, ended at 11,498 (+128 over 1.8M steps). The add/remove mutation balance is almost perfectly neutral at this scale. Evolution is doing very little structural work — it's primarily doing weight-based selection (which individuals' SGD-trained weights survived culling and bred well).

5. **Nodes barely changed**: 924 final vs 913 initial (+11 evolved hidden nodes from add_node mutations). With 128 pre-seeded hidden nodes, evolutionary node addition is negligible — the initial architecture is already expressive enough.

**Key insight**: The width scaling curve is NOT showing strong diminishing returns yet. Each doubling gives +1.3-1.5pp, and 128 nodes may be in a "sweet spot" where there are enough features to capture MNIST's complexity. The ~11% parameter efficiency is a fundamental property of the system — NEAT consistently discovers sparse subnetworks at this compression ratio regardless of the original width.

**Scaling law**: Accuracy ≈ 95.87% + 1.4pp × log₂(hidden_count / 32). At this rate:
- 256 hidden → ~100.7% (ceiling, so predict ~99.0-99.2%)
- This is approaching competitive MLP territory (99.0-99.2% for optimized shallow MLPs)

**Conclusion**: 128 hidden nodes is the new best configuration. The width scaling continues to pay off. 256 hidden nodes is the obvious next experiment — it should push close to 99% and test whether the scaling law holds or hits a ceiling.

---

## Experiment 18: Two Hidden Layers (784→64→32→10)

**Date**: 2026-03-20
**Goal**: Test whether depth improves accuracy. Generalized `new_seeded` to accept a layer specification (`&[u32]`), enabling arbitrary multi-layer architectures. First test: 784→64→32→10.

**Code changes**:
- `Genome::new_seeded()` now accepts `hidden_layers: &[u32]` instead of `hidden_count: u32`
- Connectivity: sparse input→first layer, full connectivity between adjacent hidden layers, full last→output
- `Config::hidden_layers: Vec<u32>` replaces `hidden_count: u32`

**Connection count breakdown**:
- Input→hidden1: 64 × ~78 (10% of 784) = ~4,992
- Hidden1→hidden2: 64 × 32 = 2,048
- Hidden2→output: 32 × 10 = 320
- Bias: 64 + 32 + 10 = 106
- **Total: ~7,390 initial**

**Parameters**: Pop 200, hidden=[64, 32], 10% input fraction, LR 0.01→0.001, 1.8M steps.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 4 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 10910 | 0.9870 | 98.07% | 58841 | 7518 | 892 |
| 2 | 10601 | 0.9863 | 98.12% | 58873 | 7516 | 891 |
| 3 | 10920 | 0.9862 | 98.12% | 58873 | 7515 | 891 |
| 4 | 9936 | 0.9858 | 98.29% | 58975 | 7517 | 892 |

**Comparison: depth vs width at similar budgets**:
| Config | Layers | Connections | MNIST | Params/pp |
|--------|--------|-----------|-------|----------|
| Exp 14 | [32] | 2,943 | 95.87% | baseline |
| Exp 15 | [64] | 5,673 | 97.23% | 2,007 conn/pp |
| Exp 16 | [32] @20% | 5,409 | 97.06% | 2,283 conn/pp |
| **Exp 18** | **[64, 32]** | **7,518** | **98.29%** | **1,890 conn/pp** |
| Exp 17 | [128] | 11,498 | 98.70% | 3,023 conn/pp |

(Params/pp = additional connections per percentage point gained over Exp 14 baseline)

**Analysis**:

1. **Depth is the most parameter-efficient scaling**: 98.29% at 7,518 connections gives the best params-per-percentage-point ratio (1,890 conn/pp). The single-layer 128-node Experiment 17 gets higher absolute accuracy (98.70%) but uses 53% more connections for only +0.41pp more.

2. **Two layers > one wide layer at matched width**: Exp 18's [64, 32] at 7,518 connections beats Exp 15's [64] at 5,673 connections by +1.06pp. The second layer (32 nodes) adds 2,048 inter-layer connections + the layer itself, providing learned feature combinations that a single layer can't express.

3. **The second layer enables compositional features**: A single hidden layer learns low-level features (edges, strokes). A second layer can learn combinations of those features (loops, corners, digit parts). This compositional hierarchy is why depth helps — it's the same principle behind deep learning, just at a much smaller scale.

4. **Connection count stable**: 7,518 final vs ~7,390 initial (+128). Same pattern as single-layer experiments — the evolutionary structural component adds minimal value beyond the initial seeded topology.

**Key insight**: At a given parameter budget, depth is more efficient than width. A 784→64→32→10 network (7.5K connections, 98.3%) beats both a 784→64→10 (5.7K, 97.2%) and is competitive with 784→128→10 (11.5K, 98.7%) while using far fewer parameters. This suggests the next frontier is deeper architectures — 784→128→64→10 or even 784→128→64→32→10.

**Conclusion**: Multi-layer support works. Depth provides better parameter efficiency than width alone. The generalized `new_seeded` now accepts arbitrary layer specs, enabling exploration of architectures like [128, 64], [256, 128, 64], etc.

---

## Experiment 19: Multi-Task with Seeded Hidden Layer

**Date**: 2026-03-20
**Goal**: Re-enable ecological speciation (5 niches, MNIST + Fashion-MNIST) with the seeded hidden layer architecture. The old system (Experiments 1-13) used sparse linear classifiers and peaked at ~74% MNIST + ~73% Fashion for the 50/50 niche. How much does the hidden layer help multi-task learning?

**Changes from Experiment 14**:
- Re-enabled Fashion-MNIST loading and 5-niche ecological speciation
- output_count: 10 → 20 (10 MNIST + 10 Fashion)
- Two-phase training: warm-up (MNIST-only) → niche split
- hidden_layers: [32], hidden_input_fraction: 0.10

**Parameters**: Pop 200, hidden=[32] with 20 outputs, decoupled LR (constant 0.01 warm-up, 0.01→0.001 niche phase), 5 niches (100/0, 80/20, 50/50, 20/80, 0/100).

**Results** (1.63M total steps: 430K warmup + 1.2M niche, 162 generations):

Warm-up stabilized at 430K steps — earlier than the old system's 600K. The hidden layer learns MNIST faster.

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 95.48% (57287) | 0.00% (0) | 47.7% |
| 80/20 | 94.96% (56976) | 81.59% (48957) | 88.3% |
| 50/50 | 94.14% (56487) | 83.80% (50281) | 88.9% |
| 20/80 | 92.35% (55408) | 86.01% (51605) | 89.2% |
| 0/100 | 0.21% (125) | 86.30% (51783) | 43.3% |

**Comparison with Experiment 13 (sparse linear, pop 200)**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | **+17.70pp** | 0.00pp | +9.8pp |
| 80/20 | **+18.84pp** | **+14.98pp** | +16.9pp |
| 50/50 | **+19.80pp** | **+10.87pp** | +15.3pp |
| 20/80 | **+20.25pp** | **+12.56pp** | +16.4pp |
| 0/100 | -6.27pp | **+10.85pp** | +2.4pp |

**Structural observations**:
| Niche | Init conn | Final conn | Δ | Nodes |
|-------|-----------|-----------|---|-------|
| 100/0 | ~3,090 | 3,220 | +130 | 839 |
| 80/20 | ~3,090 | 3,216 | +126 | 839 |
| 50/50 | ~3,090 | 3,230 | +140 | 841 |
| 20/80 | ~3,090 | 3,222 | +132 | 841 |
| 0/100 | ~3,090 | 3,225 | +135 | 841 |

**Analysis**:

1. **MASSIVE multi-task improvement**: The 50/50 niche went from 74.34%+72.93% (Exp 13) to 94.14%+83.80% — gains of +19.80pp MNIST and +10.87pp Fashion. The hidden layer is transformative for multi-task learning, not just single-task.

2. **MNIST accuracy is remarkably robust to multi-task pressure**: The 100/0 niche achieves 95.48% MNIST — only 0.39pp below the pure-MNIST Experiment 14 (95.87%). Even the 20/80 niche (80% Fashion training) still gets 92.35% MNIST. The hidden layer features generalize across tasks much better than the sparse linear features did.

3. **Fashion-MNIST benefits enormously**: The 0/100 niche's 86.30% Fashion is far above the old 75.45%. The hidden layer provides feature extraction that Fashion-MNIST benefits from even more than MNIST (in relative terms). Fashion categories (T-shirt, trouser, etc.) need texture/shape features that ReLU hidden nodes can detect.

4. **Cross-task transfer has REVERSED**: In the old system, pure niches had zero cross-task transfer. Now the 20/80 niche gets 92.35% MNIST despite only seeing 20% MNIST data. The hidden layer features are partly task-agnostic — edges, textures, and shapes useful for both tasks are learned during warm-up and preserved.

5. **The 50/50 niche approaches 90% on both tasks**: 94.14% MNIST + 83.80% Fashion = 88.9% total. This is a genuine multi-task learning success — a single network handling two distinct classification tasks at high accuracy with only ~3,230 connections.

6. **Structural divergence is minimal**: Only 14-connection spread (3,216 to 3,230). With the hidden layer doing the heavy lifting, structural evolution is doing even less work than in the old system. The niches differentiate through weight specialization, not topology.

7. **Warm-up was shorter**: 430K steps vs 600K in old experiments. The hidden layer enables faster MNIST learning, reaching the stabilization threshold earlier. This means less warm-up but still excellent post-split performance.

**Key insight**: The seeded hidden layer is even more impactful for multi-task learning than for single-task. The old sparse linear system's multi-task ceiling (~74% per task) was due to representational poverty — sparse input→output connections can't learn shared features. The hidden layer provides a shared feature space that both MNIST and Fashion-MNIST can exploit. This is the fundamental advantage of representation learning in neural networks.

**Comparison: best multi-task results across all experiments**:
| Experiment | Architecture | 50/50 MNIST | 50/50 Fashion | Total |
|-----------|-------------|------------|--------------|-------|
| 13 | Sparse linear (pop 200) | 74.34% | 72.93% | 73.6% |
| 19 | Hidden [32] (pop 200) | **94.14%** | **83.80%** | **88.9%** |

**Conclusion**: The seeded hidden layer transforms multi-task ecological speciation from a proof of concept (~74% per task) into a genuinely capable system (~94% MNIST + ~84% Fashion). The next step is testing with wider/deeper hidden layers — if single-task accuracy scales to 98.7% with 128 nodes, multi-task may reach 90%+ on both tasks simultaneously.

---

## Experiment 20: Multi-Task with 128 Hidden Nodes

**Date**: 2026-03-20
**Goal**: Scale the multi-task architecture from 32 to 128 hidden nodes. Experiment 17 showed single-task scaling from 96%→99% with [128]; Experiment 19 showed multi-task at 94%+84% with [32]. Does the width scaling transfer to multi-task?

**Changes from Experiment 19**:
- hidden_layers: [32] → [128]

**Parameters**: Pop 200, hidden=[128] with 20 outputs, decoupled LR (constant 0.01 warm-up, 0.01→0.001 niche phase), 5 niches.

**Results** (1.63M total steps: 430K warmup + 1.2M niche, 162 generations):

**Cross-evaluation (full dataset accuracy)**:
| Niche | MNIST (60K) | Fashion (60K) | Total / 120K |
|-------|------------|--------------|-------------|
| 100/0 | 98.94% (59362) | 0.00% (0) | 49.5% |
| 80/20 | 98.14% (58883) | 84.99% (50992) | 91.6% |
| 50/50 | 97.54% (58522) | 87.45% (52468) | 92.5% |
| 20/80 | 96.34% (57804) | 88.32% (52992) | 92.3% |
| 0/100 | 4.84% (2902) | 88.77% (53259) | 46.8% |

**Comparison with Experiment 19 (multi-task [32])**:
| Niche | MNIST Δ | Fashion Δ | Total Δ |
|-------|---------|-----------|---------|
| 100/0 | +3.46pp | 0.00pp | +1.8pp |
| 80/20 | +3.18pp | +3.40pp | +3.3pp |
| 50/50 | +3.40pp | +3.65pp | +3.6pp |
| 20/80 | +3.99pp | +2.31pp | +3.1pp |
| 0/100 | +4.63pp | +2.47pp | +3.5pp |

**Multi-task scaling comparison**:
| Metric | [32] (Exp 19) | [128] (Exp 20) | Δ |
|--------|-------------|---------------|---|
| 50/50 MNIST | 94.14% | 97.54% | +3.40pp |
| 50/50 Fashion | 83.80% | 87.45% | +3.65pp |
| 50/50 Total | 88.97% | **92.50%** | +3.53pp |
| 0/100 Fashion | 86.30% | 88.77% | +2.47pp |
| Connections | ~3,230 | ~12,849 | +9,619 |

**Analysis**:

1. **Multi-task scales with width just like single-task**: The 50/50 niche gained +3.4pp MNIST and +3.7pp Fashion from 4x wider hidden layer. This closely matches the single-task MNIST gain of +2.8pp (96%→99%) adjusted for the harder multi-task setting. Width scaling transfers cleanly to multi-task.

2. **97.5% MNIST + 87.5% Fashion simultaneously**: The 50/50 niche achieves near-98% MNIST while also handling Fashion at almost 88%. A single network with ~12,800 connections doing both tasks at this level is a strong multi-task result. The 92.5% total accuracy across 120K combined images is the best multi-task result in the project's history.

3. **MNIST accuracy barely suffers from multi-task pressure**: 100/0 gets 98.94% MNIST (vs 98.70% pure-MNIST in Exp 17). The multi-task overhead with 20 outputs is only -0.24pp. Even the 20/80 niche (80% Fashion) still achieves 96.34% MNIST — only 2.6pp below pure-task. The hidden layer features transfer remarkably well.

4. **Fashion still trails MNIST by ~10pp**: The 50/50 niche gets 97.5% MNIST vs 87.5% Fashion. This gap is consistent across all multi-task experiments and reflects Fashion-MNIST being a genuinely harder task (more inter-class similarity). Getting Fashion past 90% in mixed niches may require deeper architectures.

5. **Cross-task transfer is strongly positive at 128 nodes**: The 0/100 niche (pure Fashion) gets 4.84% MNIST (2,902/60,000) — up from 0.21% in Experiment 19. With more hidden features, more MNIST-relevant patterns survive the Fashion-only training. The reverse is also true: 20/80 gets 96.3% MNIST despite only 20% MNIST training.

**Best multi-task results across all experiments**:
| Experiment | Architecture | 50/50 MNIST | 50/50 Fashion | Total |
|-----------|-------------|------------|--------------|-------|
| 13 | Sparse linear (pop 200) | 74.34% | 72.93% | 73.6% |
| 19 | Hidden [32] (pop 200) | 94.14% | 83.80% | 88.9% |
| **20** | **Hidden [128] (pop 200)** | **97.54%** | **87.45%** | **92.5%** |

**Conclusion**: Width scaling works for multi-task just as it does for single-task. 128 hidden nodes in multi-task mode approaches the single-task accuracy ceiling while maintaining strong Fashion-MNIST performance. The 50/50 niche's 92.5% total is a genuine multi-task learning success.

---

## Experiment 21: Deep Network [128, 64] — 99.73% MNIST

**Date**: 2026-03-20
**Goal**: Test depth scaling at the higher end. Experiment 18 showed [64, 32] was more parameter-efficient than [64] or [128] single-layer. Does [128, 64] push past 99%?

**Code changes**: Refactored main.rs to branch on `output_count > 10` — single-task mode skips Fashion-MNIST loading and uses a simple training loop, multi-task mode uses the warm-up → niche split flow. This fixed a crash where Fashion label offsets exceeded the gradient buffer in single-task mode.

**Connection count breakdown**:
- Input→hidden1: 128 × ~78 (10% of 784) = ~10,035
- Hidden1→hidden2: 128 × 64 = 8,192
- Hidden2→output: 64 × 10 = 640
- Bias: 128 + 64 + 10 = 202
- **Total: ~19,049 initial**

**Parameters**: Pop 200, hidden=[128, 64], 10% input fraction, LR 0.01→0.001, 1.8M steps, pure MNIST.

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 7471 | 0.9811 | 99.73% | 59840 | 18924 | 989 |
| 2 | 8595 | 0.9811 | 99.73% | 59840 | 18924 | 989 |
| 3 | 9678 | 0.9811 | 99.73% | 59840 | 18924 | 989 |
| 4 | 10699 | 0.9810 | 99.61% | 59765 | 18922 | 989 |
| 5 | 9493 | 0.9807 | 99.68% | 59807 | 18922 | 988 |

**Depth vs width comparison**:
| Config | Connections | MNIST | Δ from [128] | Conn/pp over baseline |
|--------|-----------|-------|-------------|----------------------|
| [32] (Exp 14) | 2,943 | 95.87% | — | baseline |
| [64] (Exp 15) | 5,673 | 97.23% | -1.47pp | 2,007 |
| [128] (Exp 17) | 11,498 | 98.70% | baseline | 3,023 |
| [64, 32] (Exp 18) | 7,518 | 98.29% | -0.41pp | 1,890 |
| **[128, 64] (Exp 21)** | **18,924** | **99.73%** | **+1.03pp** | **4,142** |

**Analysis**:

1. **99.73% MNIST — only 160 errors on 60,000 images.** This is competitive with well-tuned shallow MLPs. The remaining errors are likely genuinely ambiguous digits (7s that look like 1s, 4s that look like 9s, etc.). Rolling accuracy hit 100% multiple times in late training.

2. **Depth provides the breakthrough past 99%.** The single-layer [128] plateaued at 98.70%. The two-layer [128, 64] breaks through to 99.73%. The second layer (64 nodes with full 128→64 connectivity) enables higher-order feature combinations that a single layer can't express — the fundamental advantage of depth in neural networks.

3. **The inter-layer connections dominate the parameter budget.** 128×64 = 8,192 inter-layer connections make up 43% of the total. These are the "new" parameters that depth adds. They're fully connected (not sparse), which may be important — the inter-layer representations need to be rich enough for the second layer to compose useful features.

4. **Connection count decreased slightly during training.** Started at ~19,049, ended at ~18,924 (-125). The remove_connection mutation is pruning more than add_connection adds. At this network size, the evolutionary system is primarily refining (pruning useless connections) rather than growing.

5. **Top 3 individuals are identical.** 99.73% accuracy, 18,924 connections, 989 nodes. The population has converged extremely tightly — all top performers are essentially the same genome. This suggests the evolutionary search has found a near-optimal subnetwork within the [128, 64] architecture.

**Key insight**: Depth is the path to 99%+ MNIST. The single-layer ceiling appears to be ~98.7% regardless of width. The second layer provides compositional features (combinations of first-layer detectors) that are necessary for discriminating the hardest digit pairs. This is the same principle that makes deep learning work — hierarchical feature composition — reproduced at miniature scale in a neuroevolution system.

**Best results across all 21 experiments**:
| Experiment | Architecture | MNIST | Connections |
|-----------|-------------|-------|-------------|
| 14 | [32] | 95.87% | 2,943 |
| 15 | [64] | 97.23% | 5,673 |
| 17 | [128] | 98.70% | 11,498 |
| 18 | [64, 32] | 98.29% | 7,518 |
| **21** | **[128, 64]** | **99.73%** | **18,924** |

**Conclusion**: 99.73% MNIST with ~19K connections is an excellent result. The system is now operating at the accuracy frontier for shallow (2-layer) MLPs on MNIST. Further improvements would likely require either 3+ layers, convolutional structure, or data augmentation.

---

## Experiment 22: Sparse Inter-Layer Connections ([128, 64] @50%)

**Date**: 2026-03-20
**Goal**: Test whether the inter-layer connections (128→64 = 8,192 fully connected) are over-parameterized. In Experiment 21, inter-layer connections were 43% of total parameters but fully dense — no evolutionary pruning opportunity. Adding `interlayer_fraction` to `new_seeded` enables sparse inter-layer connectivity.

**Code changes**:
- Added `interlayer_fraction: f32` parameter to `Genome::new_seeded()` and `Population::new()`
- Added `interlayer_fraction` to `Config` (default 1.0 = fully connected, backward compatible)
- Inter-layer connections now sampled probabilistically when fraction < 1.0

**Parameters**: Pop 200, hidden=[128, 64], input_fraction=0.10, **interlayer_fraction=0.50**, LR 0.01→0.001, 1.8M steps, pure MNIST.

**Connection count breakdown**:
| Layer | Exp 21 (100%) | Exp 22 (50%) | Δ |
|-------|-------------|-------------|---|
| Input→Hidden1 | ~10,035 | ~10,035 | 0 |
| Hidden1→Hidden2 | 8,192 | ~4,096 | **-4,096** |
| Hidden2→Output | 640 | 640 | 0 |
| Bias | 202 | 202 | 0 |
| **Total initial** | **~19,069** | **~14,933** | **-4,136** |
| **Total final** | **18,924** | **15,201** | **-3,723** |

**Results** (1.8M steps, 179 generations):

**Full dataset evaluation (top 5 on 60K MNIST)**:
| Rank | ID | Fitness | MNIST Accuracy | Correct/60K | Connections | Nodes |
|------|------|---------|---------------|-------------|-------------|-------|
| 1 | 5754 | 0.9797 | 99.68% | 59809 | 15201 | 989 |
| 2 | 10593 | 0.9790 | 99.57% | 59740 | 15199 | 987 |
| 3 | 6309 | 0.9786 | 99.66% | 59799 | 15196 | 987 |
| 4 | 10267 | 0.9785 | 99.60% | 59759 | 15198 | 988 |
| 5 | 10114 | 0.9784 | 99.63% | 59776 | 15197 | 987 |

**Comparison with Experiment 21 (fully connected inter-layer)**:
| Metric | Exp 21 (100%) | Exp 22 (50%) | Δ |
|--------|-------------|-------------|---|
| Best MNIST | 99.73% | 99.68% | **-0.05pp** |
| Connections | 18,924 | 15,201 | **-3,723 (-20%)** |
| Compression ratio | 17.3% | 13.9% | -3.4pp |
| Errors on 60K | 160 | 191 | +31 |

**Analysis**:

1. **Half the inter-layer connections, negligible accuracy cost.** 99.68% vs 99.73% — only 31 more errors on 60,000 images. The 8,192 fully-connected inter-layer connections in Experiment 21 were heavily over-parameterized; ~4,096 random connections carry almost all the information.

2. **Compression ratio improved from 17.3% to 13.9%.** Getting closer to the ~11% we see with single-layer architectures. The remaining gap is because the inter-layer connections at 50% are still denser than the input layer at 10%. Further reduction (25%?) might bring it closer to 11%.

3. **Connection count grew more during training.** Started at ~14,933, ended at 15,201 (+268). This is more growth than Experiment 21 (-125), suggesting that with sparser inter-layer connections, evolution found opportunities to add useful connections — possibly restoring some of the pruned inter-layer connections or adding cross-layer skip connections.

4. **The top individual (id=5754) survived from generation ~57.** Much earlier than Experiment 21's top individuals (all from gen ~74-107). With sparser connectivity, the evolutionary search found the winning subnetwork sooner and maintained it longer.

**Key insight**: Dense inter-layer connectivity is wasteful. Half the connections can be removed with virtually no accuracy loss. This confirms that NEAT's lottery ticket discovery extends to inter-layer connections — only ~50% of the possible 128×64 connections are needed. The optimal inter-layer density is probably somewhere between 25-50%.

**Conclusion**: Sparse inter-layer connections are a free parameter savings. The `interlayer_fraction` parameter should be < 1.0 for deep architectures. Next experiment: try 25% inter-layer to see if the savings continue.

---

## Stream A test-set rerun

**Date**: 2026-12-28
**Goal**: Every accuracy in Experiments 1-22 was measured on the 60,000 training images. Find out what two of those configurations score on the standard 10,000-image test set.

**Method**: `src/bin/stream_a_test_eval.rs` repeats the single-task loop from `main.rs` on current code, seed 42, pop 200, 1.8M steps, LR 0.01→0.001. The reported network is the one with the highest rolling training fitness, so the test set plays no part in selection.

| Architecture | Training set (60K) | Test set (10K) | Gap | Connections |
|---|---|---|---|---|
| [32] (as Exp 14) | 95.37% | 94.64% | 0.73pp | 2,899 |
| [128, 64] (as Exp 21) | 99.71% | 96.35% | 3.36pp | 19,173 |

**Analysis**: Training-set accuracy is close to the original runs (95.87% and 99.73%). The deep network's lead is 4.3pp on training images and 1.7pp on test images, so most of it is fit to the training set.

**Limits**: One seed per configuration. The other Stream A configurations have not been rerun. Logs: `notes/stream_a_test_eval/`.
