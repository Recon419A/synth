# The biological metaphor was predictive, not decorative

A reflection at the end of Group G's full battery.

The "neural ecosystem" framing started as expressive language — a way to talk
about niches and speciation in a system that happens to use neural networks.
By the end of the battery, the framing had earned a different status: it made
specific *experimental* predictions that the data confirmed, and the
predictions matched the metaphor's mechanism rather than its surface
imagery.

## Where the metaphor predicted the result

**G6 (hybrid adapt + speciate) — predicted to fail.** Biology says: an
anteater whose food source disappears doesn't gradually become an omnivore.
It dies or specializes harder, and a separate omnivorous lineage fills the
generalist niche if one exists. So letting the pre-trained MNIST species
"learn fruit" (the failure-buffer mix) should erode its anteater-ness without
producing a meaningfully better generalist. That's exactly what happened: G6
dropped MNIST accuracy from 91.7% (G5 v2 frozen) to 78.2% (G6 adapted), with
no compensating ensemble gain. **Specialization is precious; mixing pressures
within a lineage degrades it.**

**G7 (cross-task transfer) — predicted to be negative.** A desert-adapted
lizard transplanted to a swamp doesn't have an advantage. Its scales, water
retention, and heat tolerance are all *wrong* for the new environment.
Group B established that MNIST prefers spatial-bias patches and KMNIST
prefers distributed patches — opposite locality preferences. So the MNIST
specialist's evolved geometry should *interfere* with KMNIST learning rather
than help. The G7 result: warm-start trails fresh-init by 1-2pp throughout
100K steps. Evolution had to undo the wrong inductive bias before it could
find the right one.

**G8 (one species per novel task) — predicted to be self-regulating.** This
is allopatric speciation in textbook form. New environment, sustained
selection pressure, reproductive isolation (no migration between species in
our system), distinct specialization. The G8 result: two spawn events,
exactly one per novel-task introduction, each new species specialized in the
task that triggered its emergence. The system doesn't accumulate species
without bound — the spawn trigger fires only at regime shifts, and after a
new specialist absorbs the pressure, the trigger goes quiet.

**The parallel-evolution pattern in G5 v2.** species2 and species3 spawned
from the same parent (mnist), trained on similar failure buffers, and
converged to similar KMNIST specializations (~71-73% K each). That's the
anteater/pangolin pattern — different lineages, similar selection pressure,
convergent specialization. The mechanism is what biology says it is.

## Where the metaphor breaks down

Worth being honest about:

- **No sexual reproduction across species.** Each new species clones from a
  single parent. Real biology has reproductive isolation between species but
  lateral gene transfer is rare (bacteria) or impossible (most animals).
  Our setup is closer to clonal lineages.
- **Time scales are radically compressed.** Speciation in our system happens
  in hundreds of steps; the Pleistocene took millennia. G8's first speciation
  event fired 103 steps after KMNIST appeared.
- **Only one selection pressure.** Failure on the current task. Real
  ecosystems have predation, mate selection, climate, disease — multiple
  orthogonal pressures producing more varied speciation.
- **Small effective population sizes** (30 individuals per species). Real
  species have effective populations in millions; ours is captive-breeding
  scale.

These break the *mechanics* of biology, but not the *abstractions* that
mattered for our predictions — niche specialization under sustained
environmental pressure.

## The mechanism is small

The thing I find most interesting after running the full battery: the
working ecosystem recipe is **three rules**:

1. **Preserve specialists.** Don't let pre-trained species adapt to new
   tasks; they get worse at their original task without becoming meaningfully
   better at new ones.
2. **Suppress out-of-diet votes.** Each species only votes within the
   classes it trained on. Knowledge-aware self-abstention prevents
   overconfident wrong votes from diluting correct ones.
3. **Spawn on demand.** When the ensemble's rolling accuracy collapses for
   a sustained window, clone a parent and train it on the accumulated
   failure buffer.

All the interesting behavior — one species per novel task, parallel
evolution, the self-regulating cap on species count, the +13pp improvement
over single-niche replay — emerges from those three rules interacting with
environmental pressure. That's biology-shaped: biology isn't *complicated*,
it's *compositional*, simple rules running for a long time on lots of
substrate.

## What the metaphor suggests next

The framing is generative — it keeps proposing experiments:

- **Sexual reproduction across species.** When two species share enough
  overlap, occasionally crossover their genomes to produce a hybrid.
  Predict: hybrids beat specialists when tasks share structure (MNIST+Fashion
  mix), worse when tasks are orthogonal (MNIST+KMNIST).
- **Geographic isolation.** Run two populations in parallel without shared
  failure buffer. Predict: they evolve different solutions to the same
  problem.
- **Mass extinction.** A regime shift that wipes out all alive species
  simultaneously. Predict: the system has to spawn an entire new ecosystem
  from scratch, with a recovery curve that looks like ecological succession.
- **Resource competition.** Currently species cooperate in voting. What if
  spawning a new species costs energy taken from existing ones (e.g., reduce
  their population size)? Predict: produces a Lotka-Volterra-style population
  dynamic that bounds species count more aggressively than the current
  cooldown-based mechanism.

The metaphor isn't decorative anymore. It's a working theory.
