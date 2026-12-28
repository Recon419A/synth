//! Group G / G8: Longer multi-task sequences — does the ecosystem keep
//! speciating when a 4th task arrives after KMNIST?
//!
//! Extends G5 v2's 3-phase stream to 5 phases by introducing EMNIST as a
//! 4th task after KMNIST has been handled. Tests whether the ecosystem
//! continues to spawn new species or consolidates around existing ones.
//!
//! Phases:
//!   A: MF steady       (50% M, 50% F)
//!   B: introduce K     (33% each)
//!   C: K-heavy         (20% M, 20% F, 60% K)
//!   D: introduce E     (25% each task)
//!   E: E-heavy         (15% each prior + 55% E)
//!
//! Run:
//!   cargo run --release --bin group_g_long_seq
//!
//! ----- (G5 header below) -----
//!
//! G5: Knowledge-aware self-abstention on top of G4b.
//!
//! G4b showed the speciation mechanism works (new species emerges when
//! existing ones can't handle the input distribution), but the ensemble's
//! KMNIST accuracy plateaued at ~55-60% in Phase C because the frozen
//! specialists' overconfident-wrong votes on KMNIST classes diluted
//! species2's correct contributions. The G3 confidence-wrong-vote problem
//! all over again, now in a temporal setting.
//!
//! G5 adds per-species "class diet" — each species tracks which output
//! classes it has received gradient on, and on voting, suppresses outputs
//! outside its diet (multiplied by SUPPRESSION_FACTOR=0.1), then renormalizes.
//! This emulates a species "knowing what it doesn't know" without external
//! task labels — the suppression is driven by the species' own training
//! history.
//!
//! Run:
//!   cargo run --release --bin group_g_eco_aware
//!
//! ----- (G4b header kept below for reference) -----
//!
//! G4b: Frozen-specialists variant (v2).
//!
//! Lessons from G4 and G4b-v1:
//! - G4 (existing pops can adapt via dead-time training): no speciation event,
//!   pops became generalists.
//! - G4b-v1 (frozen pops with per-failure exp backoff): exp backoff was too
//!   aggressive — the right specialist was often dead when its task arrived,
//!   destroying the ensemble even in Phase A.
//!
//! G4b-v2 cleans up the routing semantics:
//! - **Frozen specialists** (pre-trained MNIST, Fashion): always vote, never
//!   die. They are immortal but their knowledge is fixed.
//! - **New species** (spawned dynamically): trained on the ensemble's failure
//!   buffer. After a warmup period they join voting. They CAN die via the
//!   original per-failure exp backoff (to reflect that a new species in a
//!   shifting environment may be selected against).
//! - **Spawn trigger**: ensemble's rolling-100-example accuracy stays below
//!   55% for 30 consecutive steps. This catches a real ecosystem collapse,
//!   not random short failure streaks.
//! - **Failure buffer**: accumulates examples the ensemble got wrong. New
//!   species inherit this buffer at spawn time and continue adding to it as
//!   it trains.
//!
//! Run:
//!   cargo run --release --bin group_g_eco_frozen

use std::collections::VecDeque;
use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::{Niche, clone_population};
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 40; // 10 M + 10 F + 10 K + 10 E
const EMNIST_LABEL_OFFSET: usize = 30;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;

const MNIST_LABEL_OFFSET: usize = 0;
const FASHION_LABEL_OFFSET: usize = 10;
const KMNIST_LABEL_OFFSET: usize = 20;

const POP_SIZE: usize = 30;
const FITNESS_WINDOW: usize = 1000;
const PRETRAIN_STEPS: u64 = 100_000;
const PRETRAIN_BATCH: u64 = 100;
const PRETRAIN_EVOLVE_INTERVAL: u64 = 10_000;
const PRETRAIN_LR_START: f32 = 0.01;
const PRETRAIN_LR_END: f32 = 0.001;

const PHASE_A_STEPS: u64 = 20_000;
const PHASE_B_STEPS: u64 = 30_000;
const PHASE_C_STEPS: u64 = 80_000;
const PHASE_D_STEPS: u64 = 30_000;
const PHASE_E_STEPS: u64 = 80_000;

const ONLINE_LR: f32 = 0.005;
const FAILURE_BUFFER_SIZE: usize = 1000;
const NEW_SPECIES_TRAIN_BATCH: usize = 16;
const NEW_SPECIES_EVOLVE_EVERY: u64 = 10_000;
const NEW_SPECIES_WARMUP: u64 = 2_000; // examples before new species joins voting

const ROLLING_WINDOW: usize = 100;
const SPAWN_ACC_THRESHOLD: f32 = 0.55;
const SPAWN_CONSECUTIVE_BAD: u32 = 30;
const SPAWN_COOLDOWN_STEPS: u64 = 5_000; // don't spawn twice in quick succession

const MAX_DEAD_TIME_EXPONENT: u32 = 10;
const REPORT_INTERVAL: u64 = 5_000;

const SEED: u64 = 0x6801;
const OUT_OF_DIET_SUPPRESSION: f32 = 0.1;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

fn lr_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

struct Species {
    name: String,
    parent: Option<String>,
    pop: Population,
    frozen: bool,
    alive: bool,
    consecutive_failures: u32,
    dead_until: u64,
    voting_starts_at: u64,
    spawned_at: u64,
    tasks_seen: [u64; 4],
    correct_per_task: [u64; 4],
    /// Which output classes this species has received gradient on. Drives
    /// the diet-aware softmax used for ensemble voting.
    class_diet: Vec<bool>,
}

impl Species {
    fn frozen_new(name: String, pop: Population, diet: Vec<bool>) -> Self {
        Species {
            name,
            parent: None,
            pop,
            frozen: true,
            alive: true,
            consecutive_failures: 0,
            dead_until: 0,
            voting_starts_at: 0,
            spawned_at: 0,
            tasks_seen: [0; 4],
            correct_per_task: [0; 4],
            class_diet: diet,
        }
    }

    fn child_new(name: String, parent: String, pop: Population, spawned_at: u64) -> Self {
        Species {
            name,
            parent: Some(parent),
            pop,
            frozen: false,
            alive: true,
            consecutive_failures: 0,
            dead_until: 0,
            voting_starts_at: spawned_at + NEW_SPECIES_WARMUP,
            spawned_at,
            tasks_seen: [0; 4],
            correct_per_task: [0; 4],
            class_diet: vec![false; OUTPUT_COUNT as usize],
        }
    }

    fn note_diet(&mut self, class: usize) {
        if class < self.class_diet.len() {
            self.class_diet[class] = true;
        }
    }

    fn votes_now(&self, step: u64) -> bool {
        if self.frozen {
            true
        } else {
            self.alive && step >= self.voting_starts_at
        }
    }

    /// Raw softmax — for grading this species' own prediction.
    fn raw_softmax(&mut self, x: &[f32]) -> Vec<f32> {
        let best_idx = self
            .pop
            .individuals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        self.pop.individuals[best_idx].network.forward(x).to_vec()
    }

    /// Diet-aware softmax — suppress outputs outside class_diet, renormalize.
    /// Only applied to FROZEN species (where the diet is fixed and known to be
    /// complete for their training task). New species use raw softmax so they
    /// aren't artificially suppressed during their early training when their
    /// diet is still expanding.
    fn diet_aware_softmax(&mut self, x: &[f32]) -> Vec<f32> {
        let raw = self.raw_softmax(x);
        if !self.frozen {
            return raw;
        }
        let mut adjusted: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(c, &p)| {
                if c < self.class_diet.len() && self.class_diet[c] {
                    p
                } else {
                    p * OUT_OF_DIET_SUPPRESSION
                }
            })
            .collect();
        let sum: f32 = adjusted.iter().sum();
        if sum > 1e-9 {
            for v in &mut adjusted {
                *v /= sum;
            }
        }
        adjusted
    }

    /// Grade a non-frozen species on this example. Returns whether it died.
    fn grade_and_maybe_die(&mut self, correct: bool, step: u64) -> bool {
        if self.frozen {
            return false;
        }
        if correct {
            self.consecutive_failures = 0;
        } else {
            self.consecutive_failures += 1;
            if self.consecutive_failures >= 5 {
                // dies and goes into exp backoff
                let exp = (self.consecutive_failures - 4).min(MAX_DEAD_TIME_EXPONENT);
                self.dead_until = step + (1u64 << exp);
                self.alive = false;
                return true;
            }
        }
        false
    }

    fn check_revive(&mut self, step: u64) {
        if !self.frozen && !self.alive && step >= self.dead_until {
            self.alive = true;
            self.consecutive_failures = 0;
        }
    }
}

fn build_population(
    pop_size: usize,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
) -> Population {
    let mut individuals = Vec::with_capacity(pop_size);
    for i in 0..pop_size {
        let init = if i % 2 == 0 {
            PatchInit::Spatial
        } else {
            PatchInit::Random
        };
        let genome = Genome::new_with_patches(
            INPUT_COUNT,
            OUTPUT_COUNT,
            IMG_WIDTH,
            N_SEED_PATCHES,
            PATCH_SIDE,
            init,
            0,
            tracker,
            rng,
        );
        individuals.push(Individual::from_genome(genome, i as u32, FITNESS_WINDOW, 1));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

fn pretrain(
    name: &str,
    task_label_offset: usize,
    n_task_classes: usize,
    train_data: &Dataset,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    evolution: &EvolutionConfig,
) -> Species {
    println!(
        "\n--- pre-training {} (offset {}) ---",
        name, task_label_offset
    );
    let pop = build_population(POP_SIZE, tracker, rng);
    let arc = Arc::new(vec![Dataset {
        images: train_data.images.clone(),
        labels: train_data.labels.clone(),
    }]);
    let stream = DataStream::new(Arc::clone(&arc), vec![1.0], vec![task_label_offset]);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, stream, name.to_string(), niche_rng);

    let mut step = 0u64;
    while step < PRETRAIN_STEPS {
        let lr = lr_at(PRETRAIN_LR_START, PRETRAIN_LR_END, step, PRETRAIN_STEPS);
        niche.train_batch(lr, PRETRAIN_BATCH as usize);
        step += PRETRAIN_BATCH;
        if step % PRETRAIN_EVOLVE_INTERVAL == 0 && step < PRETRAIN_STEPS {
            niche.evolve(tracker, evolution);
        }
        if step % 25_000 == 0 {
            println!("  step {:>6} best_fit={:.4}", step, niche.best_fitness());
        }
    }
    let mut diet = vec![false; OUTPUT_COUNT as usize];
    for c in task_label_offset..task_label_offset + n_task_classes {
        if c < diet.len() {
            diet[c] = true;
        }
    }
    Species::frozen_new(name.to_string(), niche.population, diet)
}

struct PhaseStream {
    datasets: Vec<Dataset>,
    offsets: Vec<usize>,
    ratios: Vec<f32>,
}

impl PhaseStream {
    fn sample(&self, rng: &mut StdRng) -> (Vec<f32>, usize, usize) {
        let mut cum = Vec::with_capacity(self.ratios.len());
        let mut running = 0.0f32;
        for &r in &self.ratios {
            running += r;
            cum.push(running);
        }
        let total = running;
        let roll: f32 = rng.random::<f32>() * total;
        let ds_idx = cum.iter().position(|&c| roll < c).unwrap_or(cum.len() - 1);
        let ex_idx = rng.random_range(0..self.datasets[ds_idx].images.len());
        let raw_label = self.datasets[ds_idx].labels[ex_idx] as usize;
        let joint_label = raw_label + self.offsets[ds_idx];
        let img = self.datasets[ds_idx].images[ex_idx].clone();
        (img, joint_label, ds_idx)
    }
}

fn ensemble_predict(species: &mut [Species], voters: &[usize], x: &[f32]) -> usize {
    let n_cls = OUTPUT_COUNT as usize;
    let mut avg = vec![0.0f32; n_cls];
    let per_spec: Vec<Vec<f32>> = voters
        .iter()
        .map(|&i| species[i].diet_aware_softmax(x))
        .collect();
    for probs in &per_spec {
        for (c, &p) in probs.iter().enumerate() {
            avg[c] += p;
        }
    }
    if !per_spec.is_empty() {
        let n = per_spec.len() as f32;
        for c in &mut avg {
            *c /= n;
        }
    }
    argmax(&avg)
}

fn train_new_species_batch(
    s: &mut Species,
    failure_buffer: &VecDeque<(Vec<f32>, usize)>,
    rng: &mut StdRng,
    lr: f32,
) {
    if s.frozen || failure_buffer.is_empty() {
        return;
    }
    let bs = NEW_SPECIES_TRAIN_BATCH.min(failure_buffer.len());
    let buf_vec: Vec<&(Vec<f32>, usize)> = failure_buffer.iter().collect();
    let sampled: Vec<&(Vec<f32>, usize)> = buf_vec.sample(rng, bs).cloned().collect();
    // Mark the labels we're training on as in-diet for this species.
    for (_x, y) in &sampled {
        s.note_diet(*y);
    }
    let examples: Vec<(&[f32], usize, usize)> =
        sampled.iter().map(|(x, y)| (x.as_slice(), *y, 0)).collect();
    s.pop.train_batch(&examples, lr);
}

fn main() {
    println!("=== Group G / G4b-v2: Frozen-specialists eco routing ===");

    println!("\nLoading data...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist");
    let mnist_lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist");
    let fashion_imgs = mixed::load_idx_images(
        DatasetKind::FashionMnist.images_path(),
        DatasetKind::FashionMnist.transpose(),
    )
    .expect("fashion");
    let fashion_lbls =
        mixed::load_idx_labels(DatasetKind::FashionMnist.labels_path()).expect("fashion");
    let kmnist_imgs = mixed::load_idx_images(
        DatasetKind::Kmnist.images_path(),
        DatasetKind::Kmnist.transpose(),
    )
    .expect("kmnist");
    let kmnist_lbls = mixed::load_idx_labels(DatasetKind::Kmnist.labels_path()).expect("kmnist");
    let emnist_imgs_all = mixed::load_idx_images(
        DatasetKind::EmnistBalanced.images_path(),
        DatasetKind::EmnistBalanced.transpose(),
    )
    .expect("emnist");
    let emnist_lbls_all =
        mixed::load_idx_labels(DatasetKind::EmnistBalanced.labels_path()).expect("emnist");
    // Filter to just labels 0-9 (10 EMNIST classes) to match our 10-class slot.
    let mut emnist_imgs: Vec<Vec<f32>> = Vec::new();
    let mut emnist_lbls: Vec<u8> = Vec::new();
    for (img, &lbl) in emnist_imgs_all.iter().zip(emnist_lbls_all.iter()) {
        if (lbl as usize) < 10 {
            emnist_imgs.push(img.clone());
            emnist_lbls.push(lbl);
        }
    }
    println!(
        "  emnist filtered to labels 0-9: {} examples",
        emnist_imgs.len()
    );

    fn split(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let tr = (n as f32 * TRAIN_FRACTION) as usize;
        let (a, b): (Vec<_>, Vec<_>) = imgs.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let a_i: Vec<Vec<f32>> = a.into_iter().map(|(_, v)| v).collect();
        let b_i: Vec<Vec<f32>> = b.into_iter().map(|(_, v)| v).collect();
        let (la, lb): (Vec<_>, Vec<_>) = lbls.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let la_l: Vec<u8> = la.into_iter().map(|(_, v)| v).collect();
        let lb_l: Vec<u8> = lb.into_iter().map(|(_, v)| v).collect();
        (a_i, la_l, b_i, lb_l)
    }
    let (mn_i, mn_l, _, _) = split(mnist_imgs, mnist_lbls);
    let (fa_i, fa_l, _, _) = split(fashion_imgs, fashion_lbls);
    let (km_i, km_l, _, _) = split(kmnist_imgs, kmnist_lbls);
    let (em_i, em_l, _, _) = split(emnist_imgs, emnist_lbls);

    let mnist_train = Dataset {
        images: mn_i,
        labels: mn_l,
    };
    let fashion_train = Dataset {
        images: fa_i,
        labels: fa_l,
    };
    let kmnist_train = Dataset {
        images: km_i,
        labels: km_l,
    };
    let emnist_train = Dataset {
        images: em_i,
        labels: em_l,
    };

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = POP_SIZE;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = 0.10;
    evolution.mutation.add_patch_burst_prob = 0.05;
    evolution.mutation.add_patch_burst_count = 4;
    evolution.mutation.warm_patch_insertion = true;
    evolution.mutation.warm_parent_ratio = 0.5;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mnist_sp = pretrain(
        "mnist",
        MNIST_LABEL_OFFSET,
        10,
        &mnist_train,
        &mut tracker,
        &mut rng,
        &evolution,
    );
    let fashion_sp = pretrain(
        "fashion",
        FASHION_LABEL_OFFSET,
        10,
        &fashion_train,
        &mut tracker,
        &mut rng,
        &evolution,
    );
    let mut species: Vec<Species> = vec![mnist_sp, fashion_sp];

    println!("\n=== ONLINE PHASE (specialists frozen) ===");
    let mut stream_rng = StdRng::seed_from_u64(SEED + 1000);
    let mut train_rng = StdRng::seed_from_u64(SEED + 2000);

    let datasets = vec![mnist_train, fashion_train, kmnist_train, emnist_train];
    let offsets = vec![
        MNIST_LABEL_OFFSET,
        FASHION_LABEL_OFFSET,
        KMNIST_LABEL_OFFSET,
        EMNIST_LABEL_OFFSET,
    ];

    let phases: Vec<(&str, u64, Vec<f32>)> = vec![
        ("A: MF steady", PHASE_A_STEPS, vec![0.5, 0.5, 0.0, 0.0]),
        (
            "B: introduce K",
            PHASE_B_STEPS,
            vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
        ),
        ("C: K-heavy", PHASE_C_STEPS, vec![0.2, 0.2, 0.6, 0.0]),
        (
            "D: introduce E",
            PHASE_D_STEPS,
            vec![0.25, 0.25, 0.25, 0.25],
        ),
        ("E: E-heavy", PHASE_E_STEPS, vec![0.15, 0.15, 0.15, 0.55]),
    ];

    let mut total_step: u64 = 0;
    // Ensemble's recent outcomes
    let mut rolling: VecDeque<bool> = VecDeque::with_capacity(ROLLING_WINDOW);
    let mut consec_below: u32 = 0;
    let mut last_spawn_at: u64 = 0;
    // Shared failure buffer for the ecosystem
    let mut failure_buffer: VecDeque<(Vec<f32>, usize)> =
        VecDeque::with_capacity(FAILURE_BUFFER_SIZE);

    let mut rolling_per_task: [VecDeque<bool>; 4] = [
        VecDeque::new(),
        VecDeque::new(),
        VecDeque::new(),
        VecDeque::new(),
    ];

    let mut history_steps: Vec<u64> = Vec::new();
    let mut history_acc: Vec<f32> = Vec::new();
    let mut history_n_species: Vec<usize> = Vec::new();
    let mut history_per_task: Vec<[f32; 4]> = Vec::new();

    for (phase_name, phase_steps, ratios) in phases {
        println!(
            "\n>>> Phase {}: {} steps, ratios {:?}",
            phase_name, phase_steps, ratios
        );
        let stream = PhaseStream {
            datasets: datasets
                .iter()
                .map(|d| Dataset {
                    images: d.images.clone(),
                    labels: d.labels.clone(),
                })
                .collect(),
            offsets: offsets.clone(),
            ratios,
        };

        let phase_start = total_step;
        while total_step < phase_start + phase_steps {
            let (x, y_true, source_task) = stream.sample(&mut stream_rng);

            // Revive any dead new species
            for s in species.iter_mut() {
                s.check_revive(total_step);
            }

            // Determine voters: all frozen + alive non-frozen past warmup
            let voters: Vec<usize> = species
                .iter()
                .enumerate()
                .filter(|(_, s)| s.votes_now(total_step))
                .map(|(i, _)| i)
                .collect();

            // Vote
            let pred = if voters.is_empty() {
                // Edge case: all dead non-frozen (frozen always vote). Shouldn't happen.
                argmax(&species[0].diet_aware_softmax(&x))
            } else {
                ensemble_predict(&mut species, &voters, &x)
            };
            let correct = pred == y_true;

            rolling.push_back(correct);
            if rolling.len() > ROLLING_WINDOW {
                rolling.pop_front();
            }
            rolling_per_task[source_task].push_back(correct);
            if rolling_per_task[source_task].len() > 200 {
                rolling_per_task[source_task].pop_front();
            }

            // Grade individual non-frozen voters (frozen are unaffected)
            for &i in &voters {
                let p_pred = argmax(&species[i].raw_softmax(&x));
                let p_correct = p_pred == y_true;
                if p_correct {
                    species[i].correct_per_task[source_task] += 1;
                }
                species[i].tasks_seen[source_task] += 1;
                let _ = species[i].grade_and_maybe_die(p_correct, total_step);
            }

            // Add to shared failure buffer if ensemble was wrong
            if !correct {
                failure_buffer.push_back((x.clone(), y_true));
                if failure_buffer.len() > FAILURE_BUFFER_SIZE {
                    failure_buffer.pop_front();
                }
            }

            // Train non-frozen species on failure buffer
            for s in species.iter_mut() {
                if !s.frozen {
                    train_new_species_batch(s, &failure_buffer, &mut train_rng, ONLINE_LR);
                    if total_step % NEW_SPECIES_EVOLVE_EVERY == 0
                        && total_step > s.spawned_at + 1000
                    {
                        s.pop.evolve(&mut tracker, &evolution, &mut train_rng);
                    }
                }
            }

            // Check spawn trigger
            if rolling.len() == ROLLING_WINDOW {
                let r_acc = rolling.iter().filter(|c| **c).count() as f32 / ROLLING_WINDOW as f32;
                if r_acc < SPAWN_ACC_THRESHOLD {
                    consec_below += 1;
                } else {
                    consec_below = 0;
                }
                if consec_below >= SPAWN_CONSECUTIVE_BAD
                    && total_step >= last_spawn_at + SPAWN_COOLDOWN_STEPS
                {
                    // Spawn from the species with the most patches (proxy: largest pop)
                    // or just from MNIST as default
                    let parent_idx = 0; // start by branching off MNIST
                    let parent_name = species[parent_idx].name.clone();
                    let new_name = format!("species{}", species.len());
                    println!(
                        "  [step {}] *** SPAWN '{}' from '{}' — rolling_acc={:.3} ({} steps below threshold)",
                        total_step, new_name, parent_name, r_acc, consec_below
                    );
                    let mut next_id = species[parent_idx].pop.next_individual_id;
                    let new_pop =
                        clone_population(&species[parent_idx].pop, FITNESS_WINDOW, 1, &mut next_id);
                    let new_sp = Species::child_new(new_name, parent_name, new_pop, total_step);
                    species.push(new_sp);
                    consec_below = 0;
                    last_spawn_at = total_step;
                }
            }

            total_step += 1;

            if total_step % REPORT_INTERVAL == 0 {
                let r_acc: f32 = if rolling.is_empty() {
                    0.0
                } else {
                    rolling.iter().filter(|c| **c).count() as f32 / rolling.len() as f32
                };
                let per_task_acc: [f32; 4] = [0, 1, 2, 3].map(|t| {
                    if rolling_per_task[t].is_empty() {
                        0.0
                    } else {
                        rolling_per_task[t].iter().filter(|c| **c).count() as f32
                            / rolling_per_task[t].len() as f32
                    }
                });
                let species_str: Vec<String> = species
                    .iter()
                    .map(|s| {
                        let voting = s.votes_now(total_step);
                        let tag = if s.frozen {
                            "F"
                        } else if voting {
                            "v"
                        } else if !s.alive {
                            "d"
                        } else {
                            "w"
                        };
                        format!("{}{}", s.name, tag)
                    })
                    .collect();
                history_steps.push(total_step);
                history_acc.push(r_acc);
                history_n_species.push(species.len());
                history_per_task.push(per_task_acc);

                println!(
                    "  step {:>7} rolling={:.3} per_task=[M={:.2} F={:.2} K={:.2} E={:.2}] n_species={} fb={} species=[{}]",
                    total_step,
                    r_acc,
                    per_task_acc[0],
                    per_task_acc[1],
                    per_task_acc[2],
                    per_task_acc[3],
                    species.len(),
                    failure_buffer.len(),
                    species_str.join(", ")
                );
            }
        }

        println!("\n  end of phase {}, total_step={}", phase_name, total_step);
        for s in &species {
            let acc_per_task: Vec<f32> = (0..4)
                .map(|t| {
                    if s.tasks_seen[t] == 0 {
                        0.0
                    } else {
                        s.correct_per_task[t] as f32 / s.tasks_seen[t] as f32
                    }
                })
                .collect();
            println!(
                "    {} (parent={:?}, frozen={}, spawned@{}, alive={}, conn≈{}) seen=[{},{},{},{}] acc=[{:.3},{:.3},{:.3},{:.3}]",
                s.name,
                s.parent,
                s.frozen,
                s.spawned_at,
                s.alive,
                s.pop.avg_connections() as u32,
                s.tasks_seen[0],
                s.tasks_seen[1],
                s.tasks_seen[2],
                s.tasks_seen[3],
                acc_per_task[0],
                acc_per_task[1],
                acc_per_task[2],
                acc_per_task[3]
            );
        }
    }

    println!("\n=== FINAL HISTORY ===");
    println!(
        "{:<10}{:<14}{:<14}{:<10}{:<10}{:<10}{:<10}",
        "step", "rolling_acc", "n_species", "M_acc", "F_acc", "K_acc", "E_acc"
    );
    for i in 0..history_steps.len() {
        println!(
            "{:<10}{:<14.4}{:<14}{:<10.3}{:<10.3}{:<10.3}{:<10.3}",
            history_steps[i],
            history_acc[i],
            history_n_species[i],
            history_per_task[i][0],
            history_per_task[i][1],
            history_per_task[i][2],
            history_per_task[i][3]
        );
    }
}
