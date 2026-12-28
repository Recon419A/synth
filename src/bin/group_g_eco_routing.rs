//! Group G / G4: Ecological routing with population-level liveness, dead-time
//! adaptation, and speciation under regime shift.
//!
//! The user's framing: niches are species; tasks are food; success-on-a-task
//! is energy. A specialist that can't classify an incoming example "starves"
//! — gets removed from the voting pool for an exponential-backoff timeout.
//! During its dead time it keeps training on the examples it failed to eat.
//! If failures sustain across all populations (a novel "color of food"), a
//! new species is spawned from the lineage most-exposed to it and trains up
//! on the accumulated failure buffer.
//!
//! Pre-train two populations independently:
//!   - MNIST pop (sees only MNIST during pre-training, outputs 0-9)
//!   - Fashion pop (sees only Fashion, outputs 10-19)
//! Both populations have 30 outputs (10 MNIST + 10 Fashion + 10 KMNIST); the
//! unseen output classes drift to near-random during pre-training.
//!
//! Then run a 3-phase online stream:
//!   - Phase A (0..N_A):       MNIST/Fashion 50/50 — should be steady-state
//!   - Phase B (N_A..N_A+N_B): introduce KMNIST gradually (1/3 each task)
//!   - Phase C (...):           KMNIST-heavy (60% KMNIST + 20/20 MNIST/Fashion)
//!
//! Per-example mechanics:
//!   - Alive populations vote via averaged softmax of their best individual.
//!   - Argmax of the average is the system's prediction.
//!   - Each alive population is graded on its own argmax. Failed populations
//!     go dead for 2^min(consec_failures, 10) examples.
//!   - Dead populations train on a batch from their failure buffer every step
//!     and evolve periodically.
//!   - If `consec_ensemble_failures` exceeds NEW_SPECIES_THRESHOLD, spawn a new
//!     species by cloning the population with the largest failure buffer (the
//!     most-exposed lineage) and resetting it to alive.
//!
//! Run:
//!   cargo run --release --bin group_g_eco_routing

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
const OUTPUT_COUNT: u32 = 30; // 10 MNIST + 10 Fashion + 10 KMNIST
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

// Online phase parameters
const PHASE_A_STEPS: u64 = 30_000; // steady MF
const PHASE_B_STEPS: u64 = 30_000; // introduce KMNIST 1/3 each
const PHASE_C_STEPS: u64 = 200_000; // KMNIST-heavy
const ONLINE_LR: f32 = 0.005;
const FAILURE_BUFFER_SIZE: usize = 500;
const DEAD_TIME_TRAIN_BATCH: usize = 16;
const DEAD_TIME_EVOLVE_EVERY: u64 = 10_000;
const NEW_SPECIES_THRESHOLD: u32 = 50; // consecutive ensemble failures
const MAX_DEAD_TIME_EXPONENT: u32 = 10; // dead time caps at 2^10 = 1024
const REPORT_INTERVAL: u64 = 5_000;

const SEED: u64 = 0x6401;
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

/// One species in the ecosystem.
struct Species {
    name: String,
    parent: Option<String>,
    pop: Population,
    alive: bool,
    consecutive_failures: u32,
    dead_until: u64,
    /// (input, joint_label) of recently-failed examples — the "food" the species
    /// has been unable to eat.
    failure_buffer: VecDeque<(Vec<f32>, usize)>,
    spawned_at: u64,
    /// Tracks which tasks this species has been exposed to (for diagnostic only).
    tasks_seen: [u64; 3],
    /// Per-task task-i correct count over its lifetime (diagnostic).
    correct_per_task: [u64; 3],
    total_seen: u64,
}

impl Species {
    fn new(name: String, parent: Option<String>, pop: Population, spawned_at: u64) -> Self {
        Species {
            name,
            parent,
            pop,
            alive: true,
            consecutive_failures: 0,
            dead_until: 0,
            failure_buffer: VecDeque::with_capacity(FAILURE_BUFFER_SIZE),
            spawned_at,
            tasks_seen: [0; 3],
            correct_per_task: [0; 3],
            total_seen: 0,
        }
    }

    /// Best-individual softmax forward.
    fn softmax(&mut self, x: &[f32]) -> Vec<f32> {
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

    /// Apply exponential backoff after a failure.
    fn fail(&mut self, x: &[f32], y: usize, step: u64) {
        self.consecutive_failures += 1;
        let exp = self.consecutive_failures.min(MAX_DEAD_TIME_EXPONENT);
        self.dead_until = step + (1u64 << exp);
        self.alive = false;
        self.failure_buffer.push_back((x.to_vec(), y));
        if self.failure_buffer.len() > FAILURE_BUFFER_SIZE {
            self.failure_buffer.pop_front();
        }
    }

    fn succeed(&mut self) {
        self.consecutive_failures = 0;
    }

    /// Try to revive if dead-time has expired.
    fn check_revive(&mut self, step: u64) {
        if !self.alive && step >= self.dead_until {
            self.alive = true;
            self.consecutive_failures = 0;
        }
    }

    /// Train one batch from the failure buffer.
    fn train_on_failures(&mut self, rng: &mut StdRng, lr: f32) {
        if self.failure_buffer.is_empty() {
            return;
        }
        let bs = DEAD_TIME_TRAIN_BATCH.min(self.failure_buffer.len());
        let buf_vec: Vec<&(Vec<f32>, usize)> = self.failure_buffer.iter().collect();
        let sampled: Vec<&(Vec<f32>, usize)> = buf_vec.sample(rng, bs).cloned().collect();
        let examples: Vec<(&[f32], usize, usize)> =
            sampled.iter().map(|(x, y)| (x.as_slice(), *y, 0)).collect();
        self.pop.train_batch(&examples, lr);
    }
}

fn task_of_label(joint_label: usize) -> usize {
    if joint_label < FASHION_LABEL_OFFSET {
        0
    } else if joint_label < KMNIST_LABEL_OFFSET {
        1
    } else {
        2
    }
}

fn task_name(task: usize) -> &'static str {
    match task {
        0 => "MNIST",
        1 => "Fashion",
        2 => "KMNIST",
        _ => "?",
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
    train_data: &Dataset,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    evolution: &EvolutionConfig,
) -> Species {
    println!(
        "\n--- pre-training {} (label offset {}, {} train examples) ---",
        name,
        task_label_offset,
        train_data.images.len()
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
            println!(
                "  step {:>6} best_fit={:.4} avg_fit={:.4}",
                step,
                niche.best_fitness(),
                niche.avg_fitness()
            );
        }
    }
    Species::new(name.to_string(), None, niche.population, 0)
}

/// Sample one example from a configured per-step task mix.
struct PhaseStream {
    datasets: Vec<Dataset>, // mnist, fashion, kmnist (training splits)
    offsets: Vec<usize>,
    ratios: Vec<f32>, // current mix
}

impl PhaseStream {
    fn sample(&self, rng: &mut StdRng) -> (Vec<f32>, usize, usize) {
        // Cumulative ratio selection.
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
        (img, joint_label, ds_idx) // ds_idx = task index (0/1/2)
    }
}

fn ensemble_predict(species: &mut [Species], alive_idx: &[usize], x: &[f32]) -> (usize, Vec<f32>) {
    let n_cls = OUTPUT_COUNT as usize;
    let mut avg = vec![0.0f32; n_cls];
    let mut n = 0usize;
    let per_spec: Vec<Vec<f32>> = alive_idx.iter().map(|&i| species[i].softmax(x)).collect();
    for probs in &per_spec {
        for (c, &p) in probs.iter().enumerate() {
            avg[c] += p;
        }
        n += 1;
    }
    if n > 0 {
        for c in &mut avg {
            *c /= n as f32;
        }
    }
    (argmax(&avg), avg)
}

fn fallback_predict(species: &mut [Species], x: &[f32]) -> usize {
    // All dead — pick the species with smallest dead_until - now (i.e., next-to-revive).
    let pick = species
        .iter()
        .enumerate()
        .min_by_key(|(_, s)| s.dead_until)
        .map(|(i, _)| i)
        .unwrap_or(0);
    argmax(&species[pick].softmax(x))
}

fn main() {
    println!("=== Group G / G4: Ecological routing + speciation under regime shift ===");

    // ---- Load data
    println!("\nLoading MNIST + Fashion + KMNIST...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist images");
    let mnist_lbls =
        mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist labels");
    let fashion_imgs = mixed::load_idx_images(
        DatasetKind::FashionMnist.images_path(),
        DatasetKind::FashionMnist.transpose(),
    )
    .expect("fashion images");
    let fashion_lbls =
        mixed::load_idx_labels(DatasetKind::FashionMnist.labels_path()).expect("fashion labels");
    let kmnist_imgs = mixed::load_idx_images(
        DatasetKind::Kmnist.images_path(),
        DatasetKind::Kmnist.transpose(),
    )
    .expect("kmnist images");
    let kmnist_lbls =
        mixed::load_idx_labels(DatasetKind::Kmnist.labels_path()).expect("kmnist labels");

    fn split(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let train_n = (n as f32 * TRAIN_FRACTION) as usize;
        let (tr_i, te_i): (Vec<_>, Vec<_>) = imgs
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let tr_i: Vec<Vec<f32>> = tr_i.into_iter().map(|(_, v)| v).collect();
        let te_i: Vec<Vec<f32>> = te_i.into_iter().map(|(_, v)| v).collect();
        let (tr_l, te_l): (Vec<_>, Vec<_>) = lbls
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let tr_l: Vec<u8> = tr_l.into_iter().map(|(_, v)| v).collect();
        let te_l: Vec<u8> = te_l.into_iter().map(|(_, v)| v).collect();
        (tr_i, tr_l, te_i, te_l)
    }
    let (mn_train_i, mn_train_l, _mn_test_i, _mn_test_l) = split(mnist_imgs, mnist_lbls);
    let (fa_train_i, fa_train_l, _fa_test_i, _fa_test_l) = split(fashion_imgs, fashion_lbls);
    let (km_train_i, km_train_l, _km_test_i, _km_test_l) = split(kmnist_imgs, kmnist_lbls);
    println!(
        "  train sizes: mnist={} fashion={} kmnist={}",
        mn_train_i.len(),
        fa_train_i.len(),
        km_train_i.len()
    );

    let mnist_train = Dataset {
        images: mn_train_i,
        labels: mn_train_l,
    };
    let fashion_train = Dataset {
        images: fa_train_i,
        labels: fa_train_l,
    };
    let kmnist_train = Dataset {
        images: km_train_i,
        labels: km_train_l,
    };

    // ---- Evolution config (same as Group E / G1)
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

    // ---- Pre-train two species
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mnist_species = pretrain(
        "mnist",
        MNIST_LABEL_OFFSET,
        &mnist_train,
        &mut tracker,
        &mut rng,
        &evolution,
    );
    let fashion_species = pretrain(
        "fashion",
        FASHION_LABEL_OFFSET,
        &fashion_train,
        &mut tracker,
        &mut rng,
        &evolution,
    );
    let mut species: Vec<Species> = vec![mnist_species, fashion_species];

    // Print initial fitness scores per task on a quick eval
    println!("\n--- after pre-training, quick eval ---");
    {
        let mut probe = |s: &mut Species, x: &[f32]| argmax(&s.softmax(x));
        for (taski, (ds, off)) in [
            (&mnist_train, MNIST_LABEL_OFFSET),
            (&fashion_train, FASHION_LABEL_OFFSET),
            (&kmnist_train, KMNIST_LABEL_OFFSET),
        ]
        .iter()
        .enumerate()
        {
            let n_probe = 500.min(ds.images.len());
            for (si, s) in species.iter_mut().enumerate() {
                let mut correct = 0usize;
                for j in 0..n_probe {
                    let y = ds.labels[j] as usize + off;
                    if probe(s, &ds.images[j]) == y {
                        correct += 1;
                    }
                }
                println!(
                    "  species {} on task {}: {}/{} = {:.3}",
                    si,
                    task_name(taski),
                    correct,
                    n_probe,
                    correct as f32 / n_probe as f32
                );
            }
        }
    }

    // ---- Online phase with 3 sub-phases
    println!("\n=== ONLINE PHASE ===");
    let mut stream_rng = StdRng::seed_from_u64(SEED + 1000);
    let mut train_rng = StdRng::seed_from_u64(SEED + 2000);

    let datasets = vec![mnist_train, fashion_train, kmnist_train];
    let offsets = vec![
        MNIST_LABEL_OFFSET,
        FASHION_LABEL_OFFSET,
        KMNIST_LABEL_OFFSET,
    ];

    // Phase config: (name, total_steps, ratios)
    let phases: [(&str, u64, Vec<f32>); 3] = [
        ("A: MF steady (50/50)", PHASE_A_STEPS, vec![0.5, 0.5, 0.0]),
        (
            "B: introduce KMNIST",
            PHASE_B_STEPS,
            vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ),
        ("C: KMNIST-heavy", PHASE_C_STEPS, vec![0.2, 0.2, 0.6]),
    ];

    let mut total_step: u64 = 0;
    let mut consecutive_failed: u32 = 0;
    // Rolling 500-example correctness.
    let mut rolling: VecDeque<bool> = VecDeque::with_capacity(500);
    // Per-task rolling correctness, for diagnostics.
    let mut rolling_per_task: [VecDeque<bool>; 3] =
        [VecDeque::new(), VecDeque::new(), VecDeque::new()];

    // Per-step log for plotting (sampled every REPORT_INTERVAL).
    let mut history_steps: Vec<u64> = Vec::new();
    let mut history_rolling_acc: Vec<f32> = Vec::new();
    let mut history_n_species: Vec<usize> = Vec::new();
    let mut history_n_alive: Vec<usize> = Vec::new();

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
            // Sample example
            let (x, y_true, source_task) = stream.sample(&mut stream_rng);

            // Check revivals
            for s in species.iter_mut() {
                s.check_revive(total_step);
            }

            // Determine alive
            let alive: Vec<usize> = species
                .iter()
                .enumerate()
                .filter(|(_, s)| s.alive)
                .map(|(i, _)| i)
                .collect();

            // Vote
            let (pred, _avg) = if alive.is_empty() {
                let fb = fallback_predict(&mut species, &x);
                (fb, vec![0.0; OUTPUT_COUNT as usize])
            } else {
                ensemble_predict(&mut species, &alive, &x)
            };
            let correct = pred == y_true;
            if correct {
                consecutive_failed = 0;
            } else {
                consecutive_failed += 1;
            }

            // Rolling accuracy
            rolling.push_back(correct);
            if rolling.len() > 500 {
                rolling.pop_front();
            }
            rolling_per_task[source_task].push_back(correct);
            if rolling_per_task[source_task].len() > 200 {
                rolling_per_task[source_task].pop_front();
            }

            // Grade each alive species individually
            for &i in &alive {
                let p_pred = argmax(&species[i].softmax(&x));
                if p_pred == y_true {
                    species[i].succeed();
                    species[i].correct_per_task[source_task] += 1;
                } else {
                    species[i].fail(&x, y_true, total_step);
                }
                species[i].tasks_seen[source_task] += 1;
                species[i].total_seen += 1;
            }

            // Dead species train on failure buffer
            for s in species.iter_mut() {
                if !s.alive {
                    s.train_on_failures(&mut train_rng, ONLINE_LR);
                    if total_step % DEAD_TIME_EVOLVE_EVERY == 0 && total_step > 0 {
                        s.pop.evolve(&mut tracker, &evolution, &mut train_rng);
                    }
                }
            }

            // Spawn new species?
            if consecutive_failed >= NEW_SPECIES_THRESHOLD {
                // Parent: species with the largest failure buffer (most-exposed lineage)
                let parent_idx = species
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, s)| s.failure_buffer.len())
                    .map(|(i, _)| i)
                    .unwrap();
                let parent_name = species[parent_idx].name.clone();
                let new_name = format!("species{}", species.len());
                println!(
                    "  [step {}] *** SPAWN: '{}' from '{}' (parent has {} failures buffered)",
                    total_step,
                    new_name,
                    parent_name,
                    species[parent_idx].failure_buffer.len()
                );
                let mut next_id = species[parent_idx].pop.next_individual_id;
                let new_pop =
                    clone_population(&species[parent_idx].pop, FITNESS_WINDOW, 1, &mut next_id);
                let mut new_species_obj =
                    Species::new(new_name, Some(parent_name), new_pop, total_step);
                // Inherit the parent's failure buffer so it can start training on the right food.
                new_species_obj.failure_buffer = species[parent_idx].failure_buffer.clone();
                species.push(new_species_obj);
                consecutive_failed = 0;
            }

            total_step += 1;

            // Periodic logging
            if total_step % REPORT_INTERVAL == 0 {
                let rolling_acc: f32 = if rolling.is_empty() {
                    0.0
                } else {
                    rolling.iter().filter(|c| **c).count() as f32 / rolling.len() as f32
                };
                let n_alive = species.iter().filter(|s| s.alive).count();
                history_steps.push(total_step);
                history_rolling_acc.push(rolling_acc);
                history_n_species.push(species.len());
                history_n_alive.push(n_alive);

                // Per-task rolling accuracy
                let per_task_acc: Vec<f32> = (0..3)
                    .map(|t| {
                        if rolling_per_task[t].is_empty() {
                            0.0
                        } else {
                            rolling_per_task[t].iter().filter(|c| **c).count() as f32
                                / rolling_per_task[t].len() as f32
                        }
                    })
                    .collect();

                let alive_str: Vec<String> = species
                    .iter()
                    .map(|s| {
                        if s.alive {
                            format!("{}+", s.name)
                        } else {
                            format!("{}({})", s.name, s.dead_until.saturating_sub(total_step))
                        }
                    })
                    .collect();

                println!(
                    "  step {:>7} rolling={:.3} per_task=[M={:.2} F={:.2} K={:.2}] n_species={} alive=[{}]",
                    total_step,
                    rolling_acc,
                    per_task_acc[0],
                    per_task_acc[1],
                    per_task_acc[2],
                    species.len(),
                    alive_str.join(", ")
                );
            }
        }

        // End-of-phase summary
        println!("\n  end of phase {}, total_step={}", phase_name, total_step);
        for s in &species {
            let acc_per_task: Vec<f32> = (0..3)
                .map(|t| {
                    if s.tasks_seen[t] == 0 {
                        0.0
                    } else {
                        s.correct_per_task[t] as f32 / s.tasks_seen[t] as f32
                    }
                })
                .collect();
            println!(
                "    {} (parent={:?}, spawned@{}, alive={}, conn≈{}) seen_per_task=[{}, {}, {}] acc=[{:.3}, {:.3}, {:.3}]",
                s.name,
                s.parent,
                s.spawned_at,
                s.alive,
                s.pop.avg_connections() as u32,
                s.tasks_seen[0],
                s.tasks_seen[1],
                s.tasks_seen[2],
                acc_per_task[0],
                acc_per_task[1],
                acc_per_task[2]
            );
        }
    }

    // Final history dump
    println!("\n=== HISTORY (rolling accuracy and ecosystem state) ===");
    println!(
        "{:<10}{:<14}{:<14}{:<14}",
        "step", "rolling_acc", "n_species", "n_alive"
    );
    for (i, &step) in history_steps.iter().enumerate() {
        println!(
            "{:<10}{:<14.4}{:<14}{:<14}",
            step, history_rolling_acc[i], history_n_species[i], history_n_alive[i]
        );
    }
}
