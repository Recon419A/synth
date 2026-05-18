//! Group G / G9f: G9b + ecological succession (environment shift).
//!
//! G9b's stationary 60/25/10/5 environment produced clean carrying capacity:
//! 4 specialists, one per niche, all alive. G9f tests whether those
//! specialists are *adaptively* sustained (continue to thrive if conditions
//! change in their favor) or *historically* sustained (will go extinct if
//! the environment shifts against them).
//!
//! Setup: same as G9b for the first half (200K steps). At step 200K the
//! environment shifts: 60/25/10/5 → 5/10/25/60. The MNIST specialist (which
//! enjoyed 60% of inputs) now sees only 5%, and must survive on a niche it
//! was originally calibrated for as abundant food. Meanwhile EMNIST (now
//! 60%) suddenly has plenty of food but its specialist is sized for 5%.
//!
//! Predictions:
//! - **MNIST specialist starves**: was earning ~+0.7/step on 60% niche;
//!   on 5% niche its income drops 12× but its costs stay the same. Energy
//!   bleeds out → extinction.
//! - **Fashion intermediate**: small change (25→10), might survive but at
//!   lower margin.
//! - **K specialist gets a windfall** (10→25): more food, more income, but
//!   it's a small species and might be out-competed.
//! - **E specialist booms** (5→60): income jumps 12×. Might enable a
//!   second E specialist to spawn? Or trigger lazy generalist behavior?
//! - **Spawn dynamics**: niche-underservice trigger should fire for
//!   newly-abundant niches if existing specialists can't keep up.
//!
//! Run:
//!   cargo run --release --bin group_g_ecology_succession
//!
//! ----- (G9b base header below) -----
//!
//! G9b: G9 with HARD niche-binding for spawned species.
//!
//! G9 found that spawned species trained on the full failure buffer became
//! generalists rather than specialists, and the resulting generalist
//! invasion drove the pre-trained MNIST specialist extinct. G9b fixes this
//! by binding each spawned species to its triggering niche: it only trains
//! on failure-buffer examples within its target task, so its diet stays
//! narrow and it doesn't compete with other niches' specialists.
//!
//! Change from G9: add `target_niche: Option<usize>` to Species. New species
//! get `Some(spawn_task_idx)`. Training filters the failure buffer.
//!
//! Predict: clean carrying-capacity result. M and F pre-trained specialists
//! survive (no generalist competition). K and E specialists spawn and remain
//! specialists. ~4 total alive species at end of run, each dominating one
//! niche.
//!
//! Run:
//!   cargo run --release --bin group_g_ecology_niche
//!
//! ----- (G9 base header below) -----
//!
//! G9: Stationary heterogeneous environment with energy economics.
//!
//! Replaces G5/G8's regime-shift-triggered speciation with a continuous
//! ecosystem under energy pressure. The environment is stationary — a fixed
//! mix of 4 tasks at different frequencies (60% M, 25% F, 10% K, 5% E).
//! Each species has an energy pool. Each step:
//!   - All alive species pay metabolic_cost ∝ n_connections.
//!   - Species choose attempt/abstain based on their training diet.
//!   - Attempting species pay attempt_cost; correct attempters split the
//!     rarity-weighted reward (split-the-kill food competition).
//!   - Energy below threshold for K consecutive steps → permanent death.
//!   - Niche underservice (per-task ensemble acc < threshold for K steps)
//!     triggers a spawn. Parent: 50% clone richest existing species,
//!     50% fresh-init.
//!
//! Tests:
//! 1. Carrying capacity emerges by niche size (rare niches → fewer specialists).
//! 2. Specialists out-compete generalists on their own niche (food competition).
//! 3. System "passes" on inputs no species wants (calibrated abstention).
//! 4. Extinction + respawn produces ecological succession.
//!
//! Run:
//!   cargo run --release --bin group_g_ecology

use std::collections::VecDeque;
use std::sync::Arc;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::{Niche, clone_population};
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 40;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;
const N_TASKS: usize = 4;
const MNIST_LABEL_OFFSET: usize = 0;
const FASHION_LABEL_OFFSET: usize = 10;
const KMNIST_LABEL_OFFSET: usize = 20;
const EMNIST_LABEL_OFFSET: usize = 30;
const TASK_OFFSETS: [usize; N_TASKS] = [
    MNIST_LABEL_OFFSET,
    FASHION_LABEL_OFFSET,
    KMNIST_LABEL_OFFSET,
    EMNIST_LABEL_OFFSET,
];
const TASK_NAMES: [&str; N_TASKS] = ["M", "F", "K", "E"];

const POP_SIZE: usize = 30;
const FITNESS_WINDOW: usize = 1000;
const PRETRAIN_STEPS: u64 = 100_000;
const PRETRAIN_BATCH: u64 = 100;
const PRETRAIN_EVOLVE_INTERVAL: u64 = 10_000;
const PRETRAIN_LR_START: f32 = 0.01;
const PRETRAIN_LR_END: f32 = 0.001;

// Online phase
const ONLINE_STEPS: u64 = 400_000;
const ONLINE_LR: f32 = 0.002; // G9b: lower than G9's 0.005 to avoid divergence under niche-bound (concentrated) training
const NEW_SPECIES_TRAIN_BATCH: usize = 16;
const NEW_SPECIES_EVOLVE_EVERY: u64 = 10_000;
const NEW_SPECIES_WARMUP: u64 = 2_000;
const FAILURE_BUFFER_SIZE: usize = 1000;

// Energy economics
const INITIAL_ENERGY: f32 = 200.0;
const ATTEMPT_COST: f32 = 0.5;
const METABOLIC_COST_PER_CONN: f32 = 0.0001; // per step
const REWARD_K: f32 = 1.0; // base reward; final = REWARD_K / task_frequency
const DEATH_THRESHOLD: f32 = -50.0;
const DEATH_DURATION: u64 = 500; // consecutive steps below threshold → death

// Spawn (niche-underservice)
const NICHE_ACC_THRESHOLD: f32 = 0.5;
const NICHE_WINDOW: usize = 200; // per-task examples to evaluate underservice
const SPAWN_COOLDOWN_STEPS: u64 = 5_000;
const FRESH_INIT_PROB: f32 = 0.5; // 0.5 = D+C hybrid (clone-richest vs fresh)

// Diet-aware suppression for ensemble voting
const OUT_OF_DIET_SUPPRESSION: f32 = 0.1;

// G9f: environment frequencies are now variable across the run. See
// TASK_FREQUENCIES_BEFORE / TASK_FREQUENCIES_AFTER above. We keep a
// `TASK_FREQUENCIES` constant for code that hasn't been updated to use the
// variable form, set to the BEFORE values for use in pretrain / startup.
const TASK_FREQUENCIES: [f32; N_TASKS] = TASK_FREQUENCIES_BEFORE;

const ROLLING_WINDOW: usize = 500;
const REPORT_INTERVAL: u64 = 10_000;
const SEED: u64 = 0x69f1;
const ENV_SHIFT_STEP: u64 = 200_000;
const TASK_FREQUENCIES_BEFORE: [f32; N_TASKS] = [0.60, 0.25, 0.10, 0.05];
const TASK_FREQUENCIES_AFTER: [f32; N_TASKS] = [0.05, 0.10, 0.25, 0.60];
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

fn task_of_label(joint_label: usize) -> usize {
    if joint_label < FASHION_LABEL_OFFSET {
        0
    } else if joint_label < KMNIST_LABEL_OFFSET {
        1
    } else if joint_label < EMNIST_LABEL_OFFSET {
        2
    } else {
        3
    }
}

struct Species {
    name: String,
    parent: Option<String>,
    pop: Population,
    is_pretrained: bool,
    alive: bool,
    energy: f32,
    death_countdown: u64, // consecutive steps below threshold
    voting_starts_at: u64,
    spawned_at: u64,
    /// Total examples this species attempted (lifetime).
    attempts: u64,
    /// Total examples this species got correct (lifetime).
    correct_total: u64,
    /// Per-task lifetime attempts/correct.
    attempts_per_task: [u64; N_TASKS],
    correct_per_task: [u64; N_TASKS],
    class_diet: Vec<bool>,
    /// G9b: the task this species was spawned to handle. None for pre-trained
    /// species (they keep their pre-training niche by virtue of their initial
    /// diet). Spawned species only train on failure-buffer examples whose
    /// task matches `target_niche`.
    target_niche: Option<usize>,
}

impl Species {
    fn pretrained(name: String, pop: Population, diet: Vec<bool>) -> Self {
        Species {
            name,
            parent: None,
            pop,
            is_pretrained: true,
            alive: true,
            energy: INITIAL_ENERGY,
            death_countdown: 0,
            voting_starts_at: 0,
            spawned_at: 0,
            attempts: 0,
            correct_total: 0,
            attempts_per_task: [0; N_TASKS],
            correct_per_task: [0; N_TASKS],
            class_diet: diet,
            target_niche: None,
        }
    }

    fn child(
        name: String,
        parent: String,
        pop: Population,
        spawned_at: u64,
        target_niche: usize,
    ) -> Self {
        Species {
            name,
            parent: Some(parent),
            pop,
            is_pretrained: false,
            alive: true,
            energy: INITIAL_ENERGY,
            death_countdown: 0,
            voting_starts_at: spawned_at + NEW_SPECIES_WARMUP,
            spawned_at,
            attempts: 0,
            correct_total: 0,
            attempts_per_task: [0; N_TASKS],
            correct_per_task: [0; N_TASKS],
            class_diet: vec![false; OUTPUT_COUNT as usize],
            target_niche: Some(target_niche),
        }
    }

    fn note_diet(&mut self, class: usize) {
        if class < self.class_diet.len() {
            self.class_diet[class] = true;
        }
    }

    fn wants_to_attempt(&self, x_label_truth: usize) -> bool {
        // For now, use diet-membership as the attempt criterion.
        // True label is the *truth*, but for decision-making the species
        // doesn't know it. We approximate "does this look like food" by
        // checking whether the example's true class is in the species' diet.
        // This is a clean stand-in for an evolved "smell" — to be replaced
        // by a learned discriminator in G10.
        if x_label_truth < self.class_diet.len() {
            self.class_diet[x_label_truth]
        } else {
            false
        }
    }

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

    fn diet_aware_softmax(&mut self, x: &[f32]) -> Vec<f32> {
        let raw = self.raw_softmax(x);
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

    fn metabolic_cost(&self) -> f32 {
        let conn = self.pop.avg_connections();
        METABOLIC_COST_PER_CONN * conn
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
    task_idx: usize,
    train_data: &Dataset,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    evolution: &EvolutionConfig,
) -> Species {
    let offset = TASK_OFFSETS[task_idx];
    println!(
        "\n--- pre-training {} (task {} offset {}) ---",
        name, TASK_NAMES[task_idx], offset
    );
    let pop = build_population(POP_SIZE, tracker, rng);
    let arc = Arc::new(vec![Dataset {
        images: train_data.images.clone(),
        labels: train_data.labels.clone(),
    }]);
    let stream = DataStream::new(Arc::clone(&arc), vec![1.0], vec![offset]);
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
    for c in offset..offset + 10 {
        if c < diet.len() {
            diet[c] = true;
        }
    }
    Species::pretrained(name.to_string(), niche.population, diet)
}

fn sample_environment(
    rng: &mut StdRng,
    datasets: &[Dataset],
    freqs: &[f32; N_TASKS],
) -> (Vec<f32>, usize, usize) {
    let mut cum = Vec::with_capacity(N_TASKS);
    let mut running = 0.0f32;
    for &f in freqs {
        running += f;
        cum.push(running);
    }
    let roll: f32 = rng.random();
    let task_idx = cum.iter().position(|&c| roll < c).unwrap_or(N_TASKS - 1);
    let ex_idx = rng.random_range(0..datasets[task_idx].images.len());
    let raw_label = datasets[task_idx].labels[ex_idx] as usize;
    let joint_label = raw_label + TASK_OFFSETS[task_idx];
    let img = datasets[task_idx].images[ex_idx].clone();
    (img, joint_label, task_idx)
}

fn train_non_frozen_on_failures(
    s: &mut Species,
    failure_buffer: &VecDeque<(Vec<f32>, usize)>,
    rng: &mut StdRng,
    lr: f32,
) {
    if s.is_pretrained || failure_buffer.is_empty() {
        return;
    }
    // G9b: hard niche-binding. Filter buffer to only examples in target niche.
    let niche_filtered: Vec<&(Vec<f32>, usize)> = if let Some(target) = s.target_niche {
        failure_buffer
            .iter()
            .filter(|(_x, y)| {
                let task = if *y < FASHION_LABEL_OFFSET {
                    0
                } else if *y < KMNIST_LABEL_OFFSET {
                    1
                } else if *y < EMNIST_LABEL_OFFSET {
                    2
                } else {
                    3
                };
                task == target
            })
            .collect()
    } else {
        failure_buffer.iter().collect()
    };
    if niche_filtered.is_empty() {
        return;
    }
    let bs = NEW_SPECIES_TRAIN_BATCH.min(niche_filtered.len());
    let sampled: Vec<&(Vec<f32>, usize)> =
        niche_filtered.choose_multiple(rng, bs).cloned().collect();
    for (_x, y) in &sampled {
        s.note_diet(*y);
    }
    let examples: Vec<(&[f32], usize, usize)> =
        sampled.iter().map(|(x, y)| (x.as_slice(), *y, 0)).collect();
    s.pop.train_batch(&examples, lr);
}

fn main() {
    println!("=== Group G / G9: Ecological energy economics ===");
    println!(
        "ENV: {:.0}%M / {:.0}%F / {:.0}%K / {:.0}%E. Online steps: {}.",
        TASK_FREQUENCIES[0] * 100.0,
        TASK_FREQUENCIES[1] * 100.0,
        TASK_FREQUENCIES[2] * 100.0,
        TASK_FREQUENCIES[3] * 100.0,
        ONLINE_STEPS,
    );
    println!(
        "Energy: init={}, attempt_cost={}, metabolic_per_conn={}, reward_K={}.",
        INITIAL_ENERGY, ATTEMPT_COST, METABOLIC_COST_PER_CONN, REWARD_K
    );
    println!(
        "Reward per solve = {} / task_frequency: M={:.2}, F={:.2}, K={:.2}, E={:.2}",
        REWARD_K,
        REWARD_K / TASK_FREQUENCIES[0],
        REWARD_K / TASK_FREQUENCIES[1],
        REWARD_K / TASK_FREQUENCIES[2],
        REWARD_K / TASK_FREQUENCIES[3],
    );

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
    let mut emnist_imgs: Vec<Vec<f32>> = Vec::new();
    let mut emnist_lbls: Vec<u8> = Vec::new();
    for (img, &lbl) in emnist_imgs_all.iter().zip(emnist_lbls_all.iter()) {
        if (lbl as usize) < 10 {
            emnist_imgs.push(img.clone());
            emnist_lbls.push(lbl);
        }
    }
    println!("  emnist filtered to 0-9: {} examples", emnist_imgs.len());

    fn split(imgs: Vec<Vec<f32>>, lbls: Vec<u8>) -> Dataset {
        let n = imgs.len();
        let tr = (n as f32 * TRAIN_FRACTION) as usize;
        let (a, _): (Vec<_>, Vec<_>) = imgs.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let (la, _): (Vec<_>, Vec<_>) = lbls.into_iter().enumerate().partition(|(i, _)| *i < tr);
        Dataset {
            images: a.into_iter().map(|(_, v)| v).collect(),
            labels: la.into_iter().map(|(_, v)| v).collect(),
        }
    }
    let mnist_train = split(mnist_imgs, mnist_lbls);
    let fashion_train = split(fashion_imgs, fashion_lbls);
    let kmnist_train = split(kmnist_imgs, kmnist_lbls);
    let emnist_train = split(emnist_imgs, emnist_lbls);
    let datasets: Vec<Dataset> = vec![
        Dataset {
            images: mnist_train.images.clone(),
            labels: mnist_train.labels.clone(),
        },
        Dataset {
            images: fashion_train.images.clone(),
            labels: fashion_train.labels.clone(),
        },
        Dataset {
            images: kmnist_train.images.clone(),
            labels: kmnist_train.labels.clone(),
        },
        Dataset {
            images: emnist_train.images.clone(),
            labels: emnist_train.labels.clone(),
        },
    ];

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

    // Pre-train two specialists: M and F
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let mut rng = StdRng::seed_from_u64(SEED);
    let mnist_sp = pretrain("mnist", 0, &mnist_train, &mut tracker, &mut rng, &evolution);
    let fashion_sp = pretrain(
        "fashion",
        1,
        &fashion_train,
        &mut tracker,
        &mut rng,
        &evolution,
    );
    let mut species: Vec<Species> = vec![mnist_sp, fashion_sp];

    println!("\n=== ONLINE PHASE (energy economics) ===");
    let mut stream_rng = StdRng::seed_from_u64(SEED + 1000);
    let mut train_rng = StdRng::seed_from_u64(SEED + 2000);
    let mut spawn_rng = StdRng::seed_from_u64(SEED + 3000);

    let mut total_step: u64 = 0;
    let mut last_spawn_at: u64 = 0;
    let mut failure_buffer: VecDeque<(Vec<f32>, usize)> =
        VecDeque::with_capacity(FAILURE_BUFFER_SIZE);

    // Per-task rolling ensemble correctness windows (for niche underservice detection).
    let mut per_task_correct: [VecDeque<bool>; N_TASKS] = Default::default();
    // Overall rolling correctness
    let mut rolling: VecDeque<bool> = VecDeque::with_capacity(ROLLING_WINDOW);

    let mut history: Vec<(u64, f32, [f32; N_TASKS], Vec<(String, f32, bool)>)> = Vec::new();

    // G9f: environment shifts halfway through.
    let mut current_freqs = TASK_FREQUENCIES_BEFORE;
    let mut shift_done = false;

    while total_step < ONLINE_STEPS {
        if !shift_done && total_step >= ENV_SHIFT_STEP {
            current_freqs = TASK_FREQUENCIES_AFTER;
            shift_done = true;
            println!(
                "\n  [step {}] === ENVIRONMENT SHIFT === new freqs: M={:.0}% F={:.0}% K={:.0}% E={:.0}%\n",
                total_step,
                current_freqs[0] * 100.0,
                current_freqs[1] * 100.0,
                current_freqs[2] * 100.0,
                current_freqs[3] * 100.0,
            );
        }
        let (x, y_true, task_idx) = sample_environment(&mut stream_rng, &datasets, &current_freqs);

        // 1) Each alive species pays metabolic cost
        for s in species.iter_mut() {
            if s.alive {
                s.energy -= s.metabolic_cost();
            }
        }

        // 2) Each alive species decides attempt/abstain
        let attempters: Vec<usize> = species
            .iter()
            .enumerate()
            .filter(|(_, s)| s.alive && s.wants_to_attempt(y_true))
            .map(|(i, _)| i)
            .collect();

        // 3) Compute predictions from attempters; pay attempt_cost; tally correctness
        let mut individual_preds: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        // After-warmup voters are a subset of attempters; out-of-warmup new species
        // attempt-for-training but don't yet vote.
        let mut voters: Vec<usize> = Vec::new();
        for &i in &attempters {
            // Pay attempt cost
            species[i].energy -= ATTEMPT_COST;
            species[i].attempts += 1;
            species[i].attempts_per_task[task_idx] += 1;
            // Compute prediction (using diet-aware softmax for voting)
            let probs = species[i].diet_aware_softmax(&x);
            let pred = argmax(&probs);
            individual_preds.push((i, pred, probs.clone()));
            // Check warmup before adding to voters
            if total_step >= species[i].voting_starts_at {
                voters.push(i);
            }
        }

        // 4) Compute ensemble prediction (only from voters)
        let ensemble_pred: Option<usize> = if voters.is_empty() {
            None
        } else {
            let n_cls = OUTPUT_COUNT as usize;
            let mut avg = vec![0.0f32; n_cls];
            for (i, _, probs) in &individual_preds {
                if voters.contains(i) {
                    for (c, &p) in probs.iter().enumerate() {
                        avg[c] += p;
                    }
                }
            }
            let n = voters.len() as f32;
            for c in &mut avg {
                *c /= n;
            }
            Some(argmax(&avg))
        };

        // 5) Distribute reward: split-the-kill. Correct attempters (whose own
        //    argmax matched truth) split the rarity-weighted reward.
        let task_freq = current_freqs[task_idx];
        let reward_per_solve = REWARD_K / task_freq;
        let correct_attempters: Vec<usize> = individual_preds
            .iter()
            .filter(|(_, pred, _)| *pred == y_true)
            .map(|(i, _, _)| *i)
            .collect();
        let n_correct = correct_attempters.len();
        if n_correct > 0 {
            let share = reward_per_solve / n_correct as f32;
            for &i in &correct_attempters {
                species[i].energy += share;
                species[i].correct_total += 1;
                species[i].correct_per_task[task_idx] += 1;
            }
        }

        // 6) Track ensemble correctness for niche-underservice + rolling
        let ensemble_correct = ensemble_pred.map(|p| p == y_true).unwrap_or(false);
        rolling.push_back(ensemble_correct);
        if rolling.len() > ROLLING_WINDOW {
            rolling.pop_front();
        }
        per_task_correct[task_idx].push_back(ensemble_correct);
        if per_task_correct[task_idx].len() > NICHE_WINDOW {
            per_task_correct[task_idx].pop_front();
        }

        if !ensemble_correct {
            failure_buffer.push_back((x.clone(), y_true));
            if failure_buffer.len() > FAILURE_BUFFER_SIZE {
                failure_buffer.pop_front();
            }
        }

        // 7) Train non-frozen species on failure buffer
        for s in species.iter_mut() {
            train_non_frozen_on_failures(s, &failure_buffer, &mut train_rng, ONLINE_LR);
            if !s.is_pretrained
                && total_step % NEW_SPECIES_EVOLVE_EVERY == 0
                && total_step > s.spawned_at + 1000
            {
                s.pop.evolve(&mut tracker, &evolution, &mut train_rng);
            }
        }

        // 8) Death check (permanent)
        for s in species.iter_mut() {
            if s.alive {
                if s.energy < DEATH_THRESHOLD {
                    s.death_countdown += 1;
                    if s.death_countdown >= DEATH_DURATION {
                        s.alive = false;
                        println!(
                            "  [step {}] *** EXTINCTION: '{}' (final energy {:.1}, attempts={}, acc={:.3})",
                            total_step,
                            s.name,
                            s.energy,
                            s.attempts,
                            if s.attempts > 0 {
                                s.correct_total as f32 / s.attempts as f32
                            } else {
                                0.0
                            }
                        );
                    }
                } else {
                    s.death_countdown = 0;
                }
            }
        }

        // 9) Spawn trigger: niche underservice
        if total_step >= last_spawn_at + SPAWN_COOLDOWN_STEPS {
            for t in 0..N_TASKS {
                if per_task_correct[t].len() < NICHE_WINDOW {
                    continue;
                }
                let acc =
                    per_task_correct[t].iter().filter(|c| **c).count() as f32 / NICHE_WINDOW as f32;
                if acc < NICHE_ACC_THRESHOLD {
                    // Spawn for this niche. D+C hybrid.
                    let fresh = spawn_rng.random::<f32>() < FRESH_INIT_PROB;
                    let new_name = format!("species{}", species.len());
                    let (new_pop, parent_name) = if fresh {
                        let mut local_tracker =
                            InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
                        let pop = build_population(POP_SIZE, &mut local_tracker, &mut spawn_rng);
                        (pop, "fresh".to_string())
                    } else {
                        // Clone from species with highest current energy among alive
                        let richest_idx = species
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| s.alive)
                            .max_by(|(_, a), (_, b)| a.energy.partial_cmp(&b.energy).unwrap())
                            .map(|(i, _)| i)
                            .unwrap_or(0);
                        let mut next_id = species[richest_idx].pop.next_individual_id;
                        let pop = clone_population(
                            &species[richest_idx].pop,
                            FITNESS_WINDOW,
                            1,
                            &mut next_id,
                        );
                        (pop, species[richest_idx].name.clone())
                    };
                    println!(
                        "  [step {}] *** SPAWN '{}' (parent: {}) — niche '{}' acc={:.3} ({} window)",
                        total_step, new_name, parent_name, TASK_NAMES[t], acc, NICHE_WINDOW
                    );
                    let new_sp = Species::child(new_name, parent_name, new_pop, total_step, t);
                    species.push(new_sp);
                    last_spawn_at = total_step;
                    per_task_correct[t].clear(); // reset window after spawn
                    break; // one spawn per step
                }
            }
        }

        total_step += 1;

        if total_step % REPORT_INTERVAL == 0 {
            let rolling_acc = if rolling.is_empty() {
                0.0
            } else {
                rolling.iter().filter(|c| **c).count() as f32 / rolling.len() as f32
            };
            let per_task_acc: [f32; N_TASKS] = [0, 1, 2, 3].map(|t| {
                if per_task_correct[t].is_empty() {
                    0.0
                } else {
                    per_task_correct[t].iter().filter(|c| **c).count() as f32
                        / per_task_correct[t].len() as f32
                }
            });
            let species_snapshot: Vec<(String, f32, bool)> = species
                .iter()
                .map(|s| (s.name.clone(), s.energy, s.alive))
                .collect();
            history.push((
                total_step,
                rolling_acc,
                per_task_acc,
                species_snapshot.clone(),
            ));

            let species_str: Vec<String> = species
                .iter()
                .map(|s| {
                    let tag = if !s.alive {
                        "X"
                    } else if s.is_pretrained {
                        "F"
                    } else if total_step < s.voting_starts_at {
                        "w"
                    } else {
                        "v"
                    };
                    format!("{}{}({:+.0})", s.name, tag, s.energy)
                })
                .collect();
            println!(
                "  step {:>7} roll={:.3} per_task=[M={:.2} F={:.2} K={:.2} E={:.2}] fb={} species=[{}]",
                total_step,
                rolling_acc,
                per_task_acc[0],
                per_task_acc[1],
                per_task_acc[2],
                per_task_acc[3],
                failure_buffer.len(),
                species_str.join(", ")
            );
        }
    }

    println!("\n=== FINAL STATE ===");
    for s in &species {
        let lifetime_acc = if s.attempts > 0 {
            s.correct_total as f32 / s.attempts as f32
        } else {
            0.0
        };
        let acc_per_task: [f32; N_TASKS] = [0, 1, 2, 3].map(|t| {
            if s.attempts_per_task[t] > 0 {
                s.correct_per_task[t] as f32 / s.attempts_per_task[t] as f32
            } else {
                0.0
            }
        });
        println!(
            "  {} (parent={:?}, alive={}, energy={:+.1}, conn≈{}, lifetime_acc={:.3})",
            s.name,
            s.parent,
            s.alive,
            s.energy,
            s.pop.avg_connections() as u32,
            lifetime_acc
        );
        println!(
            "    attempts/task: M={} F={} K={} E={}  acc/task: M={:.3} F={:.3} K={:.3} E={:.3}",
            s.attempts_per_task[0],
            s.attempts_per_task[1],
            s.attempts_per_task[2],
            s.attempts_per_task[3],
            acc_per_task[0],
            acc_per_task[1],
            acc_per_task[2],
            acc_per_task[3],
        );
    }

    println!("\n=== HISTORY (rolling acc + per-task + species count) ===");
    println!(
        "{:<10}{:<12}{:<8}{:<8}{:<8}{:<8}{:<10}",
        "step", "roll_acc", "M", "F", "K", "E", "alive_species"
    );
    for (step, roll_acc, per_task, snapshot) in &history {
        let alive_count = snapshot.iter().filter(|(_, _, alive)| *alive).count();
        println!(
            "{:<10}{:<12.4}{:<8.3}{:<8.3}{:<8.3}{:<8.3}{:<10}",
            step, roll_acc, per_task[0], per_task[1], per_task[2], per_task[3], alive_count
        );
    }
}
