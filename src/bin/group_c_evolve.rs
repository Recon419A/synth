//! Group C, Experiment C3: first evolution run with patch-matcher nodes.
//!
//! Builds a population of patch-seeded genomes, trains them on the 4-way
//! joint task (MNIST + Fashion + KMNIST + EMNIST-balanced, 77 classes,
//! 25/25/25/25 mix), and lets evolution optimize patch indices and
//! patch counts under the integrated genome/network machinery.
//!
//! Compares against:
//!   - C1 baseline: dense [128] MLP at 77.4% overall.
//!   - C2 verifier: fixed 320 spatial 5×5 patches → linear hits 96.6%
//!     on MNIST alone (single-task).
//!
//! For Group C: patches alone (no scalar hidden layer) starting at 64
//! per individual, with mutation enabled (add_patch + patch_index_swap).
//! Single niche for the first run; ecological speciation later.
//!
//! Run:
//!   cargo run --release --bin group_c_evolve

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;
use synth::population::individual::Individual;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 77; // 10 + 10 + 10 + 47
const IMG_WIDTH: u32 = 28;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 50;
const FITNESS_WINDOW: usize = 1000;
const BATCH_SIZE: u64 = 100;
const LOG_INTERVAL: u64 = 10_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;

// Runtime overrides via env vars (defaults match C3/C4):
//   N_SEED_PATCHES   — initial patches per individual (default 64)
//   ADD_PATCH_PROB   — per-genome chance of add_patch_matcher firing per gen (default 0.05)
//   TOTAL_STEPS      — total training steps (default 500_000)
//   SEED             — RNG seed (default 0xC301)
fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

const DATASET_KINDS: &[DatasetKind] = &[
    DatasetKind::Mnist,
    DatasetKind::FashionMnist,
    DatasetKind::Kmnist,
    DatasetKind::EmnistBalanced,
];
const LABEL_OFFSETS: &[usize] = &[0, 10, 20, 30];
const N_DATASETS: usize = 4;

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

/// Load each dataset's train/test split separately (no concatenation).
struct DatasetParts {
    train_images: Vec<Vec<f32>>,
    train_labels: Vec<u8>,
    test_images: Vec<Vec<f32>>,
    test_labels: Vec<u8>,
}

fn load_parts(kind: DatasetKind, train_fraction: f32) -> std::io::Result<DatasetParts> {
    let imgs = mixed::load_idx_images(kind.images_path(), kind.transpose())?;
    let lbls = mixed::load_idx_labels(kind.labels_path())?;
    assert_eq!(imgs.len(), lbls.len());
    let n = imgs.len();
    let train_n = (n as f32 * train_fraction) as usize;
    let mut train_images = Vec::with_capacity(train_n);
    let mut train_labels = Vec::with_capacity(train_n);
    let mut test_images = Vec::with_capacity(n - train_n);
    let mut test_labels = Vec::with_capacity(n - train_n);
    for (i, (img, lbl)) in imgs.into_iter().zip(lbls.into_iter()).enumerate() {
        if i < train_n {
            train_images.push(img);
            train_labels.push(lbl);
        } else {
            test_images.push(img);
            test_labels.push(lbl);
        }
    }
    Ok(DatasetParts {
        train_images,
        train_labels,
        test_images,
        test_labels,
    })
}

fn build_population(
    pop_size: usize,
    n_seed_patches: u32,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
) -> Population {
    let mut individuals = Vec::with_capacity(pop_size);
    for i in 0..pop_size {
        // Mix half spatial / half random index patches per individual to seed
        // both styles into the population — selection decides which wins.
        let init = if i % 2 == 0 {
            PatchInit::Spatial
        } else {
            PatchInit::Random
        };
        let genome = Genome::new_with_patches(
            INPUT_COUNT,
            OUTPUT_COUNT,
            IMG_WIDTH,
            n_seed_patches,
            PATCH_SIDE,
            init,
            0,
            tracker,
            rng,
        );
        individuals.push(Individual::from_genome(
            genome,
            i as u32,
            FITNESS_WINDOW,
            N_DATASETS,
        ));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

/// Per-dataset test accuracy for one network.
fn evaluate_individual(
    net: &mut Network,
    test_per_ds: &[(Vec<Vec<f32>>, Vec<u8>)],
) -> (f32, [f32; N_DATASETS], [usize; N_DATASETS]) {
    let mut correct_by_ds = [0usize; N_DATASETS];
    let mut total_by_ds = [0usize; N_DATASETS];
    for (ds_i, (imgs, lbls)) in test_per_ds.iter().enumerate() {
        for (img, &lbl) in imgs.iter().zip(lbls.iter()) {
            let probs = net.forward(img);
            let pred = argmax(probs);
            let target = lbl as usize + LABEL_OFFSETS[ds_i];
            total_by_ds[ds_i] += 1;
            if pred == target {
                correct_by_ds[ds_i] += 1;
            }
        }
    }
    let total: usize = total_by_ds.iter().sum();
    let correct_total: usize = correct_by_ds.iter().sum();
    let overall = if total > 0 {
        correct_total as f32 / total as f32
    } else {
        0.0
    };
    let mut per_ds = [0.0f32; N_DATASETS];
    for i in 0..N_DATASETS {
        per_ds[i] = if total_by_ds[i] > 0 {
            correct_by_ds[i] as f32 / total_by_ds[i] as f32
        } else {
            0.0
        };
    }
    (overall, per_ds, total_by_ds)
}

fn main() {
    let n_seed_patches = env_u32("N_SEED_PATCHES", 64);
    let total_steps = env_u64("TOTAL_STEPS", 500_000);
    let add_patch_prob = env_f32("ADD_PATCH_PROB", 0.05);
    let per_conn_remove_prob = env_f32("PER_CONN_REMOVE_PROB", 0.0);
    let add_patch_burst_prob = env_f32("ADD_PATCH_BURST_PROB", 0.0);
    let add_patch_burst_count = env_u32("ADD_PATCH_BURST_COUNT", 8);
    let seed = env_u64("SEED", 0xC301);

    println!("=== Group C: patch-evolved population ===");
    println!(
        "POP_SIZE={}  STEPS={}  BATCH={}  LR={:.3}→{:.3}  N_SEED_PATCHES={}  PATCH_SIDE={}",
        POP_SIZE, total_steps, BATCH_SIZE, LR_START, LR_END, n_seed_patches, PATCH_SIDE,
    );
    println!(
        "ADD_PATCH_PROB={:.3}  PER_CONN_REMOVE_PROB={:.4}  ADD_PATCH_BURST_PROB={:.4} (count={})  SEED={:#x}",
        add_patch_prob, per_conn_remove_prob, add_patch_burst_prob, add_patch_burst_count, seed,
    );

    let mut rng = StdRng::seed_from_u64(seed);

    println!("\nLoading datasets...");
    let mut parts: Vec<DatasetParts> = Vec::with_capacity(N_DATASETS);
    for &kind in DATASET_KINDS {
        let p = load_parts(kind, TRAIN_FRACTION).expect("dataset load");
        println!(
            "  {:<8} train={}  test={}",
            kind.short_name(),
            p.train_images.len(),
            p.test_images.len(),
        );
        parts.push(p);
    }

    // Build train-time Arc<Vec<Dataset>> from the train splits only.
    // DataStream applies the dataset-relative label and we add label_offsets
    // here so each Dataset's labels stay raw 0..n_classes(kind).
    let train_datasets: Vec<Dataset> = parts
        .iter()
        .map(|p| Dataset {
            images: p.train_images.clone(),
            labels: p.train_labels.clone(),
        })
        .collect();
    let train_datasets_arc = Arc::new(train_datasets);

    // Test splits stay separate for per-dataset evaluation.
    let test_per_ds: Vec<(Vec<Vec<f32>>, Vec<u8>)> = parts
        .into_iter()
        .map(|p| (p.test_images, p.test_labels))
        .collect();

    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let population = build_population(POP_SIZE, n_seed_patches, &mut tracker, &mut rng);
    println!(
        "\nSeeded population: {} individuals, {} nodes / {} connections each",
        POP_SIZE,
        population.individuals[0].genome.nodes.len(),
        population.individuals[0].network.connection_count,
    );

    let ratios = vec![0.25f32; N_DATASETS];
    let label_offsets = LABEL_OFFSETS.iter().copied().collect();
    let stream = DataStream::new(Arc::clone(&train_datasets_arc), ratios, label_offsets);
    let niche_rng = StdRng::seed_from_u64(rng.gen_u64());
    let mut niche = Niche::new(population, stream, "joint".into(), niche_rng);

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = POP_SIZE;
    evolution.fitness_window = FITNESS_WINDOW;
    // Bias toward patch-space exploration; turn off scalar add_node so the
    // network shape stays patches → output with no inserted scalar hidden nodes.
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = add_patch_prob;
    evolution.mutation.per_conn_remove_prob = per_conn_remove_prob;
    evolution.mutation.add_patch_burst_prob = add_patch_burst_prob;
    evolution.mutation.add_patch_burst_count = add_patch_burst_count;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let mut step = 0u64;
    while step < total_steps {
        let lr = lr_at(LR_START, LR_END, step, total_steps);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;

        if step % LOG_INTERVAL == 0 {
            let best = niche.best_individual();
            let mut total_patches = 0usize;
            for ind in &niche.population.individuals {
                total_patches += ind
                    .genome
                    .nodes
                    .iter()
                    .filter(|n| n.patch.is_some())
                    .count();
            }
            let avg_patches = total_patches as f32 / niche.population.individuals.len() as f32;
            let best_patches = best
                .genome
                .nodes
                .iter()
                .filter(|n| n.patch.is_some())
                .count();
            println!(
                "step {:>7}  gen {:>3}  lr={:.4}  best_fit={:.4} avg_fit={:.4}  best_patches={} avg_patches={:.1}  best_conn={} avg_conn={:.0}",
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
                best_patches,
                avg_patches,
                best.network.connection_count,
                niche.avg_connections(),
            );
        }

        if step % EVOLVE_INTERVAL == 0 && step < total_steps {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    println!("\n=== Cross-evaluation on test sets ===");
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });
    for &idx in indices.iter().take(5) {
        let ind = &mut niche.population.individuals[idx];
        let n_patches = ind
            .genome
            .nodes
            .iter()
            .filter(|n| n.patch.is_some())
            .count();
        let (overall, per_ds, _) = evaluate_individual(&mut ind.network, &test_per_ds);
        println!(
            "  id={:>5} fit={:.4}  test={:.4}  m={:.4} f={:.4} k={:.4} e={:.4}  patches={} conn={}",
            ind.id,
            ind.fitness_score(),
            overall,
            per_ds[0],
            per_ds[1],
            per_ds[2],
            per_ds[3],
            n_patches,
            ind.network.connection_count,
        );
    }
}

trait RngExt {
    fn gen_u64(&mut self) -> u64;
}
impl RngExt for StdRng {
    fn gen_u64(&mut self) -> u64 {
        use rand::{Rng, RngExt};
        self.random::<u64>()
    }
}
