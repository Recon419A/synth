//! Group C, Experiment C8: ecological speciation across the 4 datasets.
//!
//! Runs 5 independent populations ("niches"), each exposed to a different
//! data mix:
//!   - mnist:   100/0/0/0
//!   - fashion: 0/100/0/0
//!   - kmnist:  0/0/100/0
//!   - emnist:  0/0/0/100
//!   - mixed:   25/25/25/25
//!
//! No migration between niches. Each starts with the same seed-128 patch
//! population, evolves independently, and is cross-evaluated on all 4
//! test sets at the end.
//!
//! Group B's strongest cross-task finding was that KMNIST inverts the
//! spatial-vs-distributed locality preference *and* the rectangular
//! wide-preference. C8 tests whether KMNIST's *niche* evolves a visibly
//! different patch geometry than the printed-character niches.
//!
//! Run:
//!   cargo run --release --bin group_c_niches

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;
use synth::population::individual::Individual;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 77;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 128;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 50;
const FITNESS_WINDOW: usize = 1000;
const TOTAL_STEPS: u64 = 300_000;
const BATCH_SIZE: u64 = 100;
const LOG_INTERVAL: u64 = 30_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const SEED: u64 = 0xC801;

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

fn evaluate(
    net: &mut Network,
    test_per_ds: &[(Vec<Vec<f32>>, Vec<u8>)],
) -> (f32, [f32; N_DATASETS]) {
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
    (overall, per_ds)
}

/// Aggregate stats over all patches in a population: index distribution
/// (mean row/col), spread (variance of row/col), and how many patches
/// have any index within a 5-pixel border of the image edge (rough
/// "patches in the corners" metric).
fn patch_geometry_stats(pop: &Population) -> (f32, f32, f32, f32, f32) {
    let mut row_sum = 0.0f64;
    let mut col_sum = 0.0f64;
    let mut row_sq = 0.0f64;
    let mut col_sq = 0.0f64;
    let mut n = 0usize;
    let mut edge_count = 0usize;
    let mut total_patches = 0usize;
    for ind in &pop.individuals {
        for node in &ind.genome.nodes {
            if let Some(p) = &node.patch {
                total_patches += 1;
                let mut has_edge_pixel = false;
                for &idx in &p.indices {
                    let row = (idx / IMG_WIDTH) as f64;
                    let col = (idx % IMG_WIDTH) as f64;
                    row_sum += row;
                    col_sum += col;
                    row_sq += row * row;
                    col_sq += col * col;
                    n += 1;
                    if row < 5.0 || row > 22.0 || col < 5.0 || col > 22.0 {
                        has_edge_pixel = true;
                    }
                }
                if has_edge_pixel {
                    edge_count += 1;
                }
            }
        }
    }
    let nf = n as f64;
    let row_mean = (row_sum / nf) as f32;
    let col_mean = (col_sum / nf) as f32;
    let row_std = ((row_sq / nf - (row_sum / nf).powi(2)).max(0.0).sqrt()) as f32;
    let col_std = ((col_sq / nf - (col_sum / nf).powi(2)).max(0.0).sqrt()) as f32;
    let edge_frac = if total_patches > 0 {
        edge_count as f32 / total_patches as f32
    } else {
        0.0
    };
    (row_mean, col_mean, row_std, col_std, edge_frac)
}

fn train_one_niche(
    name: &str,
    ratios: Vec<f32>,
    train_datasets: Arc<Vec<Dataset>>,
    test_per_ds: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) {
    println!("\n=== niche: {} (ratios {:?}) ===", name, ratios);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let population = build_population(POP_SIZE, N_SEED_PATCHES, &mut tracker, &mut rng);

    let label_offsets = LABEL_OFFSETS.iter().copied().collect();
    let stream = DataStream::new(Arc::clone(&train_datasets), ratios, label_offsets);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(population, stream, name.into(), niche_rng);

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = POP_SIZE;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = 0.0; // disable add (C4-C7: ineffective)
    evolution.mutation.mutate_patch_indices_prob = 0.30; // keep index evolution
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let mut step = 0u64;
    while step < TOTAL_STEPS {
        let lr = lr_at(LR_START, LR_END, step, TOTAL_STEPS);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;
        if step % LOG_INTERVAL == 0 {
            let (r_mu, c_mu, r_sd, c_sd, ef) = patch_geometry_stats(&niche.population);
            println!(
                "  [{}] step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4} | patch_row={:.2}±{:.2} patch_col={:.2}±{:.2} edge_frac={:.3}",
                name,
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
                r_mu,
                r_sd,
                c_mu,
                c_sd,
                ef,
            );
        }
        if step % EVOLVE_INTERVAL == 0 && step < TOTAL_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    println!("  [{}] === cross-eval ===", name);
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });
    for &idx in indices.iter().take(3) {
        let ind = &mut niche.population.individuals[idx];
        let (overall, per_ds) = evaluate(&mut ind.network, test_per_ds);
        println!(
            "  [{}] id={:>5} fit={:.4}  test={:.4}  m={:.4} f={:.4} k={:.4} e={:.4}  conn={}",
            name,
            ind.id,
            ind.fitness_score(),
            overall,
            per_ds[0],
            per_ds[1],
            per_ds[2],
            per_ds[3],
            ind.network.connection_count,
        );
    }

    let (r_mu, c_mu, r_sd, c_sd, ef) = patch_geometry_stats(&niche.population);
    println!(
        "  [{}] final geom: row_mean={:.2} col_mean={:.2} row_std={:.2} col_std={:.2} edge_frac={:.3}",
        name, r_mu, c_mu, r_sd, c_sd, ef,
    );
}

fn main() {
    println!("=== Group C / C8: ecological speciation ===");
    println!(
        "POP={} STEPS_PER_NICHE={} SEED_PATCHES={} PATCH_SIDE={}",
        POP_SIZE, TOTAL_STEPS, N_SEED_PATCHES, PATCH_SIDE
    );

    println!("\nLoading datasets...");
    let mut parts: Vec<DatasetParts> = Vec::with_capacity(N_DATASETS);
    for &kind in DATASET_KINDS {
        let p = load_parts(kind, TRAIN_FRACTION).expect("load");
        println!(
            "  {:<8} train={}  test={}",
            kind.short_name(),
            p.train_images.len(),
            p.test_images.len(),
        );
        parts.push(p);
    }

    let train_datasets: Vec<Dataset> = parts
        .iter()
        .map(|p| Dataset {
            images: p.train_images.clone(),
            labels: p.train_labels.clone(),
        })
        .collect();
    let train_datasets_arc = Arc::new(train_datasets);
    let test_per_ds: Vec<(Vec<Vec<f32>>, Vec<u8>)> = parts
        .into_iter()
        .map(|p| (p.test_images, p.test_labels))
        .collect();

    let niches: &[(&str, Vec<f32>)] = &[
        ("mnist", vec![1.0, 0.0, 0.0, 0.0]),
        ("fashion", vec![0.0, 1.0, 0.0, 0.0]),
        ("kmnist", vec![0.0, 0.0, 1.0, 0.0]),
        ("emnist", vec![0.0, 0.0, 0.0, 1.0]),
        ("mixed", vec![0.25, 0.25, 0.25, 0.25]),
    ];

    let mut seed = SEED;
    for (name, ratios) in niches {
        train_one_niche(
            name,
            ratios.clone(),
            Arc::clone(&train_datasets_arc),
            &test_per_ds,
            seed,
        );
        seed = seed.wrapping_add(17);
    }
}
