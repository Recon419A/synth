//! Group C / D1: per-patch introspection on the 5-niche setup.
//!
//! Reruns the C8 niches and at the end, for the top individual of each
//! niche, dumps:
//!   1. A PGM mosaic showing every patch as a 28x28 weight map.
//!   2. A PGM "pixel coverage" heatmap — how often each of the 784 input
//!      pixels is referenced across the niche's best individual's patches.
//!      This is the *spatial signature* of the niche.
//!
//! Files land in notes/group_c/runs/d1/<niche>_{patches,coverage}.pgm.
//!
//! Hypothesis: MNIST's niche should look like stroke/edge detectors
//! (small concentrated patches, coverage clustered in central rows/cols);
//! KMNIST's should look more arbitrary / spatially scattered.
//!
//! Run:
//!   cargo run --release --bin group_c_introspect

use std::fs::{File, create_dir_all};
use std::io::Write;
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
const IMG_W: usize = 28;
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
const SEED: u64 = 0xD101;

const DATASET_KINDS: &[DatasetKind] = &[
    DatasetKind::Mnist,
    DatasetKind::FashionMnist,
    DatasetKind::Kmnist,
    DatasetKind::EmnistBalanced,
];
const LABEL_OFFSETS: &[usize] = &[0, 10, 20, 30];
const N_DATASETS: usize = 4;

const VIZ_DIR: &str = "notes/group_c/runs/d1";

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

/// Write a PGM (grayscale) file with the given byte buffer.
fn write_pgm(path: &str, width: usize, height: usize, bytes: &[u8]) -> std::io::Result<()> {
    assert_eq!(bytes.len(), width * height);
    let mut f = File::create(path)?;
    writeln!(f, "P5")?;
    writeln!(f, "{} {}", width, height)?;
    writeln!(f, "255")?;
    f.write_all(bytes)?;
    Ok(())
}

/// For a single individual's patches, build a mosaic PGM where each cell
/// is a 28x28 weight map for one patch. In-patch pixels are colored by
/// signed weight; out-of-patch pixels are dark gray (background 32).
fn dump_patch_mosaic(ind: &Individual, path: &str) -> std::io::Result<()> {
    let patches: Vec<_> = ind
        .genome
        .nodes
        .iter()
        .filter_map(|n| n.patch.as_ref())
        .collect();
    let n = patches.len();
    if n == 0 {
        return Ok(());
    }

    // Square-ish grid, e.g. for n=128 → 16 cols × 8 rows.
    let cols = (n as f32).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);
    let cell = IMG_W; // 28
    let pad = 1;
    let width = cols * cell + (cols + 1) * pad;
    let height = rows * cell + (rows + 1) * pad;

    let mut img = vec![16u8; width * height]; // dark margin
    for (pi, p) in patches.iter().enumerate() {
        let cr = pi / cols;
        let cc = pi % cols;
        let cell_top = pad + cr * (cell + pad);
        let cell_left = pad + cc * (cell + pad);

        // Background (out of patch) = mid-dark
        for r in 0..cell {
            for c in 0..cell {
                img[(cell_top + r) * width + (cell_left + c)] = 64;
            }
        }

        // Determine max absolute weight for this patch (for normalization).
        let max_abs = p
            .weights
            .iter()
            .map(|w| w.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);

        // Paint each indexed pixel with a signed brightness.
        for (k, &idx) in p.indices.iter().enumerate() {
            let w = p.weights[k] / max_abs; // in [-1, 1]
            // Map to grayscale: 128 + 127 * w → 1..255
            let gray = (128.0 + 127.0 * w).clamp(0.0, 255.0) as u8;
            let r = (idx as usize) / IMG_W;
            let c = (idx as usize) % IMG_W;
            if r < cell && c < cell {
                img[(cell_top + r) * width + (cell_left + c)] = gray;
            }
        }
    }
    write_pgm(path, width, height, &img)
}

/// Pixel coverage heatmap: how often each of the 784 input pixels is referenced
/// across this individual's patches. Output is a 28x28 PGM where brightness ∝
/// reference count.
fn dump_coverage_heatmap(ind: &Individual, path: &str) -> std::io::Result<()> {
    let mut counts = [0u32; (IMG_W * IMG_W)];
    for node in &ind.genome.nodes {
        if let Some(p) = &node.patch {
            for &idx in &p.indices {
                counts[idx as usize] += 1;
            }
        }
    }
    let max = counts.iter().copied().max().unwrap_or(1).max(1);
    let mut img = vec![0u8; IMG_W * IMG_W];
    for i in 0..IMG_W * IMG_W {
        img[i] = ((counts[i] as f64 / max as f64) * 255.0) as u8;
    }
    write_pgm(path, IMG_W, IMG_W, &img)
}

/// Aggregate coverage across the *full population*, not just the best.
fn dump_population_coverage_heatmap(pop: &Population, path: &str) -> std::io::Result<()> {
    let mut counts = [0u32; (IMG_W * IMG_W)];
    for ind in &pop.individuals {
        for node in &ind.genome.nodes {
            if let Some(p) = &node.patch {
                for &idx in &p.indices {
                    counts[idx as usize] += 1;
                }
            }
        }
    }
    let max = counts.iter().copied().max().unwrap_or(1).max(1);
    let mut img = vec![0u8; IMG_W * IMG_W];
    for i in 0..IMG_W * IMG_W {
        img[i] = ((counts[i] as f64 / max as f64) * 255.0) as u8;
    }
    write_pgm(path, IMG_W, IMG_W, &img)
}

fn train_one_niche(
    name: &str,
    ratios: Vec<f32>,
    train_datasets: Arc<Vec<Dataset>>,
    test_per_ds: &[(Vec<Vec<f32>>, Vec<u8>)],
    seed: u64,
) -> std::io::Result<()> {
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
    evolution.mutation.add_patch_prob = 0.0;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let mut step = 0u64;
    while step < TOTAL_STEPS {
        let lr = lr_at(LR_START, LR_END, step, TOTAL_STEPS);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;
        if step % LOG_INTERVAL == 0 {
            println!(
                "  [{}] step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4}",
                name,
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
            );
        }
        if step % EVOLVE_INTERVAL == 0 && step < TOTAL_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    // Write trained weights from networks back into genomes so the viz reflects
    // SGD-trained patches, not the initial random weights left on the genome.
    for ind in &mut niche.population.individuals {
        ind.network.write_weights_to_genome(&mut ind.genome);
    }

    // Pick top individual by fitness.
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });
    let top_idx = indices[0];
    let (overall, per_ds) = {
        let ind = &mut niche.population.individuals[top_idx];
        evaluate(&mut ind.network, test_per_ds)
    };
    let ind = &niche.population.individuals[top_idx];
    println!(
        "  [{}] top id={} fit={:.4} test={:.4} m={:.4} f={:.4} k={:.4} e={:.4}",
        name,
        ind.id,
        ind.fitness_score(),
        overall,
        per_ds[0],
        per_ds[1],
        per_ds[2],
        per_ds[3],
    );

    let mosaic_path = format!("{}/{}_patches.pgm", VIZ_DIR, name);
    let cov_path = format!("{}/{}_coverage.pgm", VIZ_DIR, name);
    let popcov_path = format!("{}/{}_popcoverage.pgm", VIZ_DIR, name);
    dump_patch_mosaic(ind, &mosaic_path)?;
    dump_coverage_heatmap(ind, &cov_path)?;
    dump_population_coverage_heatmap(&niche.population, &popcov_path)?;
    println!(
        "  [{}] wrote {}, {}, {}",
        name, mosaic_path, cov_path, popcov_path,
    );
    Ok(())
}

fn main() -> std::io::Result<()> {
    println!("=== Group C / D1: per-patch introspection ===");
    create_dir_all(VIZ_DIR)?;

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
        )?;
        seed = seed.wrapping_add(17);
    }
    Ok(())
}
