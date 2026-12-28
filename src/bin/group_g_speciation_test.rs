//! Group G / G1: Speciation null test — does mix-pressure cause speciation per se?
//!
//! The foundational question that every prior stream danced around. Across
//! Groups A-E we've observed niches with different data distributions
//! producing different architectures, but we've never controlled for the
//! null hypothesis: *5 isolated populations training on the same data also
//! drift apart over time*. Without that control, we can't say whether the
//! observed inter-niche divergence is *task-driven* speciation or just
//! amplified random drift in independent populations.
//!
//! Two conditions, both running 5 MNIST+Fashion niches with the same seed
//! population, same warm-start patches, same evolution config, same total
//! training budget:
//!
//!   A (varied):   mix ratios [100/0, 75/25, 50/50, 25/75, 0/100]
//!   B (uniform):  all 5 niches at 50/50, otherwise identical
//!
//! After training, measure cross-niche standard deviation in:
//!   - Test accuracy on MNIST (best individual per niche)
//!   - Test accuracy on Fashion (best individual per niche)
//!   - Patch edge_frac (geometry — fraction of patches with any edge-pixel index)
//!   - Avg connection count
//!   - Avg patch count (post-warm-start growth)
//!
//! For each metric, compute the variance ratio σ_A / σ_B. Values >> 1 indicate
//! mix-pressure drives speciation beyond drift; values ≈ 1 indicate the
//! apparent speciation is mostly drift.
//!
//! Run:
//!   cargo run --release --bin group_g_speciation_test
//!   NO_EVOLUTION=1 cargo run --release --bin group_g_speciation_test  # control: SGD only

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit, late_cycle_breaks, sanitize_stats};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::{Niche, clone_population};
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 20; // 10 MNIST + 10 Fashion
const FASHION_LABEL_OFFSET: usize = 10;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 30;
const NICHE_STEPS: u64 = 150_000;
const BATCH_SIZE: u64 = 100;
const EVOLVE_INTERVAL: u64 = 10_000;
const LOG_INTERVAL: u64 = 50_000;
const LR_START: f32 = 0.01;
const LR_END: f32 = 0.001;
const FITNESS_WINDOW: usize = 1000;

const SEED: u64 = 0x61;

fn lr_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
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
        // num_datasets = 2 for MNIST/Fashion
        individuals.push(Individual::from_genome(genome, i as u32, FITNESS_WINDOW, 2));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

/// Aggregate patch geometry stats over a population. Returns (row_mean, col_mean,
/// row_std, col_std, edge_frac) where edge_frac = fraction of patches with any
/// pixel index within 5 pixels of the image edge (a rough "spatially focused" metric:
/// LOW edge_frac → patches concentrated in the center; HIGH edge_frac → random-spread).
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
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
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

#[derive(Clone)]
struct NicheResult {
    name: String,
    ratios: Vec<f32>,
    mnist_acc_best: f32,
    fashion_acc_best: f32,
    avg_connections: f32,
    avg_patches: f32,
    best_patches: usize,
    best_connections: usize,
    edge_frac: f32,
    row_std: f32,
    col_std: f32,
}

fn run_niche_with_ratios(
    name: String,
    ratios: Vec<f32>,
    seed_pop: &Population,
    train_datasets: Arc<Vec<Dataset>>,
    mnist_test: &(Vec<Vec<f32>>, Vec<u8>),
    fashion_test: &(Vec<Vec<f32>>, Vec<u8>),
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    evolution: &EvolutionConfig,
) -> NicheResult {
    println!("\n  --- niche {} (ratios {:?}) ---", name, ratios);

    // Clone seed population so each niche starts with the same individuals
    let mut next_id = seed_pop.next_individual_id;
    let pop = clone_population(seed_pop, FITNESS_WINDOW, 2, &mut next_id);

    let label_offsets = vec![0, FASHION_LABEL_OFFSET];
    let stream = DataStream::new(Arc::clone(&train_datasets), ratios.clone(), label_offsets);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, stream, name.clone(), niche_rng);

    let mut step = 0u64;
    let mut next_log = LOG_INTERVAL;
    while step < NICHE_STEPS {
        let lr = lr_at(LR_START, LR_END, step, NICHE_STEPS);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;

        if step % EVOLVE_INTERVAL == 0
            && step < NICHE_STEPS
            && std::env::var_os("NO_EVOLUTION").is_none()
        {
            niche.evolve(tracker, evolution);
        }
        if step >= next_log {
            println!(
                "    step {:>7} gen {:>3} best={:.4} avg={:.4}",
                step,
                niche.population.generation,
                niche.best_fitness(),
                niche.avg_fitness(),
            );
            next_log += LOG_INTERVAL;
        }
    }

    // Final evaluation: best individual on MNIST and Fashion
    let best_idx = niche
        .population
        .individuals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
        .map(|(i, _)| i)
        .unwrap();

    let mnist_acc =
        niche.population.individuals[best_idx].evaluate(&mnist_test.0, &mnist_test.1, 0);
    let fashion_acc = niche.population.individuals[best_idx].evaluate(
        &fashion_test.0,
        &fashion_test.1,
        FASHION_LABEL_OFFSET,
    );
    let best_conns = niche.population.individuals[best_idx]
        .network
        .connection_count;
    let best_patches = niche.population.individuals[best_idx]
        .genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .count();

    let avg_conns = niche.avg_connections();
    let avg_patches = niche
        .population
        .individuals
        .iter()
        .map(|ind| {
            ind.genome
                .nodes
                .iter()
                .filter(|n| n.patch.is_some())
                .count()
        })
        .sum::<usize>() as f32
        / niche.population.individuals.len() as f32;

    let (_row_mean, _col_mean, row_std, col_std, edge_frac) =
        patch_geometry_stats(&niche.population);

    println!(
        "    > best: mnist={:.4} fashion={:.4} conn={} patches={} edge_frac={:.3}",
        mnist_acc, fashion_acc, best_conns, best_patches, edge_frac,
    );

    NicheResult {
        name,
        ratios,
        mnist_acc_best: mnist_acc,
        fashion_acc_best: fashion_acc,
        avg_connections: avg_conns,
        avg_patches,
        best_patches,
        best_connections: best_conns,
        edge_frac,
        row_std,
        col_std,
    }
}

fn run_condition(
    label: &str,
    niche_specs: Vec<(String, Vec<f32>)>,
    seed_pop: &Population,
    train_datasets: Arc<Vec<Dataset>>,
    mnist_test: &(Vec<Vec<f32>>, Vec<u8>),
    fashion_test: &(Vec<Vec<f32>>, Vec<u8>),
    seed: u64,
) -> Vec<NicheResult> {
    println!(
        "\n========== Condition {}: {} niches ==========",
        label,
        niche_specs.len()
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);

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

    let mut results = Vec::with_capacity(niche_specs.len());
    for (name, ratios) in niche_specs {
        let r = run_niche_with_ratios(
            name,
            ratios,
            seed_pop,
            Arc::clone(&train_datasets),
            mnist_test,
            fashion_test,
            &mut tracker,
            &mut rng,
            &evolution,
        );
        results.push(r);
    }
    results
}

fn stddev<I: Iterator<Item = f32>>(values: I) -> f32 {
    let v: Vec<f32> = values.collect();
    if v.len() < 2 {
        return 0.0;
    }
    let mean: f32 = v.iter().sum::<f32>() / v.len() as f32;
    let var: f32 = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
    var.sqrt()
}

fn summarize_condition(label: &str, results: &[NicheResult]) {
    println!("\n--- Condition {} summary ---", label);
    println!(
        "{:<10}{:<12}{:<12}{:<10}{:<10}{:<8}{:<8}{:<10}",
        "niche", "mnist", "fashion", "conn", "patches", "edge", "row_std", "col_std"
    );
    for r in results {
        println!(
            "{:<10}{:<12.4}{:<12.4}{:<10.0}{:<10.1}{:<8.3}{:<8.2}{:<10.2}",
            r.name,
            r.mnist_acc_best,
            r.fashion_acc_best,
            r.avg_connections,
            r.avg_patches,
            r.edge_frac,
            r.row_std,
            r.col_std,
        );
    }

    let mnist_std = stddev(results.iter().map(|r| r.mnist_acc_best));
    let fashion_std = stddev(results.iter().map(|r| r.fashion_acc_best));
    let conn_std = stddev(results.iter().map(|r| r.avg_connections));
    let patches_std = stddev(results.iter().map(|r| r.avg_patches));
    let edge_std = stddev(results.iter().map(|r| r.edge_frac));
    let rowstd_std = stddev(results.iter().map(|r| r.row_std));

    println!(
        "  cross-niche std: mnist={:.4} fashion={:.4} conn={:.1} patches={:.2} edge={:.4} row_std={:.3}",
        mnist_std, fashion_std, conn_std, patches_std, edge_std, rowstd_std,
    );
}

fn main() {
    println!("=== Group G / G1: Speciation null test ===");
    println!(
        "POP_SIZE={} N_SEED_PATCHES={} NICHE_STEPS={} (× 5 niches × 2 conditions)",
        POP_SIZE, N_SEED_PATCHES, NICHE_STEPS,
    );

    println!("\nLoading MNIST + Fashion...");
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

    fn split_train_test(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let train_n = (n as f32 * TRAIN_FRACTION) as usize;
        let (train_imgs, test_imgs): (Vec<_>, Vec<_>) = imgs
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let train_imgs: Vec<Vec<f32>> = train_imgs.into_iter().map(|(_, v)| v).collect();
        let test_imgs: Vec<Vec<f32>> = test_imgs.into_iter().map(|(_, v)| v).collect();
        let (train_lbls, test_lbls): (Vec<_>, Vec<_>) = lbls
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let train_lbls: Vec<u8> = train_lbls.into_iter().map(|(_, v)| v).collect();
        let test_lbls: Vec<u8> = test_lbls.into_iter().map(|(_, v)| v).collect();
        (train_imgs, train_lbls, test_imgs, test_lbls)
    }
    let (mnist_train_imgs, mnist_train_lbls, mnist_test_imgs, mnist_test_lbls) =
        split_train_test(mnist_imgs, mnist_lbls);
    let (fashion_train_imgs, fashion_train_lbls, fashion_test_imgs, fashion_test_lbls) =
        split_train_test(fashion_imgs, fashion_lbls);
    println!(
        "  train: mnist={} fashion={} | test: mnist={} fashion={}",
        mnist_train_imgs.len(),
        fashion_train_imgs.len(),
        mnist_test_imgs.len(),
        fashion_test_imgs.len(),
    );

    let train_datasets = Arc::new(vec![
        Dataset {
            images: mnist_train_imgs,
            labels: mnist_train_lbls,
        },
        Dataset {
            images: fashion_train_imgs,
            labels: fashion_train_lbls,
        },
    ]);
    let mnist_test = (mnist_test_imgs, mnist_test_lbls);
    let fashion_test = (fashion_test_imgs, fashion_test_lbls);

    // Build the shared seed population (same individuals used by both conditions
    // via clone_population to ensure starting state is identical).
    let mut seed_rng = StdRng::seed_from_u64(SEED);
    let mut seed_tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let seed_pop = build_population(POP_SIZE, &mut seed_tracker, &mut seed_rng);
    println!(
        "\nShared seed population: {} individuals",
        seed_pop.individuals.len()
    );

    // Per-niche DataStreams sample uniformly at random from each dataset, so no
    // upstream shuffle is needed — the streams give identical sampling regardless
    // of input order.

    // Condition A: varied mix ratios
    let varied_specs = vec![
        ("100/0".to_string(), vec![1.0, 0.0]),
        ("75/25".to_string(), vec![0.75, 0.25]),
        ("50/50".to_string(), vec![0.5, 0.5]),
        ("25/75".to_string(), vec![0.25, 0.75]),
        ("0/100".to_string(), vec![0.0, 1.0]),
    ];

    // Condition B: uniform 50/50 across all 5 niches
    let uniform_specs: Vec<(String, Vec<f32>)> = (0..5)
        .map(|i| (format!("u50/50-{}", i), vec![0.5, 0.5]))
        .collect();

    let varied_results = run_condition(
        "A (varied mix)",
        varied_specs,
        &seed_pop,
        Arc::clone(&train_datasets),
        &mnist_test,
        &fashion_test,
        SEED + 100,
    );
    let uniform_results = run_condition(
        "B (uniform 50/50 control)",
        uniform_specs,
        &seed_pop,
        Arc::clone(&train_datasets),
        &mnist_test,
        &fashion_test,
        SEED + 200,
    );

    summarize_condition("A (varied)", &varied_results);
    summarize_condition("B (uniform 50/50)", &uniform_results);

    // Variance-ratio table
    println!("\n=== VARIANCE RATIO TABLE (σ_A / σ_B) ===");
    let stds_a = (
        stddev(varied_results.iter().map(|r| r.mnist_acc_best)),
        stddev(varied_results.iter().map(|r| r.fashion_acc_best)),
        stddev(varied_results.iter().map(|r| r.avg_connections)),
        stddev(varied_results.iter().map(|r| r.avg_patches)),
        stddev(varied_results.iter().map(|r| r.edge_frac)),
        stddev(varied_results.iter().map(|r| r.row_std)),
    );
    let stds_b = (
        stddev(uniform_results.iter().map(|r| r.mnist_acc_best)),
        stddev(uniform_results.iter().map(|r| r.fashion_acc_best)),
        stddev(uniform_results.iter().map(|r| r.avg_connections)),
        stddev(uniform_results.iter().map(|r| r.avg_patches)),
        stddev(uniform_results.iter().map(|r| r.edge_frac)),
        stddev(uniform_results.iter().map(|r| r.row_std)),
    );
    let safe_ratio = |a: f32, b: f32| if b > 1e-9 { a / b } else { f32::INFINITY };
    println!(
        "{:<15}{:<12}{:<12}{:<12}",
        "metric", "σ_A", "σ_B", "σ_A/σ_B"
    );
    println!(
        "{:<15}{:<12.4}{:<12.4}{:<12.2}",
        "mnist_acc",
        stds_a.0,
        stds_b.0,
        safe_ratio(stds_a.0, stds_b.0)
    );
    println!(
        "{:<15}{:<12.4}{:<12.4}{:<12.2}",
        "fashion_acc",
        stds_a.1,
        stds_b.1,
        safe_ratio(stds_a.1, stds_b.1)
    );
    println!(
        "{:<15}{:<12.2}{:<12.2}{:<12.2}",
        "avg_connections",
        stds_a.2,
        stds_b.2,
        safe_ratio(stds_a.2, stds_b.2)
    );
    println!(
        "{:<15}{:<12.3}{:<12.3}{:<12.2}",
        "avg_patches",
        stds_a.3,
        stds_b.3,
        safe_ratio(stds_a.3, stds_b.3)
    );
    println!(
        "{:<15}{:<12.4}{:<12.4}{:<12.2}",
        "edge_frac",
        stds_a.4,
        stds_b.4,
        safe_ratio(stds_a.4, stds_b.4)
    );
    println!(
        "{:<15}{:<12.4}{:<12.4}{:<12.2}",
        "row_std",
        stds_a.5,
        stds_b.5,
        safe_ratio(stds_a.5, stds_b.5)
    );

    println!("\nInterpretation:");
    println!(
        "  σ_A/σ_B >> 1 → mix-pressure drives speciation in that metric beyond isolated drift."
    );
    println!(
        "  σ_A/σ_B ≈ 1   → the metric's apparent divergence is mostly drift, not task-driven."
    );

    let (dangling, cycle_breaks) = sanitize_stats();
    let late = late_cycle_breaks();
    println!(
        "\nsanitize stats: dangling_drops={} cycle_breaks={} late={}",
        dangling, cycle_breaks, late
    );
}
