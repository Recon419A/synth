//! Group E / E3: warm-start split-ratio ablation.
//!
//! E1 showed warm-start lets macro-mutants survive selection in 4/5 niches
//! but accuracy stayed flat. The hypothesized cause: the 0.5/0.5 Net2Net
//! split halves each lineage's downstream contribution at insertion, and
//! repaying that halving tax takes more training time than the 300K window
//! allows. Two ways to test this: (1) E2 — same setup with 3× more steps;
//! (2) E3 — keep the 300K budget, *reduce* the halving tax by giving the
//! parent more weight at insertion. At `warm_parent_ratio=1.0` the new
//! patch is effectively cold (weight 0) again, so the sweep traces a path
//! from pure Net2Net (0.5) toward cold (1.0).
//!
//! Setup: sweep `warm_parent_ratio ∈ {0.5, 0.7, 0.9}` over the two niches
//! where E1 showed the clearest patch-count growth: KMNIST (top *and*
//! rank-2 at 132) and Fashion (rank-2 at 136). 300K steps each. 6 total
//! runs ≈ 36 minutes on M4.
//!
//! Predict (under "halving tax" hypothesis): 0.7 outperforms 0.5 because
//! the parent is less perturbed; 0.9 may underperform because the child
//! starts too weak to differentiate.
//!
//! Run:
//!   cargo run --release --bin group_e_warm_split_ratio

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::crossover::dangling_prune_count;
use synth::genome::genome::{Genome, PatchInit, late_cycle_breaks, sanitize_stats};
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
const LOG_INTERVAL: u64 = 60_000;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;
const SEED: u64 = 0xE301;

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

fn count_patches(ind: &Individual) -> usize {
    ind.genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .count()
}

fn evaluate_one(
    net: &mut Network,
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    label_offset: usize,
) -> f32 {
    let mut correct = 0usize;
    for (img, &lbl) in test_imgs.iter().zip(test_lbls.iter()) {
        let probs = net.forward(img);
        let target = lbl as usize + label_offset;
        if argmax(probs) == target {
            correct += 1;
        }
    }
    correct as f32 / test_imgs.len() as f32
}

fn run_cell(
    niche_name: &str,
    ratios: Vec<f32>,
    parent_ratio: f32,
    train_datasets: Arc<Vec<Dataset>>,
    test: &(Vec<Vec<f32>>, Vec<u8>),
    test_label_offset: usize,
    seed: u64,
) {
    println!(
        "\n=== niche={} warm_parent_ratio={:.2} (child={:.2}) ===",
        niche_name,
        parent_ratio,
        1.0 - parent_ratio
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let population = build_population(POP_SIZE, N_SEED_PATCHES, &mut tracker, &mut rng);

    let label_offsets = LABEL_OFFSETS.iter().copied().collect();
    let stream = DataStream::new(Arc::clone(&train_datasets), ratios, label_offsets);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(population, stream, niche_name.into(), niche_rng);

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
    evolution.mutation.warm_parent_ratio = parent_ratio;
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
            let total_patches: usize = niche.population.individuals.iter().map(count_patches).sum();
            let avg_patches = total_patches as f32 / niche.population.individuals.len() as f32;
            let best_patches = count_patches(niche.best_individual());
            println!(
                "  step {:>7} gen {:>3} lr={:.4} best_fit={:.4} avg_fit={:.4}  best_patches={} avg_patches={:.1}",
                step,
                niche.population.generation,
                lr,
                niche.best_fitness(),
                niche.avg_fitness(),
                best_patches,
                avg_patches,
            );
        }
        if step % EVOLVE_INTERVAL == 0 && step < TOTAL_STEPS {
            niche.evolve(&mut tracker, &evolution);
        }
    }

    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });
    for &idx in indices.iter().take(3) {
        let p = count_patches(&niche.population.individuals[idx]);
        let ind = &mut niche.population.individuals[idx];
        let id = ind.id;
        let fit = ind.fitness_score();
        let acc = evaluate_one(&mut ind.network, &test.0, &test.1, test_label_offset);
        println!(
            "  id={:>5} fit={:.4} test={:.4} patches={} conn={}",
            id, fit, acc, p, ind.network.connection_count,
        );
    }
    let (dangling, cycle_breaks) = sanitize_stats();
    let late = late_cycle_breaks();
    println!(
        "  cumulative sanitize stats: dangling_drops={} cycle_breaks={} late={} (crossover-pruned={})",
        dangling,
        cycle_breaks,
        late,
        dangling_prune_count(),
    );
}

fn main() {
    println!("=== Group E / E3: split-ratio ablation ===");
    println!(
        "POP={} STEPS={} SEED_PATCHES={} ADD_PATCH=0.10 BURST(4)=0.05 WARM=true",
        POP_SIZE, TOTAL_STEPS, N_SEED_PATCHES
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

    // Two niches where E1 showed clearest patch growth.
    let niches: &[(&str, Vec<f32>, usize, usize)] = &[
        // (name, ratios, dataset_idx for test, label_offset for test)
        ("fashion", vec![0.0, 1.0, 0.0, 0.0], 1, LABEL_OFFSETS[1]),
        ("kmnist", vec![0.0, 0.0, 1.0, 0.0], 2, LABEL_OFFSETS[2]),
    ];
    let parent_ratios: &[f32] = &[0.5, 0.7, 0.9];

    let mut seed = SEED;
    for (name, ratios, test_idx, lbl_offset) in niches {
        for &pr in parent_ratios {
            run_cell(
                name,
                ratios.clone(),
                pr,
                Arc::clone(&train_datasets_arc),
                &test_per_ds[*test_idx],
                *lbl_offset,
                seed,
            );
            seed = seed.wrapping_add(17);
        }
    }
}
