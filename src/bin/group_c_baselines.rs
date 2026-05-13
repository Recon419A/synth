//! Group C, Experiment C1: dense MLP baselines on the 4-way joint task.
//!
//! Loads MNIST, Fashion-MNIST, KMNIST, and EMNIST-balanced as one big
//! 77-class classification problem (disjoint label spaces, 10+10+10+47).
//! Trains a fixed-architecture seeded MLP via the existing
//! Genome+Network machinery and reports overall + per-dataset test
//! accuracy.
//!
//! Purpose: establish the floor that Group C's typed-species NEAT
//! integration must beat. No evolution here — single network per
//! (arch, seed), straight SGD.
//!
//! Run:
//!   cargo run --release --bin group_c_baselines

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use synth::data::mixed::{DatasetKind, DatasetSplit};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;

const N_CLASSES: usize = 77; // 10 + 10 + 10 + 47
const INPUT_COUNT: u32 = 784;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;
const EPOCHS: usize = 3;
const LR_START: f32 = 0.01;
const LR_END: f32 = 0.001;
const HIDDEN_INPUT_FRACTION: f32 = 1.0;
const SEEDS: &[u64] = &[0xC1, 0xC2, 0xC3];

// (label, hidden layers)
const ARCHS: &[(&str, &[u32])] = &[
    ("[64]", &[64]),
    ("[128]", &[128]),
    ("[128, 64]", &[128, 64]),
];

/// Boundaries between dataset chunks in the combined label space.
/// `class_bounds[i]` is the first class index for dataset i.
/// Used to recover per-dataset accuracy from the joint test set.
const CLASS_BOUNDS: &[u32] = &[0, 10, 20, 30, 77];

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

fn lr_at(start: f32, end: f32, step: usize, total: usize) -> f32 {
    let t = (step as f32 / total.max(1) as f32).min(1.0);
    start + (end - start) * t
}

struct ArchResult {
    arch: String,
    seeds: Vec<SeedResult>,
}

struct SeedResult {
    seed: u64,
    test_overall: f32,
    test_per_dataset: [f32; 4],
    connections: usize,
}

fn evaluate(
    net: &mut Network,
    images: &[Vec<f32>],
    labels: &[u32],
) -> (f32, [f32; 4], [usize; 4]) {
    let mut correct_by_ds = [0usize; 4];
    let mut total_by_ds = [0usize; 4];
    for (img, &lbl) in images.iter().zip(labels.iter()) {
        let probs = net.forward(img);
        let pred = argmax(probs) as u32;
        let ds = dataset_of_class(lbl);
        total_by_ds[ds] += 1;
        if pred == lbl {
            correct_by_ds[ds] += 1;
        }
    }
    let total: usize = total_by_ds.iter().sum();
    let correct_total: usize = correct_by_ds.iter().sum();
    let overall = if total > 0 { correct_total as f32 / total as f32 } else { 0.0 };
    let mut per_ds = [0.0f32; 4];
    for i in 0..4 {
        per_ds[i] = if total_by_ds[i] > 0 {
            correct_by_ds[i] as f32 / total_by_ds[i] as f32
        } else {
            0.0
        };
    }
    (overall, per_ds, total_by_ds)
}

fn dataset_of_class(class: u32) -> usize {
    for i in 0..4 {
        if class < CLASS_BOUNDS[i + 1] {
            return i;
        }
    }
    3
}

fn train_one(
    arch: &[u32],
    seed: u64,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u32],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u32],
) -> SeedResult {
    let mut rng = StdRng::seed_from_u64(seed);

    // Total hidden node IDs we'll reserve so the tracker doesn't collide
    let total_hidden: u32 = arch.iter().sum();
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + total_hidden + N_CLASSES as u32);

    let genome = Genome::new_seeded(
        INPUT_COUNT,
        N_CLASSES as u32,
        arch,
        HIDDEN_INPUT_FRACTION,
        1.0,
        &mut tracker,
        &mut rng,
    );
    let mut net = Network::from_genome(&genome);
    let connections = net.connection_count;

    let total_steps = train_imgs.len() * EPOCHS;
    let mut step = 0usize;
    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    for epoch in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let lr = lr_at(LR_START, LR_END, step, total_steps);
            net.forward(&train_imgs[i]);
            net.backward(train_lbls[i] as usize, lr);
            step += 1;
        }
        let (overall, per_ds, _) = evaluate(&mut net, test_imgs, test_lbls);
        println!(
            "    seed={:#x} arch={:?} epoch={}/{}  test={:.4}  m={:.4} f={:.4} k={:.4} e={:.4}",
            seed,
            arch,
            epoch + 1,
            EPOCHS,
            overall,
            per_ds[0],
            per_ds[1],
            per_ds[2],
            per_ds[3],
        );
    }

    let (overall, per_ds, _) = evaluate(&mut net, test_imgs, test_lbls);
    SeedResult {
        seed,
        test_overall: overall,
        test_per_dataset: per_ds,
        connections,
    }
}

fn mean_std(xs: &[f32]) -> (f32, f32) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean: f32 = xs.iter().sum::<f32>() / n as f32;
    let var: f32 = if n < 2 {
        0.0
    } else {
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (n - 1) as f32
    };
    (mean, var.sqrt())
}

fn main() {
    println!("=== Group C / C1: 4-way joint MLP baselines ===");
    println!(
        "Datasets: MNIST + Fashion + KMNIST + EMNIST-balanced ({} classes)",
        N_CLASSES,
    );
    println!(
        "train_fraction={:.3}  epochs={}  lr={:.4}→{:.4}",
        TRAIN_FRACTION, EPOCHS, LR_START, LR_END,
    );

    println!("\nLoading datasets...");
    let split = DatasetSplit::load(
        &[
            DatasetKind::Mnist,
            DatasetKind::FashionMnist,
            DatasetKind::Kmnist,
            DatasetKind::EmnistBalanced,
        ],
        TRAIN_FRACTION,
    )
    .expect("failed to load datasets");
    assert_eq!(split.n_classes, N_CLASSES);
    println!(
        "  train: {} examples   test: {} examples",
        split.train_images.len(),
        split.test_images.len(),
    );
    let mut test_by_ds = [0usize; 4];
    for &l in &split.test_labels {
        test_by_ds[dataset_of_class(l)] += 1;
    }
    println!(
        "  test breakdown: mnist={}  fashion={}  kmnist={}  emnist={}",
        test_by_ds[0], test_by_ds[1], test_by_ds[2], test_by_ds[3],
    );

    let mut all_results: Vec<ArchResult> = Vec::new();
    for &(label, arch) in ARCHS {
        println!("\n--- arch {} ---", label);
        let mut seeds = Vec::new();
        for &seed in SEEDS {
            let r = train_one(
                arch,
                seed,
                &split.train_images,
                &split.train_labels,
                &split.test_images,
                &split.test_labels,
            );
            println!(
                "  seed={:#x}  test={:.4}  m={:.4} f={:.4} k={:.4} e={:.4}  conn={}",
                r.seed,
                r.test_overall,
                r.test_per_dataset[0],
                r.test_per_dataset[1],
                r.test_per_dataset[2],
                r.test_per_dataset[3],
                r.connections,
            );
            seeds.push(r);
        }
        all_results.push(ArchResult {
            arch: label.to_string(),
            seeds,
        });
    }

    println!("\n=== Summary (mean ± std over {} seeds) ===", SEEDS.len());
    println!(
        "{:>14}  {:>11}  {:>11}  {:>11}  {:>11}  {:>11}",
        "arch", "overall", "mnist", "fashion", "kmnist", "emnist",
    );
    for r in &all_results {
        let overall: Vec<f32> = r.seeds.iter().map(|s| s.test_overall).collect();
        let mnist: Vec<f32> = r.seeds.iter().map(|s| s.test_per_dataset[0]).collect();
        let fashion: Vec<f32> = r.seeds.iter().map(|s| s.test_per_dataset[1]).collect();
        let kmnist: Vec<f32> = r.seeds.iter().map(|s| s.test_per_dataset[2]).collect();
        let emnist: Vec<f32> = r.seeds.iter().map(|s| s.test_per_dataset[3]).collect();
        let (om, os) = mean_std(&overall);
        let (mm, ms) = mean_std(&mnist);
        let (fm, fs) = mean_std(&fashion);
        let (km, ks) = mean_std(&kmnist);
        let (em, es) = mean_std(&emnist);
        println!(
            "{:>14}  {:>5.3}±{:.3}  {:>5.3}±{:.3}  {:>5.3}±{:.3}  {:>5.3}±{:.3}  {:>5.3}±{:.3}",
            r.arch,
            om, os, mm, ms, fm, fs, km, ks, em, es,
        );
    }
}
