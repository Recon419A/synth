//! Group F / F1: Online vs offline (mini-batch) SGD on a fixed architecture.
//!
//! Opens a new research stream. Synth's distinguishing positioning is online
//! per-example SGD + evolutionary topology change. The online-learning claim
//! has never been rigorously ablated against standard offline mini-batch SGD
//! on the same architecture. F1 is the cleanest such ablation: fix the
//! architecture (seeded 784→128→10 MLP, no patches, no evolution), train via
//! both update styles, compare.
//!
//! Conditions:
//!   B=1   (online — current Synth default; same code path as backward())
//!   B=16
//!   B=64
//!   B=256
//!
//! Equal example budget (500K examples ≈ 10 epochs of MNIST), equal per-example
//! LR (apply_accumulated divides by B so each weight update uses the average
//! gradient — this isolates the "averaged update" vs "per-example update"
//! axis from raw learning-rate effects).
//!
//! Each condition runs across 3 seeds for variance.
//!
//! Outputs: test-accuracy curves at 50K-example checkpoints, plus a summary
//! table of (final test acc, examples-to-95%, train-test gap).
//!
//! Run:
//!   cargo run --release --bin group_f_online_offline

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 10;
const HIDDEN_LAYERS: &[u32] = &[128];
const INPUT_FRACTION: f32 = 0.10;
const INTERLAYER_FRACTION: f32 = 1.0;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const EXAMPLES_PER_RUN: u64 = 500_000;
const CHECKPOINT_INTERVAL: u64 = 50_000;
const LR_PER_EXAMPLE: f32 = 0.01;
const N_SEEDS: usize = 3;
const SEED_BASE: u64 = 0xF001;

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

fn evaluate(net: &mut Network, imgs: &[Vec<f32>], lbls: &[u8]) -> f32 {
    let mut correct = 0usize;
    for (img, &lbl) in imgs.iter().zip(lbls.iter()) {
        let probs = net.forward(img);
        if argmax(probs) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / imgs.len() as f32
}

#[derive(Clone)]
struct RunResult {
    batch_size: usize,
    seed: u64,
    checkpoints: Vec<(u64, f32, f32)>, // (examples_seen, test_acc, train_acc_sample)
    final_test: f32,
    final_train_sample: f32,
}

fn train_one(
    batch_size: usize,
    seed: u64,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
) -> RunResult {
    println!("\n--- batch_size={} seed={:#x} ---", batch_size, seed);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let genome = Genome::new_seeded(
        INPUT_COUNT,
        OUTPUT_COUNT,
        HIDDEN_LAYERS,
        INPUT_FRACTION,
        INTERLAYER_FRACTION,
        &mut tracker,
        &mut rng,
    );
    let mut net = Network::from_genome(&genome);
    println!("  connections: {}", net.connections.len());

    let train_n = train_imgs.len();
    let train_sample_n = 5_000usize.min(train_n);

    let mut examples_seen: u64 = 0;
    let mut checkpoints: Vec<(u64, f32, f32)> = Vec::new();

    // Initial accuracy at step 0
    let init_test = evaluate(&mut net, test_imgs, test_lbls);
    let init_train = evaluate(
        &mut net,
        &train_imgs[..train_sample_n],
        &train_lbls[..train_sample_n],
    );
    checkpoints.push((0, init_test, init_train));
    println!(
        "  examples_seen=0  test={:.4} train_sample={:.4}",
        init_test, init_train
    );

    let mut next_checkpoint = CHECKPOINT_INTERVAL;
    while examples_seen < EXAMPLES_PER_RUN {
        // One batch
        for _ in 0..batch_size {
            let idx = rng.random_range(0..train_n);
            net.forward(&train_imgs[idx]);
            if batch_size == 1 {
                net.backward(train_lbls[idx] as usize, LR_PER_EXAMPLE);
            } else {
                net.backward_accumulate(train_lbls[idx] as usize);
            }
            examples_seen += 1;
            if examples_seen >= EXAMPLES_PER_RUN {
                break;
            }
        }
        if batch_size > 1 {
            net.apply_accumulated(LR_PER_EXAMPLE, batch_size);
        }
        if examples_seen >= next_checkpoint {
            let test_acc = evaluate(&mut net, test_imgs, test_lbls);
            let train_acc = evaluate(
                &mut net,
                &train_imgs[..train_sample_n],
                &train_lbls[..train_sample_n],
            );
            checkpoints.push((examples_seen, test_acc, train_acc));
            println!(
                "  examples_seen={:>7} test={:.4} train_sample={:.4} gap={:+.4}",
                examples_seen,
                test_acc,
                train_acc,
                train_acc - test_acc,
            );
            next_checkpoint += CHECKPOINT_INTERVAL;
        }
    }

    let final_test = evaluate(&mut net, test_imgs, test_lbls);
    let final_train = evaluate(
        &mut net,
        &train_imgs[..train_sample_n],
        &train_lbls[..train_sample_n],
    );
    RunResult {
        batch_size,
        seed,
        checkpoints,
        final_test,
        final_train_sample: final_train,
    }
}

fn main() {
    println!("=== Group F / F1: Online vs offline SGD on fixed [128] MLP ===");
    println!(
        "EXAMPLES_PER_RUN={} LR={} HIDDEN={:?} INPUT_FRAC={} N_SEEDS={}",
        EXAMPLES_PER_RUN, LR_PER_EXAMPLE, HIDDEN_LAYERS, INPUT_FRACTION, N_SEEDS,
    );

    println!("\nLoading MNIST...");
    let imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("load mnist images");
    let lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("load mnist labels");
    let n = imgs.len();
    let train_n = (n as f32 * TRAIN_FRACTION) as usize;

    let (mut train_imgs, mut test_imgs): (Vec<_>, Vec<_>) = imgs
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_imgs: Vec<Vec<f32>> = train_imgs.drain(..).map(|(_, v)| v).collect();
    let test_imgs: Vec<Vec<f32>> = test_imgs.drain(..).map(|(_, v)| v).collect();
    let (mut train_lbls, mut test_lbls): (Vec<_>, Vec<_>) = lbls
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_lbls: Vec<u8> = train_lbls.drain(..).map(|(_, v)| v).collect();
    let test_lbls: Vec<u8> = test_lbls.drain(..).map(|(_, v)| v).collect();

    // Lightly shuffle train order so checkpoint reproducibility doesn't depend on disk order.
    let mut shuffler = StdRng::seed_from_u64(0xF000);
    {
        let mut idxs: Vec<usize> = (0..train_imgs.len()).collect();
        idxs.shuffle(&mut shuffler);
        let new_imgs: Vec<Vec<f32>> = idxs.iter().map(|&i| train_imgs[i].clone()).collect();
        let new_lbls: Vec<u8> = idxs.iter().map(|&i| train_lbls[i]).collect();
        train_imgs = new_imgs;
        train_lbls = new_lbls;
    }
    println!("  train={} test={}", train_imgs.len(), test_imgs.len());

    let batch_sizes = [1usize, 16, 64, 256];
    let mut results: Vec<RunResult> = Vec::new();
    for &bs in &batch_sizes {
        for s in 0..N_SEEDS {
            let seed = SEED_BASE + (bs as u64) * 1000 + s as u64;
            let r = train_one(bs, seed, &train_imgs, &train_lbls, &test_imgs, &test_lbls);
            results.push(r);
        }
    }

    println!("\n############### SUMMARY ###############");
    println!(
        "{:<10}{:<14}{:<14}{:<14}{:<14}",
        "batch", "final_test_mean", "final_test_std", "train_test_gap", "ex_to_95%"
    );
    for &bs in &batch_sizes {
        let cond_runs: Vec<&RunResult> = results.iter().filter(|r| r.batch_size == bs).collect();
        let finals: Vec<f32> = cond_runs.iter().map(|r| r.final_test).collect();
        let mean: f32 = finals.iter().sum::<f32>() / finals.len() as f32;
        let var: f32 = finals.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / finals.len() as f32;
        let std = var.sqrt();
        let gap_mean: f32 = cond_runs
            .iter()
            .map(|r| r.final_train_sample - r.final_test)
            .sum::<f32>()
            / cond_runs.len() as f32;

        // Median examples-to-95% across seeds (or "never" → EXAMPLES_PER_RUN+1 sentinel)
        let mut ex_to_95: Vec<u64> = cond_runs
            .iter()
            .map(|r| {
                r.checkpoints
                    .iter()
                    .find(|(_, test_acc, _)| *test_acc >= 0.95)
                    .map(|(ex, _, _)| *ex)
                    .unwrap_or(EXAMPLES_PER_RUN + 1)
            })
            .collect();
        ex_to_95.sort();
        let median_ex_to_95 = ex_to_95[ex_to_95.len() / 2];
        let ex_to_95_str = if median_ex_to_95 > EXAMPLES_PER_RUN {
            "never".to_string()
        } else {
            format!("{}", median_ex_to_95)
        };

        println!(
            "{:<10}{:<14.4}{:<14.4}{:<+14.4}{:<14}",
            bs, mean, std, gap_mean, ex_to_95_str
        );
    }

    println!("\n############### CURVES (test acc by examples seen) ###############");
    // Find the union of checkpoint x-values; first run's are representative.
    let checkpoints_x: Vec<u64> = results[0]
        .checkpoints
        .iter()
        .map(|(ex, _, _)| *ex)
        .collect();
    print!("{:<10}", "ex_seen");
    for &bs in &batch_sizes {
        print!("{:<14}", format!("B={} mean", bs));
    }
    println!();
    for (cp_idx, &ex) in checkpoints_x.iter().enumerate() {
        print!("{:<10}", ex);
        for &bs in &batch_sizes {
            let cond_runs: Vec<&RunResult> =
                results.iter().filter(|r| r.batch_size == bs).collect();
            let vals: Vec<f32> = cond_runs
                .iter()
                .map(|r| r.checkpoints.get(cp_idx).map(|(_, t, _)| *t).unwrap_or(0.0))
                .collect();
            let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
            print!("{:<14.4}", mean);
        }
        println!();
    }
}
