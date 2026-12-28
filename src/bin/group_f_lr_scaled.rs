//! Group F / F2: Online vs offline SGD with linear LR scaling.
//!
//! F1 ran equal-per-step LR and found that B=1 dominates per-example
//! convergence. That's expected — under fixed per-step LR, online does B×
//! more updates per epoch, so total weight-change pressure scales as 1/B
//! against the batched conditions. F2 fixes the confound by scaling LR
//! linearly with batch size: `lr_batch = lr_online × B`. Under this scaling,
//! a single batch update should approximately match the cumulative effect
//! of B sequential online updates (Taylor expansion: identical to first
//! order, drift only via gradient evaluation point moving across updates).
//!
//! Predictions:
//!   - B=16 lr=0.16: tight match to B=1 lr=0.01 baseline.
//!   - B=64 lr=0.64: starts to drift; gradient staleness shows up.
//!   - B=256 lr=2.56: probably diverges or is highly unstable.
//!
//! Conditions:
//!   (B=1,   lr=0.01)   — baseline (re-run from F1, same architecture for fairness)
//!   (B=16,  lr=0.16)   — linear-scaled
//!   (B=64,  lr=0.64)   — linear-scaled
//!   (B=256, lr=2.56)   — linear-scaled
//!
//! Same architecture / dataset / budget / seed family as F1.
//!
//! Run:
//!   cargo run --release --bin group_f_lr_scaled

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
const SEED_BASE: u64 = 0xF002;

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
    lr_effective: f32,
    checkpoints: Vec<(u64, f32, f32)>,
    final_test: f32,
    final_train_sample: f32,
    diverged: bool,
}

fn train_one(
    batch_size: usize,
    lr_for_apply: f32,
    seed: u64,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
) -> RunResult {
    println!(
        "\n--- batch_size={} lr={:.4} seed={:#x} ---",
        batch_size, lr_for_apply, seed
    );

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

    let train_n = train_imgs.len();
    let train_sample_n = 5_000usize.min(train_n);

    let mut examples_seen: u64 = 0;
    let mut checkpoints: Vec<(u64, f32, f32)> = Vec::new();
    let mut diverged = false;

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
        for _ in 0..batch_size {
            let idx = rng.random_range(0..train_n);
            net.forward(&train_imgs[idx]);
            if batch_size == 1 {
                net.backward(train_lbls[idx] as usize, lr_for_apply);
            } else {
                net.backward_accumulate(train_lbls[idx] as usize);
            }
            examples_seen += 1;
            if examples_seen >= EXAMPLES_PER_RUN {
                break;
            }
        }
        if batch_size > 1 {
            net.apply_accumulated(lr_for_apply, batch_size);
        }

        // Cheap divergence guard: check first connection weight at every checkpoint.
        if !net.connections.is_empty() && !net.connections[0].weight.is_finite() {
            diverged = true;
            println!(
                "  DIVERGED at examples_seen={} (NaN/Inf weight)",
                examples_seen
            );
            break;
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
            if test_acc.is_nan() || train_acc.is_nan() {
                diverged = true;
                println!("  DIVERGED (NaN accuracy)");
                break;
            }
        }
    }

    let final_test = if diverged {
        f32::NAN
    } else {
        evaluate(&mut net, test_imgs, test_lbls)
    };
    let final_train = if diverged {
        f32::NAN
    } else {
        evaluate(
            &mut net,
            &train_imgs[..train_sample_n],
            &train_lbls[..train_sample_n],
        )
    };

    RunResult {
        batch_size,
        lr_effective: lr_for_apply,
        checkpoints,
        final_test,
        final_train_sample: final_train,
        diverged,
    }
}

fn main() {
    println!("=== Group F / F2: Online vs offline with linear LR scaling ===");
    println!(
        "EXAMPLES_PER_RUN={} LR_BASE={} HIDDEN={:?} INPUT_FRAC={} N_SEEDS={}",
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

    // (batch, lr) pairs. Linear scaling: lr = LR_PER_EXAMPLE * batch.
    let conditions: Vec<(usize, f32)> = vec![
        (1, LR_PER_EXAMPLE),
        (16, LR_PER_EXAMPLE * 16.0),
        (64, LR_PER_EXAMPLE * 64.0),
        (256, LR_PER_EXAMPLE * 256.0),
    ];

    let mut results: Vec<RunResult> = Vec::new();
    for (bs, lr) in &conditions {
        for s in 0..N_SEEDS {
            let seed = SEED_BASE + (*bs as u64) * 1000 + s as u64;
            let r = train_one(
                *bs,
                *lr,
                seed,
                &train_imgs,
                &train_lbls,
                &test_imgs,
                &test_lbls,
            );
            results.push(r);
        }
    }

    println!("\n############### SUMMARY ###############");
    println!(
        "{:<8}{:<10}{:<14}{:<14}{:<14}{:<10}",
        "batch", "lr", "final_test_mean", "final_test_std", "train_test_gap", "diverged"
    );
    for (bs, lr) in &conditions {
        let cond_runs: Vec<&RunResult> = results.iter().filter(|r| r.batch_size == *bs).collect();
        let finite_finals: Vec<f32> = cond_runs
            .iter()
            .filter(|r| !r.diverged && r.final_test.is_finite())
            .map(|r| r.final_test)
            .collect();
        let n_runs = cond_runs.len();
        let n_diverged = cond_runs.iter().filter(|r| r.diverged).count();
        if finite_finals.is_empty() {
            println!(
                "{:<8}{:<10.4}{:<14}{:<14}{:<14}{}/{}",
                bs, lr, "all diverged", "-", "-", n_diverged, n_runs
            );
            continue;
        }
        let mean: f32 = finite_finals.iter().sum::<f32>() / finite_finals.len() as f32;
        let var: f32 = finite_finals
            .iter()
            .map(|x| (x - mean).powi(2))
            .sum::<f32>()
            / finite_finals.len() as f32;
        let std = var.sqrt();
        let gap_mean: f32 = cond_runs
            .iter()
            .filter(|r| !r.diverged)
            .map(|r| r.final_train_sample - r.final_test)
            .sum::<f32>()
            / finite_finals.len() as f32;

        println!(
            "{:<8}{:<10.4}{:<14.4}{:<14.4}{:<+14.4}{}/{}",
            bs, lr, mean, std, gap_mean, n_diverged, n_runs
        );
    }

    println!("\n############### CURVES (test acc by examples seen) ###############");
    let checkpoints_x: Vec<u64> = results[0]
        .checkpoints
        .iter()
        .map(|(ex, _, _)| *ex)
        .collect();
    print!("{:<10}", "ex_seen");
    for (bs, lr) in &conditions {
        print!("{:<16}", format!("B={} lr={:.2}", bs, lr));
    }
    println!();
    for (cp_idx, &ex) in checkpoints_x.iter().enumerate() {
        print!("{:<10}", ex);
        for (bs, _) in &conditions {
            let cond_runs: Vec<&RunResult> = results
                .iter()
                .filter(|r| r.batch_size == *bs && !r.diverged)
                .collect();
            if cond_runs.is_empty() {
                print!("{:<16}", "nan");
                continue;
            }
            let vals: Vec<f32> = cond_runs
                .iter()
                .filter_map(|r| r.checkpoints.get(cp_idx).map(|(_, t, _)| *t))
                .filter(|v| v.is_finite())
                .collect();
            if vals.is_empty() {
                print!("{:<16}", "nan");
            } else {
                let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
                print!("{:<16.4}", mean);
            }
        }
        println!();
    }
}
