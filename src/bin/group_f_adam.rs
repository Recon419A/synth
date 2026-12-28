//! Group F / F4: Adam optimizer on the evolved architecture.
//!
//! With F2 establishing that batched SGD ≈ online SGD with linear scaling,
//! the natural next step is whether modern optimizers (Adam) give Synth a
//! meaningful boost over plain SGD. F4 implements Adam externally (per-
//! connection / per-patch-entry / per-patch-bias moment buffers managed
//! outside Network), reads gradients via backward_accumulate, applies Adam
//! updates directly to Network weights.
//!
//! Conditions on the same F1/F2 [128]-MLP architecture, 500K examples each:
//!   - SGD B=64 lr=0.64   (F2 baseline, beat F1's online at this budget)
//!   - Adam B=64 lr=0.001 (Adam's natural LR)
//!   - Adam B=64 lr=0.01  (higher Adam LR — typical when training large nets)
//!
//! Run:
//!   cargo run --release --bin group_f_adam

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
const BATCH_SIZE: usize = 64;
const N_SEEDS: usize = 2;
const SEED_BASE: u64 = 0xF401;

// Adam hyperparameters
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPSILON: f32 = 1e-8;

#[derive(Clone, Copy, PartialEq)]
enum Optimizer {
    Sgd,
    Adam,
}

struct AdamState {
    m_conn: Vec<f32>,
    v_conn: Vec<f32>,
    m_patch_entry: Vec<f32>,
    v_patch_entry: Vec<f32>,
    m_patch_bias: Vec<f32>,
    v_patch_bias: Vec<f32>,
    t: u64,
}

impl AdamState {
    fn new(net: &Network) -> Self {
        AdamState {
            m_conn: vec![0.0; net.connections.len()],
            v_conn: vec![0.0; net.connections.len()],
            m_patch_entry: vec![0.0; net.patches.entries.len()],
            v_patch_entry: vec![0.0; net.patches.entries.len()],
            m_patch_bias: vec![0.0; net.patches.biases.len()],
            v_patch_bias: vec![0.0; net.patches.biases.len()],
            t: 0,
        }
    }

    /// Apply Adam updates to `net.connections[].weight`, `net.patches.entries[].weight`,
    /// `net.patches.biases[]` using gradients in `net.*_grad_accum` (averaged over `batch_size`).
    /// Clears the gradient accumulators after applying.
    fn apply(&mut self, net: &mut Network, lr: f32, batch_size: usize) {
        debug_assert!(batch_size > 0);
        let bs = batch_size as f32;
        self.t += 1;
        let t = self.t as i32;
        let bias_correction_1 = 1.0 - BETA1.powi(t);
        let bias_correction_2 = 1.0 - BETA2.powi(t);

        for j in 0..net.connections.len() {
            let g = net.conn_grad_accum[j] / bs;
            self.m_conn[j] = BETA1 * self.m_conn[j] + (1.0 - BETA1) * g;
            self.v_conn[j] = BETA2 * self.v_conn[j] + (1.0 - BETA2) * g * g;
            let m_hat = self.m_conn[j] / bias_correction_1;
            let v_hat = self.v_conn[j] / bias_correction_2;
            net.connections[j].weight -= lr * m_hat / (v_hat.sqrt() + EPSILON);
            net.conn_grad_accum[j] = 0.0;
        }
        for j in 0..net.patches.entries.len() {
            let g = net.patch_entry_grad_accum[j] / bs;
            self.m_patch_entry[j] = BETA1 * self.m_patch_entry[j] + (1.0 - BETA1) * g;
            self.v_patch_entry[j] = BETA2 * self.v_patch_entry[j] + (1.0 - BETA2) * g * g;
            let m_hat = self.m_patch_entry[j] / bias_correction_1;
            let v_hat = self.v_patch_entry[j] / bias_correction_2;
            net.patches.entries[j].weight -= lr * m_hat / (v_hat.sqrt() + EPSILON);
            net.patch_entry_grad_accum[j] = 0.0;
        }
        for j in 0..net.patches.biases.len() {
            let g = net.patch_bias_grad_accum[j] / bs;
            self.m_patch_bias[j] = BETA1 * self.m_patch_bias[j] + (1.0 - BETA1) * g;
            self.v_patch_bias[j] = BETA2 * self.v_patch_bias[j] + (1.0 - BETA2) * g * g;
            let m_hat = self.m_patch_bias[j] / bias_correction_1;
            let v_hat = self.v_patch_bias[j] / bias_correction_2;
            net.patches.biases[j] -= lr * m_hat / (v_hat.sqrt() + EPSILON);
            net.patch_bias_grad_accum[j] = 0.0;
        }
    }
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

struct RunResult {
    label: String,
    seed: u64,
    final_test: f32,
    final_train_sample: f32,
    checkpoints: Vec<(u64, f32, f32)>,
}

fn train_one(
    label: String,
    optimizer: Optimizer,
    lr: f32,
    seed: u64,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
) -> RunResult {
    println!("\n--- {} seed={:#x} lr={} ---", label, seed, lr);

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
    let mut adam_state = AdamState::new(&net);

    let train_n = train_imgs.len();
    let train_sample_n = 5_000usize.min(train_n);
    let mut checkpoints: Vec<(u64, f32, f32)> = Vec::new();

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

    let mut examples_seen: u64 = 0;
    let mut next_checkpoint = CHECKPOINT_INTERVAL;
    while examples_seen < EXAMPLES_PER_RUN {
        // Accumulate gradients across a batch
        for _ in 0..BATCH_SIZE {
            let idx = rng.random_range(0..train_n);
            net.forward(&train_imgs[idx]);
            net.backward_accumulate(train_lbls[idx] as usize);
            examples_seen += 1;
            if examples_seen >= EXAMPLES_PER_RUN {
                break;
            }
        }
        // Apply the batch update via SGD or Adam
        match optimizer {
            Optimizer::Sgd => net.apply_accumulated(lr, BATCH_SIZE),
            Optimizer::Adam => adam_state.apply(&mut net, lr, BATCH_SIZE),
        }

        // Cheap divergence check
        if !net.connections.is_empty() && !net.connections[0].weight.is_finite() {
            println!("  DIVERGED at examples_seen={}", examples_seen);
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
        }
    }

    let final_test = evaluate(&mut net, test_imgs, test_lbls);
    let final_train = evaluate(
        &mut net,
        &train_imgs[..train_sample_n],
        &train_lbls[..train_sample_n],
    );

    RunResult {
        label,
        seed,
        final_test,
        final_train_sample: final_train,
        checkpoints,
    }
}

fn main() {
    println!("=== Group F / F4: Adam vs SGD on evolved architecture ===");

    println!("\nLoading MNIST...");
    let imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist images");
    let lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist labels");
    let n = imgs.len();
    let train_n = (n as f32 * TRAIN_FRACTION) as usize;

    let (mut tr_i, mut te_i): (Vec<_>, Vec<_>) = imgs
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_imgs: Vec<Vec<f32>> = tr_i.drain(..).map(|(_, v)| v).collect();
    let test_imgs: Vec<Vec<f32>> = te_i.drain(..).map(|(_, v)| v).collect();
    let (mut tr_l, mut te_l): (Vec<_>, Vec<_>) = lbls
        .into_iter()
        .enumerate()
        .partition(|(i, _)| *i < train_n);
    let mut train_lbls: Vec<u8> = tr_l.drain(..).map(|(_, v)| v).collect();
    let test_lbls: Vec<u8> = te_l.drain(..).map(|(_, v)| v).collect();

    let mut shuffler = StdRng::seed_from_u64(0xF400);
    {
        let mut idxs: Vec<usize> = (0..train_imgs.len()).collect();
        idxs.shuffle(&mut shuffler);
        let new_imgs: Vec<Vec<f32>> = idxs.iter().map(|&i| train_imgs[i].clone()).collect();
        let new_lbls: Vec<u8> = idxs.iter().map(|&i| train_lbls[i]).collect();
        train_imgs = new_imgs;
        train_lbls = new_lbls;
    }
    println!("  train={} test={}", train_imgs.len(), test_imgs.len());

    let conditions: Vec<(&str, Optimizer, f32)> = vec![
        ("SGD B=64 lr=0.64", Optimizer::Sgd, 0.64),
        ("Adam lr=0.001", Optimizer::Adam, 0.001),
        ("Adam lr=0.003", Optimizer::Adam, 0.003),
        ("Adam lr=0.01", Optimizer::Adam, 0.01),
    ];

    let mut results: Vec<RunResult> = Vec::new();
    for (i, (label, opt, lr)) in conditions.iter().enumerate() {
        for s in 0..N_SEEDS {
            let seed = SEED_BASE + (i as u64) * 1000 + s as u64;
            let r = train_one(
                label.to_string(),
                *opt,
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
        "{:<24}{:<14}{:<14}{:<14}",
        "condition", "final_test_mean", "std", "train_test_gap"
    );
    for (label, _, _) in &conditions {
        let cond_runs: Vec<&RunResult> = results.iter().filter(|r| r.label == *label).collect();
        let finals: Vec<f32> = cond_runs.iter().map(|r| r.final_test).collect();
        let mean: f32 = finals.iter().sum::<f32>() / finals.len() as f32;
        let var: f32 = finals.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / finals.len() as f32;
        let std = var.sqrt();
        let gap: f32 = cond_runs
            .iter()
            .map(|r| r.final_train_sample - r.final_test)
            .sum::<f32>()
            / cond_runs.len() as f32;
        println!("{:<24}{:<14.4}{:<14.4}{:<+14.4}", label, mean, std, gap);
    }

    println!("\n############### CURVES (test acc by examples seen) ###############");
    let checkpoints_x: Vec<u64> = results[0]
        .checkpoints
        .iter()
        .map(|(ex, _, _)| *ex)
        .collect();
    print!("{:<10}", "ex_seen");
    for (label, _, _) in &conditions {
        print!("{:<20}", label);
    }
    println!();
    for (cp_idx, &ex) in checkpoints_x.iter().enumerate() {
        print!("{:<10}", ex);
        for (label, _, _) in &conditions {
            let cond_runs: Vec<&RunResult> = results.iter().filter(|r| r.label == *label).collect();
            let vals: Vec<f32> = cond_runs
                .iter()
                .filter_map(|r| r.checkpoints.get(cp_idx).map(|(_, t, _)| *t))
                .filter(|v| v.is_finite())
                .collect();
            if vals.is_empty() {
                print!("{:<20}", "nan");
            } else {
                let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
                print!("{:<20.4}", mean);
            }
        }
        println!();
    }
}
