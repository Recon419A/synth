//! Group C, Experiment C2: verify that patch-matcher nodes work end-to-end
//! through the integrated genome/network machinery.
//!
//! Constructs a genome with 320 spatial 5×5 patch matchers feeding a linear
//! 10-class classifier (mirrors Group B's `proto_patches_random_idx.rs`
//! topology), trains it via the integrated forward/backward on MNIST, and
//! reports test accuracy at each epoch.
//!
//! Expected: matches Group B's ~94-96% spatial-patch result on MNIST. If
//! the integrated path is buggy (broken gradient flow into patch weights,
//! wrong topo order, etc.) we'll see it here as low accuracy or NaN.
//!
//! Run:
//!   cargo run --release --bin group_c_patch_verify

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use synth::data::mnist::MnistDataset;
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 10;
const IMG_WIDTH: u32 = 28;
const N_PATCHES: u32 = 320;
const PATCH_SIDE: u32 = 5;
const TRAIN_SIZE: usize = 50_000;
const EPOCHS: usize = 3;
const LR: f32 = 0.05;
const SEED: u64 = 0xC2;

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

fn evaluate(net: &mut Network, images: &[Vec<f32>], labels: &[u8]) -> f32 {
    let mut correct = 0usize;
    for (img, &lbl) in images.iter().zip(labels.iter()) {
        let probs = net.forward(img);
        if argmax(probs) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / images.len() as f32
}

fn main() {
    println!("=== Group C / C2: patch-matcher verification ===");
    println!(
        "N_PATCHES={}  PATCH_SIDE={}  EPOCHS={}  LR={:.3}  SEED={:#x}",
        N_PATCHES, PATCH_SIDE, EPOCHS, LR, SEED,
    );

    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    println!(
        "Train: {}  Test: {}",
        train_imgs.len(),
        test_imgs.len(),
    );

    let mut rng = StdRng::seed_from_u64(SEED);
    // Reserve IDs 0..(input + bias + output). Patches will be allocated
    // beyond that range via allocate_patch_node_id.
    let mut tracker =
        InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let genome = Genome::new_with_patches(
        INPUT_COUNT,
        OUTPUT_COUNT,
        IMG_WIDTH,
        N_PATCHES,
        PATCH_SIDE,
        PatchInit::Spatial,
        0,
        &mut tracker,
        &mut rng,
    );
    let mut net = Network::from_genome(&genome);

    let patch_count: usize = genome
        .nodes
        .iter()
        .filter(|n| n.patch.is_some())
        .count();
    println!(
        "Network: {} nodes ({} patches), {} connections, {} patch entries",
        net.node_count,
        patch_count,
        net.connection_count,
        net.patches.entries.len(),
    );

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();
    for epoch in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            net.forward(&train_imgs_v[i]);
            net.backward(train_lbls[i] as usize, LR);
        }
        let acc = evaluate(&mut net, &test_imgs_v, test_lbls);
        println!("  epoch {}/{}  test_acc = {:.4}", epoch + 1, EPOCHS, acc);
    }
}
