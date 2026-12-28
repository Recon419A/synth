//! Group B, Experiment 6: random patches at varied count.
//!
//! Same as B4 (random 5x5 patches, He init, ReLU, frozen, linear
//! classifier on top), but sweeps the patch count. Goal: isolate
//! "more capacity" from "meaningful content" in B5's lift.
//!
//! If B6 at 320 patches hits ~85-90%, most of B5's win was raw
//! parameter count. If it stays in the 70s, meaningful content is
//! doing the real work.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use synth::data::mnist::MnistDataset;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const IMG_W: usize = 28;
const TRAIN_SIZE: usize = 50_000;

const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;

const PATCH_COUNT_SWEEP: &[usize] = &[32, 80, 160, 320, 640];

const EPOCHS: usize = 10;
const LR: f32 = 0.1;
const SEED: u64 = 0xB6;

fn sample_normal(rng: &mut StdRng, std: f32) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-12);
    let u2: f32 = rng.random::<f32>();
    let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
    z * std
}

#[derive(Clone)]
struct Patch {
    top: usize,
    left: usize,
    weights: Vec<f32>,
}

impl Patch {
    fn apply(&self, image: &[f32]) -> f32 {
        let mut s = 0.0f32;
        for r in 0..PATCH_SIZE {
            let row_start = (self.top + r) * IMG_W + self.left;
            for c in 0..PATCH_SIZE {
                s += self.weights[r * PATCH_SIZE + c] * image[row_start + c];
            }
        }
        if s > 0.0 { s } else { 0.0 }
    }
}

fn argmax(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

fn softmax(logits: &mut [f32]) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in logits.iter_mut() {
        *v /= sum;
    }
}

fn featurize(image: &[f32], patches: &[Patch]) -> Vec<f32> {
    patches.iter().map(|p| p.apply(image)).collect()
}

fn predict(x: &[f32], w: &[Vec<f32>], b: &[f32]) -> usize {
    let mut logits = vec![0.0f32; N_CLASSES];
    for c in 0..N_CLASSES {
        let mut s = b[c];
        for (k, xk) in x.iter().enumerate() {
            s += w[c][k] * xk;
        }
        logits[c] = s;
    }
    argmax(&logits)
}

fn test_accuracy(feats: &[Vec<f32>], labels: &[u8], w: &[Vec<f32>], b: &[f32]) -> f32 {
    let mut correct = 0usize;
    for (x, &lbl) in feats.iter().zip(labels) {
        if predict(x, w, b) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / feats.len() as f32
}

fn run_one(
    n_patches: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> (f32, f32, f32) {
    let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(n_patches as u64));

    let max_origin = IMG_W - PATCH_SIZE;
    let pos_dist = Uniform::new_inclusive(0, max_origin).expect("uniform");
    let he_std = (2.0 / PATCH_AREA as f32).sqrt();

    let patches: Vec<Patch> = (0..n_patches)
        .map(|_| {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            let weights: Vec<f32> = (0..PATCH_AREA)
                .map(|_| sample_normal(&mut rng, he_std))
                .collect();
            Patch { top, left, weights }
        })
        .collect();

    let train_feats: Vec<Vec<f32>> = train_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();
    let test_feats: Vec<Vec<f32>> = test_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();

    let total_firing: usize = train_feats
        .iter()
        .map(|f| f.iter().filter(|&&v| v > 0.0).count())
        .sum();
    let avg_firing = total_firing as f32 / train_imgs.len() as f32;

    let mut w: Vec<Vec<f32>> = vec![vec![0.0f32; n_patches]; N_CLASSES];
    let mut b: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best_test = 0.0f32;
    let mut final_test = 0.0f32;

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let x = &train_feats[i];
            let y = train_lbls[i] as usize;

            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for (k, xk) in x.iter().enumerate() {
                    s += w[c][k] * xk;
                }
                logits[c] = s;
            }

            let mut probs = logits.clone();
            softmax(&mut probs);
            for c in 0..N_CLASSES {
                let g = probs[c] - if c == y { 1.0 } else { 0.0 };
                for (k, xk) in x.iter().enumerate() {
                    w[c][k] -= LR * g * xk;
                }
                b[c] -= LR * g;
            }
        }

        let test_acc = test_accuracy(&test_feats, test_lbls, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
        final_test = test_acc;
    }

    (final_test, best_test, avg_firing)
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);

    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!(
        "Sweep: random {}x{} patches (frozen) -> trained linear classifier",
        PATCH_SIZE, PATCH_SIZE
    );
    println!(
        "{:>10} {:>10} {:>12} {:>10}",
        "patches", "params", "avg firing", "best %"
    );
    for &n_patches in PATCH_COUNT_SWEEP {
        let (_final_acc, best_acc, avg_firing) = run_one(
            n_patches,
            &train_imgs_v,
            train_lbls,
            &test_imgs_v,
            test_lbls,
            SEED,
        );
        let params = n_patches * PATCH_AREA;
        println!(
            "{:>10} {:>10} {:>11.1} {:>9.2}%",
            n_patches,
            params,
            avg_firing,
            best_acc * 100.0
        );
    }
}
