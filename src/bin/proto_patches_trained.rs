//! Group B, Experiment 7: trained patches from random init.
//!
//! Same architecture as B4/B6 — N patches at random fixed positions,
//! 5x5, ReLU — but the patch weights and biases TRAIN via backprop
//! alongside the linear discriminator. He-init random start.
//!
//! This is the original Group B hypothesis: "patch matchers as a
//! typed neuronal species, learnable via SGD." If trained patches
//! beat B5's frozen prototype-slice patches at matched feature count,
//! SGD can discover useful local filters from random init.
//!
//! Architecture:
//!   28x28 input -> N learnable 5x5 patches (ReLU) -> 10 logits
//!   Both layers trained jointly with backprop, online SGD.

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
const LR: f32 = 0.05;
const SEED: u64 = 0xB7;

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
    bias: f32,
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

/// Forward pass through one patch. Returns (pre_activation, post_activation).
fn patch_forward(p: &Patch, image: &[f32]) -> (f32, f32) {
    let mut z = p.bias;
    for r in 0..PATCH_SIZE {
        let row_start = (p.top + r) * IMG_W + p.left;
        for c in 0..PATCH_SIZE {
            z += p.weights[r * PATCH_SIZE + c] * image[row_start + c];
        }
    }
    let a = if z > 0.0 { z } else { 0.0 };
    (z, a)
}

fn predict(image: &[f32], patches: &[Patch], w: &[Vec<f32>], b: &[f32]) -> usize {
    let n = patches.len();
    let mut a = vec![0.0f32; n];
    for (i, p) in patches.iter().enumerate() {
        a[i] = patch_forward(p, image).1;
    }
    let mut logits = vec![0.0f32; N_CLASSES];
    for c in 0..N_CLASSES {
        let mut s = b[c];
        for k in 0..n {
            s += w[c][k] * a[k];
        }
        logits[c] = s;
    }
    argmax(&logits)
}

fn test_accuracy(
    images: &[Vec<f32>],
    labels: &[u8],
    patches: &[Patch],
    w: &[Vec<f32>],
    b: &[f32],
) -> f32 {
    let mut correct = 0usize;
    for (img, &lbl) in images.iter().zip(labels) {
        if predict(img, patches, w, b) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / images.len() as f32
}

fn run_one(
    n_patches: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> (f32, f32) {
    let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(n_patches as u64));

    let max_origin = IMG_W - PATCH_SIZE;
    let pos_dist = Uniform::new_inclusive(0, max_origin).expect("uniform");
    let he_std = (2.0 / PATCH_AREA as f32).sqrt();

    let mut patches: Vec<Patch> = (0..n_patches)
        .map(|_| {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            let weights: Vec<f32> = (0..PATCH_AREA)
                .map(|_| sample_normal(&mut rng, he_std))
                .collect();
            Patch {
                top,
                left,
                weights,
                bias: 0.0,
            }
        })
        .collect();

    // He init for the discriminator weights too (fan-in = n_patches)
    let head_std = (2.0 / n_patches as f32).sqrt();
    let mut w: Vec<Vec<f32>> = (0..N_CLASSES)
        .map(|_| {
            (0..n_patches)
                .map(|_| sample_normal(&mut rng, head_std))
                .collect()
        })
        .collect();
    let mut b: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best_test = 0.0f32;
    let mut final_test = 0.0f32;

    let mut a = vec![0.0f32; n_patches];
    let mut z = vec![0.0f32; n_patches];

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let img = &train_imgs[i];
            let y = train_lbls[i] as usize;

            // Forward: patches
            for (k, p) in patches.iter().enumerate() {
                let (zk, ak) = patch_forward(p, img);
                z[k] = zk;
                a[k] = ak;
            }
            // Forward: discriminator
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for k in 0..n_patches {
                    s += w[c][k] * a[k];
                }
                logits[c] = s;
            }

            // Softmax + CE
            let mut probs = logits.clone();
            softmax(&mut probs);

            // dL/dlogits = probs - one_hot
            let mut dlogit = probs;
            dlogit[y] -= 1.0;

            // dL/da[k] = sum_c W[c, k] * dlogit[c]; collect before updating W
            let mut da = vec![0.0f32; n_patches];
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..n_patches {
                    da[k] += w[c][k] * g;
                }
            }

            // Update discriminator weights (after using them above)
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..n_patches {
                    w[c][k] -= LR * g * a[k];
                }
                b[c] -= LR * g;
            }

            // Backprop through ReLU + patch weights
            for (k, p) in patches.iter_mut().enumerate() {
                if z[k] <= 0.0 {
                    continue;
                }
                let dz = da[k];
                for r in 0..PATCH_SIZE {
                    let row_start = (p.top + r) * IMG_W + p.left;
                    for c in 0..PATCH_SIZE {
                        let pixel = img[row_start + c];
                        p.weights[r * PATCH_SIZE + c] -= LR * dz * pixel;
                    }
                }
                p.bias -= LR * dz;
            }
        }

        let test_acc = test_accuracy(test_imgs, test_lbls, &patches, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
        final_test = test_acc;
    }

    (final_test, best_test)
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);

    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!(
        "Sweep: trained {}x{} patches (random init, backprop) -> trained linear classifier",
        PATCH_SIZE, PATCH_SIZE
    );
    println!("LR={}  Epochs={}", LR, EPOCHS);
    println!("{:>10} {:>10} {:>10}", "patches", "params", "best %");
    for &n_patches in PATCH_COUNT_SWEEP {
        let (_final_acc, best_acc) = run_one(
            n_patches,
            &train_imgs_v,
            train_lbls,
            &test_imgs_v,
            test_lbls,
            SEED,
        );
        let params = n_patches * (PATCH_AREA + 1) + N_CLASSES * (n_patches + 1);
        println!(
            "{:>10} {:>10} {:>9.2}%",
            n_patches,
            params,
            best_acc * 100.0
        );
    }
}
