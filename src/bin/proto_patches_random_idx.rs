//! Group B, Experiment 13: random-index "patches" (no spatial contiguity).
//!
//! Tests whether the spatial contiguity of patches is doing real work, or
//! whether 25 random pixel indices with trained weights work just as well.
//! If random-index matches contiguous 5x5, the "locality" inductive bias
//! Group B has been celebrating is mostly irrelevant once SGD has enough
//! capacity — patches are just sparse linear features.
//!
//! Architecture: 320 "patches", each a list of 25 random pixel indices
//! into the flat 784-pixel image, with trained weights and bias.
//! ReLU on patch output. Linear classifier on top. Online SGD lr=0.05,
//! 10 epochs, 5 seeds.
//!
//! Compared head-to-head against contiguous 5x5 trained patches in the
//! same binary so per-seed noise cancels in the difference.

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
const IMG_SIZE: usize = IMG_W * IMG_W;
const TRAIN_SIZE: usize = 50_000;

const PATCH_AREA: usize = 25;
const N_PATCHES: usize = 320;
const N_SEEDS: usize = 5;
const BASE_SEEDS: &[u64] = &[0xB9, 0xBA, 0xBB, 0xBC, 0xBD];
const EPOCHS: usize = 10;
const LR: f32 = 0.05;

#[allow(dead_code)]
struct SampleStats {
    n: usize,
    mean: f64,
    std: f64,
    sem: f64,
    min: f64,
    max: f64,
}

impl SampleStats {
    fn from(xs: &[f64]) -> Self {
        let n = xs.len();
        let sum: f64 = xs.iter().sum();
        let mean = sum / n as f64;
        let mut sq = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &x in xs {
            let d = x - mean;
            sq += d * d;
            if x < min {
                min = x;
            }
            if x > max {
                max = x;
            }
        }
        let var = if n < 2 { 0.0 } else { sq / (n - 1) as f64 };
        let std = var.sqrt();
        let sem = std / (n as f64).sqrt();
        SampleStats {
            n,
            mean,
            std,
            sem,
            min,
            max,
        }
    }
}

struct PairedComparison {
    mean_diff: f64,
    sd_diff: f64,
    t: f64,
    d_z: f64,
    sig: &'static str,
}

impl PairedComparison {
    fn from(a: &[f64], b: &[f64]) -> Self {
        let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let s = SampleStats::from(&diffs);
        let t = s.mean / s.sem.max(1e-12);
        let d_z = s.mean / s.std.max(1e-12);
        let sig = if t.abs() >= 3.29 {
            "***"
        } else if t.abs() >= 2.58 {
            "**"
        } else if t.abs() >= 1.96 {
            "*"
        } else {
            "ns"
        };
        PairedComparison {
            mean_diff: s.mean,
            sd_diff: s.std,
            t,
            d_z,
            sig,
        }
    }
}

fn sample_normal(rng: &mut StdRng, std: f32) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-12);
    let u2: f32 = rng.random::<f32>();
    let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
    z * std
}

/// Two patch flavors: spatial (5x5 contiguous) vs random-index.
#[derive(Clone)]
enum Patch {
    Spatial {
        top: usize,
        left: usize,
        weights: Vec<f32>,
        bias: f32,
    },
    Indexed {
        indices: Vec<usize>,
        weights: Vec<f32>,
        bias: f32,
    },
}

impl Patch {
    fn forward(&self, image: &[f32]) -> (f32, f32) {
        let mut z;
        match self {
            Patch::Spatial {
                top,
                left,
                weights,
                bias,
            } => {
                z = *bias;
                for r in 0..5 {
                    let row_start = (top + r) * IMG_W + left;
                    for c in 0..5 {
                        z += weights[r * 5 + c] * image[row_start + c];
                    }
                }
            }
            Patch::Indexed {
                indices,
                weights,
                bias,
            } => {
                z = *bias;
                for k in 0..PATCH_AREA {
                    z += weights[k] * image[indices[k]];
                }
            }
        }
        let a = if z > 0.0 { z } else { 0.0 };
        (z, a)
    }

    /// Apply per-pixel weight gradient descent.
    fn backward_weights(&mut self, dz: f32, image: &[f32], lr: f32) {
        match self {
            Patch::Spatial {
                top,
                left,
                weights,
                bias,
            } => {
                for r in 0..5 {
                    let row_start = (*top + r) * IMG_W + *left;
                    for c in 0..5 {
                        weights[r * 5 + c] -= lr * dz * image[row_start + c];
                    }
                }
                *bias -= lr * dz;
            }
            Patch::Indexed {
                indices,
                weights,
                bias,
            } => {
                for k in 0..PATCH_AREA {
                    weights[k] -= lr * dz * image[indices[k]];
                }
                *bias -= lr * dz;
            }
        }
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

fn predict(image: &[f32], patches: &[Patch], w: &[Vec<f32>], b: &[f32]) -> usize {
    let n = patches.len();
    let mut a = vec![0.0f32; n];
    for (i, p) in patches.iter().enumerate() {
        a[i] = p.forward(image).1;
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

enum InitKind {
    Spatial,
    Indexed,
}

fn init_patches(kind: InitKind, n: usize, rng: &mut StdRng) -> Vec<Patch> {
    let he_std = (2.0 / PATCH_AREA as f32).sqrt();
    match kind {
        InitKind::Spatial => {
            let pos_dist = Uniform::new_inclusive(0, IMG_W - 5).expect("uniform");
            (0..n)
                .map(|_| {
                    let top = pos_dist.sample(rng);
                    let left = pos_dist.sample(rng);
                    let weights: Vec<f32> = (0..PATCH_AREA)
                        .map(|_| sample_normal(rng, he_std))
                        .collect();
                    Patch::Spatial {
                        top,
                        left,
                        weights,
                        bias: 0.0,
                    }
                })
                .collect()
        }
        InitKind::Indexed => {
            (0..n)
                .map(|_| {
                    // Sample 25 distinct indices without replacement
                    let mut all: Vec<usize> = (0..IMG_SIZE).collect();
                    all.shuffle(rng);
                    let indices = all[..PATCH_AREA].to_vec();
                    let weights: Vec<f32> = (0..PATCH_AREA)
                        .map(|_| sample_normal(rng, he_std))
                        .collect();
                    Patch::Indexed {
                        indices,
                        weights,
                        bias: 0.0,
                    }
                })
                .collect()
        }
    }
}

fn run_one(
    kind: InitKind,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> f32 {
    let mut rng = StdRng::seed_from_u64(base_seed);
    let mut patches = init_patches(kind, N_PATCHES, &mut rng);

    let head_std = (2.0 / N_PATCHES as f32).sqrt();
    let mut w: Vec<Vec<f32>> = (0..N_CLASSES)
        .map(|_| {
            (0..N_PATCHES)
                .map(|_| sample_normal(&mut rng, head_std))
                .collect()
        })
        .collect();
    let mut b: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best_test = 0.0f32;
    let mut a = vec![0.0f32; N_PATCHES];
    let mut z = vec![0.0f32; N_PATCHES];

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let img = &train_imgs[i];
            let y = train_lbls[i] as usize;

            for (k, p) in patches.iter().enumerate() {
                let (zk, ak) = p.forward(img);
                z[k] = zk;
                a[k] = ak;
            }
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for k in 0..N_PATCHES {
                    s += w[c][k] * a[k];
                }
                logits[c] = s;
            }
            let mut probs = logits.clone();
            softmax(&mut probs);
            let mut dlogit = probs;
            dlogit[y] -= 1.0;

            let mut da = vec![0.0f32; N_PATCHES];
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..N_PATCHES {
                    da[k] += w[c][k] * g;
                }
            }
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..N_PATCHES {
                    w[c][k] -= LR * g * a[k];
                }
                b[c] -= LR * g;
            }

            for (k, p) in patches.iter_mut().enumerate() {
                if z[k] <= 0.0 {
                    continue;
                }
                p.backward_weights(da[k], img, LR);
            }
        }
        let test_acc = test_accuracy(test_imgs, test_lbls, &patches, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
    }
    best_test
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!("Random-index vs contiguous 5x5 patches");
    println!(
        "N_patches={}  patch_area={}  LR={}  Epochs={}  seeds={:?}",
        N_PATCHES, PATCH_AREA, LR, EPOCHS, BASE_SEEDS
    );
    println!();

    let mut spatial_results = Vec::with_capacity(N_SEEDS);
    let mut indexed_results = Vec::with_capacity(N_SEEDS);

    for &seed in BASE_SEEDS {
        print!("seed {:#x} ... ", seed);
        use std::io::Write;
        std::io::stdout().flush().ok();
        let s = run_one(
            InitKind::Spatial,
            &train_imgs_v,
            train_lbls,
            &test_imgs_v,
            test_lbls,
            seed,
        );
        let i = run_one(
            InitKind::Indexed,
            &train_imgs_v,
            train_lbls,
            &test_imgs_v,
            test_lbls,
            seed,
        );
        println!("spatial={:.3}%  indexed={:.3}%", s * 100.0, i * 100.0);
        spatial_results.push(s);
        indexed_results.push(i);
    }
    println!();

    let s_xs: Vec<f64> = spatial_results.iter().map(|&v| v as f64 * 100.0).collect();
    let i_xs: Vec<f64> = indexed_results.iter().map(|&v| v as f64 * 100.0).collect();
    let s_stats = SampleStats::from(&s_xs);
    let i_stats = SampleStats::from(&i_xs);
    let cmp = PairedComparison::from(&s_xs, &i_xs);

    println!("=== Per-config statistics (n={} seeds) ===", N_SEEDS);
    println!(
        "{:>16}  {:>9}  {:>9}  {:>9}",
        "config", "mean %", "std %", "sem %"
    );
    println!("{:->16}--{:->9}--{:->9}--{:->9}", "", "", "", "");
    println!(
        "{:>16}  {:>9.3}  {:>9.3}  {:>9.3}",
        "Spatial 5x5", s_stats.mean, s_stats.std, s_stats.sem
    );
    println!(
        "{:>16}  {:>9.3}  {:>9.3}  {:>9.3}",
        "Indexed 25", i_stats.mean, i_stats.std, i_stats.sem
    );

    println!();
    println!("=== Paired comparison (Spatial − Indexed) ===");
    println!(
        "Δ = {:+.3} pp   sd_Δ = {:.3}   t = {:+.2}   d_z = {:+.2}   {}",
        cmp.mean_diff, cmp.sd_diff, cmp.t, cmp.d_z, cmp.sig
    );
}
