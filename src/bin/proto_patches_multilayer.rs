//! Group B, Experiment 15: multi-layer patches (small MLP head).
//!
//! Tests whether the linear classifier was the bottleneck. Architecture:
//!     28x28 -> N 5x5 patches (ReLU) -> M dense ReLU hidden -> 10 linear (softmax)
//!
//! M=0 reduces to the single-layer baseline (B7/B8: 5x5 x 320 = 97.12%).
//! Sweep M to see how much a small MLP head adds.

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

const N_PATCHES: usize = 320;
const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;
const HIDDEN_SIZES: &[usize] = &[0, 32, 64, 128];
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

/// Run with a hidden layer of `m` ReLU units between patches and the output
/// classifier. m=0 means no hidden layer (linear classifier directly on patch
/// outputs, identical to B7/B8 architecture).
fn run_one(
    m: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> f32 {
    let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(m as u64 * 7919));

    let pos_dist = Uniform::new_inclusive(0, IMG_W - PATCH_SIZE).expect("uniform");
    let he_std_p = (2.0 / PATCH_AREA as f32).sqrt();
    let mut patches: Vec<Patch> = (0..N_PATCHES)
        .map(|_| {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            let weights: Vec<f32> = (0..PATCH_AREA)
                .map(|_| sample_normal(&mut rng, he_std_p))
                .collect();
            Patch {
                top,
                left,
                weights,
                bias: 0.0,
            }
        })
        .collect();

    // Hidden layer (m units): w_h is m x N_PATCHES, b_h is m.
    // Output layer: w_o is N_CLASSES x (m or N_PATCHES depending on hidden), b_o is N_CLASSES.
    let head_in_dim = if m == 0 { N_PATCHES } else { m };
    let he_std_h = (2.0 / N_PATCHES as f32).sqrt();
    let he_std_o = (2.0 / head_in_dim as f32).sqrt();

    let mut w_h: Vec<Vec<f32>> = (0..m)
        .map(|_| {
            (0..N_PATCHES)
                .map(|_| sample_normal(&mut rng, he_std_h))
                .collect()
        })
        .collect();
    let mut b_h: Vec<f32> = vec![0.0f32; m];
    let mut w_o: Vec<Vec<f32>> = (0..N_CLASSES)
        .map(|_| {
            (0..head_in_dim)
                .map(|_| sample_normal(&mut rng, he_std_o))
                .collect()
        })
        .collect();
    let mut b_o: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best_test = 0.0f32;
    let mut a = vec![0.0f32; N_PATCHES];
    let mut z_p = vec![0.0f32; N_PATCHES];
    let mut h_pre = vec![0.0f32; m]; // pre-activation hidden
    let mut h = vec![0.0f32; m]; // post-activation hidden

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let img = &train_imgs[i];
            let y = train_lbls[i] as usize;

            // Forward: patches
            for (k, p) in patches.iter().enumerate() {
                let (zk, ak) = patch_forward(p, img);
                z_p[k] = zk;
                a[k] = ak;
            }

            // Forward: hidden (if m > 0)
            if m > 0 {
                for j in 0..m {
                    let mut s = b_h[j];
                    for k in 0..N_PATCHES {
                        s += w_h[j][k] * a[k];
                    }
                    h_pre[j] = s;
                    h[j] = if s > 0.0 { s } else { 0.0 };
                }
            }

            // Forward: output
            let head_input: &[f32] = if m == 0 { &a } else { &h };
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b_o[c];
                for k in 0..head_in_dim {
                    s += w_o[c][k] * head_input[k];
                }
                logits[c] = s;
            }

            let mut probs = logits.clone();
            softmax(&mut probs);
            let mut dlogit = probs;
            dlogit[y] -= 1.0;

            // Backward output
            let mut d_head = vec![0.0f32; head_in_dim];
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..head_in_dim {
                    d_head[k] += w_o[c][k] * g;
                }
            }
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..head_in_dim {
                    w_o[c][k] -= LR * g * head_input[k];
                }
                b_o[c] -= LR * g;
            }

            // Backward hidden -> compute da (gradient w.r.t. patch outputs)
            let mut da = vec![0.0f32; N_PATCHES];
            if m == 0 {
                // d_head is over patches directly
                for k in 0..N_PATCHES {
                    da[k] = d_head[k];
                }
            } else {
                // ReLU on hidden
                let mut dh_pre = vec![0.0f32; m];
                for j in 0..m {
                    if h_pre[j] > 0.0 {
                        dh_pre[j] = d_head[j];
                    }
                }
                // dW_h, db_h, da
                for j in 0..m {
                    let g = dh_pre[j];
                    for k in 0..N_PATCHES {
                        da[k] += w_h[j][k] * g;
                        w_h[j][k] -= LR * g * a[k];
                    }
                    b_h[j] -= LR * g;
                }
            }

            // Backward through patch ReLU + weights
            for (k, p) in patches.iter_mut().enumerate() {
                if z_p[k] <= 0.0 {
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

        // Test
        let mut correct = 0usize;
        for (img, &lbl) in test_imgs.iter().zip(test_lbls) {
            for (k, p) in patches.iter().enumerate() {
                a[k] = patch_forward(p, img).1;
            }
            let mut h_local = vec![0.0f32; m];
            if m > 0 {
                for j in 0..m {
                    let mut s = b_h[j];
                    for k in 0..N_PATCHES {
                        s += w_h[j][k] * a[k];
                    }
                    h_local[j] = if s > 0.0 { s } else { 0.0 };
                }
            }
            let head_input: &[f32] = if m == 0 { &a } else { &h_local };
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b_o[c];
                for k in 0..head_in_dim {
                    s += w_o[c][k] * head_input[k];
                }
                logits[c] = s;
            }
            if argmax(&logits) == lbl as usize {
                correct += 1;
            }
        }
        let test_acc = correct as f32 / test_imgs.len() as f32;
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

    println!(
        "Multi-layer patches: 5x5 x {} -> M ReLU hidden -> 10 linear softmax",
        N_PATCHES
    );
    println!("LR={}  Epochs={}  seeds={:?}", LR, EPOCHS, BASE_SEEDS);
    println!();

    use std::io::Write;
    println!(
        "{:>5}  {:>9}  {:>9}  {:>9}  {:>10}",
        "M", "mean %", "std %", "sem %", "params"
    );
    println!(
        "{:->5}--{:->9}--{:->9}--{:->9}--{:->10}",
        "", "", "", "", ""
    );

    for &m in HIDDEN_SIZES {
        let mut results: Vec<f32> = Vec::with_capacity(N_SEEDS);
        for &seed in BASE_SEEDS {
            print!("(M={:>3} seed={:#x}) ", m, seed);
            std::io::stdout().flush().ok();
            let acc = run_one(m, &train_imgs_v, train_lbls, &test_imgs_v, test_lbls, seed);
            results.push(acc);
            print!("{:.3}%  ", acc * 100.0);
            std::io::stdout().flush().ok();
        }
        println!();
        let xs: Vec<f64> = results.iter().map(|&v| v as f64 * 100.0).collect();
        let s = SampleStats::from(&xs);
        // Total params: patches (320 * 26) + hidden (m * 320 + m) + output ((m or 320) * 10 + 10)
        let patch_p = N_PATCHES * (PATCH_AREA + 1);
        let hidden_p = m * (N_PATCHES + 1);
        let output_in = if m == 0 { N_PATCHES } else { m };
        let output_p = N_CLASSES * (output_in + 1);
        let total = patch_p + hidden_p + output_p;
        println!(
            "M={:>3}  mean={:>7.3}  std={:>7.3}  sem={:>7.3}  total params={}",
            m, s.mean, s.std, s.sem, total
        );
    }
}
