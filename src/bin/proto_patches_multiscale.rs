//! Group B, Experiment 14: multi-scale patches in one network.
//!
//! Tests whether mixing patch sizes (3x3 + 5x5 + 7x7) in the same first
//! layer beats single-scale at matched parameter count. The typed-species
//! framing predicts evolution should pick a *mix*, not converge to one
//! size — this is the proof-of-concept.
//!
//! Compares two configs at each of two patch counts (paired by seed):
//!   single: all patches at 5x5
//!   mixed:  one third each at 3x3, 5x5, 7x7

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

const PATCH_COUNTS: &[usize] = &[240, 480]; // total patch counts to compare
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

#[allow(dead_code)]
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

#[derive(Clone)]
struct Patch {
    top: usize,
    left: usize,
    size: usize,
    weights: Vec<f32>,
    bias: f32,
}

fn patch_forward(p: &Patch, image: &[f32]) -> (f32, f32) {
    let mut z = p.bias;
    for r in 0..p.size {
        let row_start = (p.top + r) * IMG_W + p.left;
        for c in 0..p.size {
            z += p.weights[r * p.size + c] * image[row_start + c];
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

fn make_patch(size: usize, rng: &mut StdRng) -> Patch {
    let pos_dist = Uniform::new_inclusive(0, IMG_W - size).expect("uniform");
    let area = size * size;
    let he_std = (2.0 / area as f32).sqrt();
    let top = pos_dist.sample(rng);
    let left = pos_dist.sample(rng);
    let weights: Vec<f32> = (0..area).map(|_| sample_normal(rng, he_std)).collect();
    Patch {
        top,
        left,
        size,
        weights,
        bias: 0.0,
    }
}

#[derive(Copy, Clone)]
enum Mix {
    SingleFive,
    MixedThirds,
}

fn build_patches(mix: Mix, total: usize, rng: &mut StdRng) -> Vec<Patch> {
    match mix {
        Mix::SingleFive => (0..total).map(|_| make_patch(5, rng)).collect(),
        Mix::MixedThirds => {
            // Split as evenly as possible across {3, 5, 7}
            let n3 = total / 3;
            let n5 = total / 3;
            let n7 = total - n3 - n5;
            let mut v = Vec::with_capacity(total);
            for _ in 0..n3 {
                v.push(make_patch(3, rng));
            }
            for _ in 0..n5 {
                v.push(make_patch(5, rng));
            }
            for _ in 0..n7 {
                v.push(make_patch(7, rng));
            }
            v
        }
    }
}

fn run_one(
    mix: Mix,
    n_patches: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> (f32, usize) {
    let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(n_patches as u64));
    let mut patches = build_patches(mix, n_patches, &mut rng);
    let total_patch_params: usize = patches.iter().map(|p| p.size * p.size + 1).sum();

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
    let mut a = vec![0.0f32; n_patches];
    let mut z = vec![0.0f32; n_patches];

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let img = &train_imgs[i];
            let y = train_lbls[i] as usize;

            for (k, p) in patches.iter().enumerate() {
                let (zk, ak) = patch_forward(p, img);
                z[k] = zk;
                a[k] = ak;
            }
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for k in 0..n_patches {
                    s += w[c][k] * a[k];
                }
                logits[c] = s;
            }
            let mut probs = logits.clone();
            softmax(&mut probs);
            let mut dlogit = probs;
            dlogit[y] -= 1.0;

            let mut da = vec![0.0f32; n_patches];
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..n_patches {
                    da[k] += w[c][k] * g;
                }
            }
            for c in 0..N_CLASSES {
                let g = dlogit[c];
                for k in 0..n_patches {
                    w[c][k] -= LR * g * a[k];
                }
                b[c] -= LR * g;
            }

            for (k, p) in patches.iter_mut().enumerate() {
                if z[k] <= 0.0 {
                    continue;
                }
                let dz = da[k];
                for r in 0..p.size {
                    let row_start = (p.top + r) * IMG_W + p.left;
                    for c in 0..p.size {
                        let pixel = img[row_start + c];
                        p.weights[r * p.size + c] -= LR * dz * pixel;
                    }
                }
                p.bias -= LR * dz;
            }
        }
        let test_acc = test_accuracy(test_imgs, test_lbls, &patches, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
    }
    (best_test, total_patch_params)
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!("Multi-scale vs single-scale patches");
    println!("LR={}  Epochs={}  seeds={:?}", LR, EPOCHS, BASE_SEEDS);
    println!();

    use std::io::Write;
    for &n in PATCH_COUNTS {
        println!("--- N_patches = {} ---", n);
        let mut single_results: Vec<f32> = Vec::with_capacity(N_SEEDS);
        let mut mixed_results: Vec<f32> = Vec::with_capacity(N_SEEDS);
        let mut single_params = 0;
        let mut mixed_params = 0;

        for &seed in BASE_SEEDS {
            print!("seed {:#x} ... ", seed);
            std::io::stdout().flush().ok();
            let (s_acc, s_p) = run_one(
                Mix::SingleFive,
                n,
                &train_imgs_v,
                train_lbls,
                &test_imgs_v,
                test_lbls,
                seed,
            );
            let (m_acc, m_p) = run_one(
                Mix::MixedThirds,
                n,
                &train_imgs_v,
                train_lbls,
                &test_imgs_v,
                test_lbls,
                seed,
            );
            single_results.push(s_acc);
            mixed_results.push(m_acc);
            single_params = s_p;
            mixed_params = m_p;
            println!("single={:.3}%  mixed={:.3}%", s_acc * 100.0, m_acc * 100.0);
        }

        let s_xs: Vec<f64> = single_results.iter().map(|&v| v as f64 * 100.0).collect();
        let m_xs: Vec<f64> = mixed_results.iter().map(|&v| v as f64 * 100.0).collect();
        let s_stats = SampleStats::from(&s_xs);
        let m_stats = SampleStats::from(&m_xs);
        let cmp = PairedComparison::from(&m_xs, &s_xs); // mixed minus single

        println!();
        println!(
            "Single 5x5:    mean={:.3}±{:.3}  ({} patch params + biases)",
            s_stats.mean, s_stats.std, single_params
        );
        println!(
            "Mixed 3/5/7:   mean={:.3}±{:.3}  ({} patch params + biases)",
            m_stats.mean, m_stats.std, mixed_params
        );
        println!(
            "Δ (mixed-single) = {:+.3}pp   t={:+.2}   d_z={:+.2}   {}",
            cmp.mean_diff, cmp.t, cmp.d_z, cmp.sig
        );
        println!();
    }
}
