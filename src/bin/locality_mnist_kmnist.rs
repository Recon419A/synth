//! Group B, B22: spatial vs random-index locality on MNIST+KMNIST (20-class mix).
//!
//! On MNIST alone (B13/B17): spatial wins +0.6 to +0.9pp ***.
//! On KMNIST alone (B19): indexed wins by −1.21pp *** — opposite sign.
//!
//! Mixing them tests whether the divergent effects average to a null,
//! whether MNIST's pattern dominates (because its local correlations
//! are stronger), or whether KMNIST's pattern dominates. The combined
//! task happens to land at ~92% with N=320 — our target zone.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use synth::data::mixed::{DatasetKind, DatasetSplit};

const IMG_W: usize = 28;
const IMG_SIZE: usize = IMG_W * IMG_W;
const PATCH_AREA: usize = 25;
const N_PATCHES: usize = 320;
const N_SEEDS: usize = 5;
const BASE_SEEDS: &[u64] = &[0xC0, 0xC1, 0xC2, 0xC3, 0xC4];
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
        let z = match self {
            Patch::Spatial {
                top,
                left,
                weights,
                bias,
            } => {
                let mut z = *bias;
                for r in 0..5 {
                    let row_start = (top + r) * IMG_W + left;
                    for c in 0..5 {
                        z += weights[r * 5 + c] * image[row_start + c];
                    }
                }
                z
            }
            Patch::Indexed {
                indices,
                weights,
                bias,
            } => {
                let mut z = *bias;
                for k in 0..PATCH_AREA {
                    z += weights[k] * image[indices[k]];
                }
                z
            }
        };
        let a = if z > 0.0 { z } else { 0.0 };
        (z, a)
    }

    fn backward(&mut self, dz: f32, image: &[f32], lr: f32) {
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

#[derive(Copy, Clone)]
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
        InitKind::Indexed => (0..n)
            .map(|_| {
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
            .collect(),
    }
}

fn run_one(
    kind: InitKind,
    n_classes: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u32],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u32],
    base_seed: u64,
) -> f32 {
    let mut rng = StdRng::seed_from_u64(base_seed);
    let mut patches = init_patches(kind, N_PATCHES, &mut rng);

    let head_std = (2.0 / N_PATCHES as f32).sqrt();
    let mut w: Vec<Vec<f32>> = (0..n_classes)
        .map(|_| {
            (0..N_PATCHES)
                .map(|_| sample_normal(&mut rng, head_std))
                .collect()
        })
        .collect();
    let mut b: Vec<f32> = vec![0.0f32; n_classes];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best = 0.0f32;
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
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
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
            for c in 0..n_classes {
                let g = dlogit[c];
                for k in 0..N_PATCHES {
                    da[k] += w[c][k] * g;
                }
            }
            for c in 0..n_classes {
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
                p.backward(da[k], img, LR);
            }
        }

        let mut correct = 0usize;
        for (img, &lbl) in test_imgs.iter().zip(test_lbls) {
            for (k, p) in patches.iter().enumerate() {
                a[k] = p.forward(img).1;
            }
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
                let mut s = b[c];
                for k in 0..N_PATCHES {
                    s += w[c][k] * a[k];
                }
                logits[c] = s;
            }
            if argmax(&logits) == lbl as usize {
                correct += 1;
            }
        }
        let test_acc = correct as f32 / test_imgs.len() as f32;
        if test_acc > best {
            best = test_acc;
        }
    }
    best
}

fn main() {
    // Configure the target task here; clone this binary with a different
    // task choice to test on other datasets.
    let task = vec![DatasetKind::Mnist, DatasetKind::Kmnist];
    let split = DatasetSplit::load(&task, 5.0 / 6.0).expect("load");

    println!(
        "Locality test on {} ({} classes, train_n={})",
        split.task_label(),
        split.n_classes,
        split.train_images.len()
    );
    println!(
        "N_patches={}  patch_area={}  LR={}  Epochs={}  seeds={:?}",
        N_PATCHES, PATCH_AREA, LR, EPOCHS, BASE_SEEDS
    );
    println!();

    use std::io::Write;
    let mut spatial = Vec::with_capacity(N_SEEDS);
    let mut indexed = Vec::with_capacity(N_SEEDS);
    for &seed in BASE_SEEDS {
        print!("seed {:#x} ... ", seed);
        std::io::stdout().flush().ok();
        let s = run_one(
            InitKind::Spatial,
            split.n_classes,
            &split.train_images,
            &split.train_labels,
            &split.test_images,
            &split.test_labels,
            seed,
        );
        let i = run_one(
            InitKind::Indexed,
            split.n_classes,
            &split.train_images,
            &split.train_labels,
            &split.test_images,
            &split.test_labels,
            seed,
        );
        spatial.push(s);
        indexed.push(i);
        println!("spatial={:.3}%  indexed={:.3}%", s * 100.0, i * 100.0);
    }

    let s_xs: Vec<f64> = spatial.iter().map(|&v| v as f64 * 100.0).collect();
    let i_xs: Vec<f64> = indexed.iter().map(|&v| v as f64 * 100.0).collect();
    let s_stats = SampleStats::from(&s_xs);
    let i_stats = SampleStats::from(&i_xs);
    let cmp = PairedComparison::from(&s_xs, &i_xs);

    println!();
    println!("Spatial 5x5:  mean={:.3}±{:.3}", s_stats.mean, s_stats.std);
    println!("Indexed 25:   mean={:.3}±{:.3}", i_stats.mean, i_stats.std);
    println!(
        "Δ (spatial − indexed) = {:+.3}pp   t={:+.2}   d_z={:+.2}   {}",
        cmp.mean_diff, cmp.t, cmp.d_z, cmp.sig
    );
}
