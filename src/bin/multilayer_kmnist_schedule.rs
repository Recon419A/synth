//! Group B, B25: multilayer on KMNIST with proper training schedule.
//!
//! B15 found multilayer hurts on MNIST at fixed 10-epoch / fixed-LR
//! budget. B24 confirmed it on KMNIST. Hypothesis was under-training
//! due to gradient being split between patches and hidden units without
//! enough updates for both to converge. This experiment tests that
//! hypothesis directly: with 20 epochs and linear LR decay 0.05 → 0.005,
//! does depth finally pay off?
//!
//! If M=64 now matches or beats M=0, "multilayer hurts" was a training-
//! schedule artifact and depth IS useful with proper care. If still
//! hurts, depth in this minimal Group B framework is genuinely dead.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use synth::data::mixed::{DatasetKind, DatasetSplit};

const IMG_W: usize = 28;
const N_PATCHES: usize = 320;
const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;
const HIDDEN_SIZES: &[usize] = &[0, 64];
const N_SEEDS: usize = 5;
const BASE_SEEDS: &[u64] = &[0xC0, 0xC1, 0xC2, 0xC3, 0xC4];
const EPOCHS: usize = 20;
const LR_START: f32 = 0.05;
const LR_END: f32 = 0.005;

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

fn run_one(
    m: usize,
    n_classes: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u32],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u32],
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
    let mut w_o: Vec<Vec<f32>> = (0..n_classes)
        .map(|_| {
            (0..head_in_dim)
                .map(|_| sample_normal(&mut rng, he_std_o))
                .collect()
        })
        .collect();
    let mut b_o: Vec<f32> = vec![0.0f32; n_classes];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best = 0.0f32;
    let mut a = vec![0.0f32; N_PATCHES];
    let mut z_p = vec![0.0f32; N_PATCHES];
    let mut h_pre = vec![0.0f32; m];
    let mut h = vec![0.0f32; m];

    for epoch in 0..EPOCHS {
        // Linear LR decay across epochs
        let t = epoch as f32 / (EPOCHS - 1) as f32;
        let lr = LR_START + t * (LR_END - LR_START);

        order.shuffle(&mut rng);
        for &i in &order {
            let img = &train_imgs[i];
            let y = train_lbls[i] as usize;

            for (k, p) in patches.iter().enumerate() {
                let (zk, ak) = patch_forward(p, img);
                z_p[k] = zk;
                a[k] = ak;
            }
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
            let head_input: &[f32] = if m == 0 { &a } else { &h };
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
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

            let mut d_head = vec![0.0f32; head_in_dim];
            for c in 0..n_classes {
                let g = dlogit[c];
                for k in 0..head_in_dim {
                    d_head[k] += w_o[c][k] * g;
                }
            }
            for c in 0..n_classes {
                let g = dlogit[c];
                for k in 0..head_in_dim {
                    w_o[c][k] -= lr * g * head_input[k];
                }
                b_o[c] -= lr * g;
            }

            let mut da = vec![0.0f32; N_PATCHES];
            if m == 0 {
                for k in 0..N_PATCHES {
                    da[k] = d_head[k];
                }
            } else {
                let mut dh_pre = vec![0.0f32; m];
                for j in 0..m {
                    if h_pre[j] > 0.0 {
                        dh_pre[j] = d_head[j];
                    }
                }
                for j in 0..m {
                    let g = dh_pre[j];
                    for k in 0..N_PATCHES {
                        da[k] += w_h[j][k] * g;
                        w_h[j][k] -= lr * g * a[k];
                    }
                    b_h[j] -= lr * g;
                }
            }
            for (k, p) in patches.iter_mut().enumerate() {
                if z_p[k] <= 0.0 {
                    continue;
                }
                let dz = da[k];
                for r in 0..PATCH_SIZE {
                    let row_start = (p.top + r) * IMG_W + p.left;
                    for c in 0..PATCH_SIZE {
                        let pixel = img[row_start + c];
                        p.weights[r * PATCH_SIZE + c] -= lr * dz * pixel;
                    }
                }
                p.bias -= lr * dz;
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
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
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
        if test_acc > best {
            best = test_acc;
        }
    }
    best
}

fn main() {
    let task = vec![DatasetKind::Kmnist];
    let split = DatasetSplit::load(&task, 5.0 / 6.0).expect("load");
    println!(
        "Multi-layer with LR-decay schedule on {} ({} classes)",
        split.task_label(),
        split.n_classes
    );
    println!(
        "LR={}->{} linear  Epochs={}  N_patches={}  seeds={:?}",
        LR_START, LR_END, EPOCHS, N_PATCHES, BASE_SEEDS
    );
    println!();

    use std::io::Write;
    let mut all_results: Vec<Vec<f32>> = Vec::new();
    for &m in HIDDEN_SIZES {
        let mut results: Vec<f32> = Vec::with_capacity(N_SEEDS);
        for &seed in BASE_SEEDS {
            print!("(M={:>3} seed={:#x}) ", m, seed);
            std::io::stdout().flush().ok();
            let acc = run_one(
                m,
                split.n_classes,
                &split.train_images,
                &split.train_labels,
                &split.test_images,
                &split.test_labels,
                seed,
            );
            results.push(acc);
            print!("{:.3}%  ", acc * 100.0);
            std::io::stdout().flush().ok();
        }
        println!();
        let xs: Vec<f64> = results.iter().map(|&v| v as f64 * 100.0).collect();
        let s = SampleStats::from(&xs);
        println!("M={:>3}  mean={:>7.3}  std={:>7.3}", m, s.mean, s.std);
        all_results.push(results);
    }

    println!();
    let m0_xs: Vec<f64> = all_results[0].iter().map(|&v| v as f64 * 100.0).collect();
    let m1_xs: Vec<f64> = all_results[1].iter().map(|&v| v as f64 * 100.0).collect();
    let cmp = PairedComparison::from(&m1_xs, &m0_xs);
    println!(
        "Δ (M={} − M={}) = {:+.3}pp   sd_Δ={:.3}   t={:+.2}   d_z={:+.2}   {}",
        HIDDEN_SIZES[1], HIDDEN_SIZES[0], cmp.mean_diff, cmp.sd_diff, cmp.t, cmp.d_z, cmp.sig
    );
    println!();
    println!("Comparison to B24 (10 epochs, fixed LR):");
    println!("  M=0  was 90.32 ± 0.22");
    println!("  M=64 was 88.47 ± 1.35  (Δ = -1.85pp)");
}
