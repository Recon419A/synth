//! Group B, Experiment 11: rectangular patches on 90°-rotated MNIST.
//!
//! Mechanistic test of the B10 hypothesis: "kernels should be perpendicular
//! to the dominant feature orientation; both MNIST and Fashion have
//! predominantly vertical structural features, so wide patches win."
//!
//! If the hypothesis is right, rotating the input 90° CW should flip the
//! dominant feature orientation from vertical to horizontal — and the
//! preference should flip too: 9x3 (tall) should now beat 3x9 (wide).
//!
//! Same shapes, seeds, N, hyperparameters as B9-stats / B10. Only the
//! input data changes: every image is rotated 90° clockwise before training.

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
const N_SEEDS: usize = 5;
const BASE_SEEDS: &[u64] = &[0xB9, 0xBA, 0xBB, 0xBC, 0xBD];

const SHAPES: &[(usize, usize)] = &[
    (5, 5), // square baseline (mid)
    (6, 6), // square baseline (large)
    (4, 6), // mild wide
    (6, 4), // mild tall
    (3, 9), // extreme wide
    (9, 3), // extreme tall
    (5, 7), // strong wide
    (7, 5), // strong tall
];

// Mirror pairs for paired-difference tests (h, w) vs (w, h)
const PAIRS: &[((usize, usize), (usize, usize))] =
    &[((4, 6), (6, 4)), ((3, 9), (9, 3)), ((5, 7), (7, 5))];

const EPOCHS: usize = 10;
const LR: f32 = 0.05;

// =================================================================
// Constant-time statistics
// =================================================================

/// Compute (mean, sample_std, sem) from a slice. O(n) once over the
/// data, then O(1) per derived quantity. Caller can also accumulate
/// running sums incrementally; we just compute once at the end here.
#[allow(dead_code)]
struct SampleStats {
    n: usize,
    mean: f64,
    std: f64, // sample standard deviation (n-1)
    sem: f64, // standard error of the mean
    min: f64,
    max: f64,
}

impl SampleStats {
    fn from(xs: &[f64]) -> Self {
        let n = xs.len();
        assert!(n > 0);
        let sum: f64 = xs.iter().sum();
        let mean = sum / n as f64;
        let (var, mut min, mut max) = if n < 2 {
            (0.0, xs[0], xs[0])
        } else {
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
            (sq / (n - 1) as f64, min, max)
        };
        if n < 2 {
            min = xs[0];
            max = xs[0];
        }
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

/// Paired comparison: for each i, diff_i = a[i] - b[i].
/// Same seeds were used so a[i] and b[i] share noise sources and the
/// paired test has more power than two-sample independent tests.
///
/// Returns (mean_diff, sd_diff, t, d_z, sig_label).
/// - t = mean_diff / (sd_diff / sqrt(n))    -- paired t-statistic
/// - d_z = mean_diff / sd_diff               -- Cohen's d_z (paired effect size)
/// - sig_label uses normal-approximation thresholds on |t|:
///   "ns" |t|<1.96, "*" <2.58, "**" <3.29, "***" >=3.29
struct PairedComparison {
    mean_diff: f64,
    sd_diff: f64,
    se_diff: f64,
    t: f64,
    d_z: f64,
    sig: &'static str,
}

impl PairedComparison {
    fn from(a: &[f64], b: &[f64]) -> Self {
        assert_eq!(a.len(), b.len());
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
            se_diff: s.sem,
            t,
            d_z,
            sig,
        }
    }
}

fn cohen_d_label(d: f64) -> &'static str {
    let a = d.abs();
    if a < 0.2 {
        "trivial"
    } else if a < 0.5 {
        "small"
    } else if a < 0.8 {
        "medium"
    } else if a < 1.2 {
        "large"
    } else {
        "very large"
    }
}

// =================================================================
// Patches and training (same machinery as B7/B8/B9)
// =================================================================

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
    height: usize,
    width: usize,
    weights: Vec<f32>,
    bias: f32,
}

fn patch_forward(p: &Patch, image: &[f32]) -> (f32, f32) {
    let mut z = p.bias;
    for r in 0..p.height {
        let row_start = (p.top + r) * IMG_W + p.left;
        for c in 0..p.width {
            z += p.weights[r * p.width + c] * image[row_start + c];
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

fn run_one(
    height: usize,
    width: usize,
    n_patches: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> f32 {
    let patch_area = height * width;
    let mut rng = StdRng::seed_from_u64(
        base_seed
            .wrapping_add((height as u64) * 1009)
            .wrapping_add((width as u64) * 1013)
            .wrapping_add(n_patches as u64),
    );

    let max_top = IMG_W - height;
    let max_left = IMG_W - width;
    let top_dist = Uniform::new_inclusive(0, max_top).expect("uniform top");
    let left_dist = Uniform::new_inclusive(0, max_left).expect("uniform left");
    let he_std = (2.0 / patch_area as f32).sqrt();

    let mut patches: Vec<Patch> = (0..n_patches)
        .map(|_| {
            let top = top_dist.sample(&mut rng);
            let left = left_dist.sample(&mut rng);
            let weights: Vec<f32> = (0..patch_area)
                .map(|_| sample_normal(&mut rng, he_std))
                .collect();
            Patch {
                top,
                left,
                height,
                width,
                weights,
                bias: 0.0,
            }
        })
        .collect();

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
                for r in 0..p.height {
                    let row_start = (p.top + r) * IMG_W + p.left;
                    for c in 0..p.width {
                        let pixel = img[row_start + c];
                        p.weights[r * p.width + c] -= LR * dz * pixel;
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

    best_test
}

// =================================================================
// Driver
// =================================================================

/// Rotate a 28x28 image 90° clockwise. Pixel (r, c) in the original maps to
/// (c, 27-r) in the rotated image, i.e. new[c][27-r] = old[r][c].
fn rotate_90_cw(image: &[f32]) -> Vec<f32> {
    let mut rotated = vec![0.0f32; IMG_W * IMG_W];
    for r in 0..IMG_W {
        for c in 0..IMG_W {
            rotated[c * IMG_W + (IMG_W - 1 - r)] = image[r * IMG_W + c];
        }
    }
    rotated
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let train_imgs_v: Vec<Vec<f32>> = train_imgs.iter().map(|img| rotate_90_cw(img)).collect();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.iter().map(|img| rotate_90_cw(img)).collect();

    println!("Rectangular patch sweep with paired multi-seed stats — MNIST ROTATED 90° CW");
    println!("LR={}  Epochs={}  N_patches={}", LR, EPOCHS, N_PATCHES);
    println!("Seeds: {:?}", BASE_SEEDS);
    println!("Shapes: {} matched-area mirror-pair set", SHAPES.len());
    println!();

    // results[(h, w)] -> Vec<f32> of length N_SEEDS, one acc per seed
    let mut results: std::collections::HashMap<(usize, usize), Vec<f32>> =
        std::collections::HashMap::new();

    use std::io::Write;
    print!("Running");
    std::io::stdout().flush().ok();
    for (seed_idx, &base_seed) in BASE_SEEDS.iter().enumerate() {
        for &shape in SHAPES {
            let acc = run_one(
                shape.0,
                shape.1,
                N_PATCHES,
                &train_imgs_v,
                train_lbls,
                &test_imgs_v,
                test_lbls,
                base_seed,
            );
            results.entry(shape).or_insert_with(Vec::new).push(acc);
            print!(".");
            std::io::stdout().flush().ok();
        }
        println!(" seed {} done ({} of {})", base_seed, seed_idx + 1, N_SEEDS);
    }
    println!();

    // Per-shape statistics
    println!(
        "=== Per-shape statistics (N={}, n={} seeds) ===",
        N_PATCHES, N_SEEDS
    );
    println!(
        "{:>5} {:>10}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}",
        "shape", "patch_px", "mean %", "std %", "sem %", "min %", "max %"
    );
    println!(
        "{:->5} {:->10}--{:->9}--{:->9}--{:->9}--{:->9}--{:->9}",
        "", "", "", "", "", "", ""
    );
    for &shape in SHAPES {
        let xs: Vec<f64> = results[&shape].iter().map(|&v| v as f64 * 100.0).collect();
        let s = SampleStats::from(&xs);
        let area = shape.0 * shape.1;
        println!(
            "{:>2}x{:<2} {:>10}  {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}",
            shape.0, shape.1, area, s.mean, s.std, s.sem, s.min, s.max
        );
    }
    println!();

    // Paired mirror comparisons
    println!("=== Paired comparisons (wide minus tall) ===");
    println!(
        "{:>5}  {:>5}   {:>9}  {:>9}  {:>9}  {:>7}  {:>7}  {:>11}  {:>4}",
        "wide", "tall", "Δ %", "sd_Δ %", "se_Δ %", "t", "d_z", "effect", "sig"
    );
    println!(
        "{:->5}--{:->5}---{:->9}--{:->9}--{:->9}--{:->7}--{:->7}--{:->11}--{:->4}",
        "", "", "", "", "", "", "", "", ""
    );
    for &(wide, tall) in PAIRS {
        let a: Vec<f64> = results[&wide].iter().map(|&v| v as f64 * 100.0).collect();
        let b: Vec<f64> = results[&tall].iter().map(|&v| v as f64 * 100.0).collect();
        let p = PairedComparison::from(&a, &b);
        println!(
            "{:>2}x{:<2}  {:>2}x{:<2}   {:>+8.3}  {:>8.3}  {:>8.3}  {:>+7.2}  {:>+7.2}  {:>11}  {:>4}",
            wide.0,
            wide.1,
            tall.0,
            tall.1,
            p.mean_diff,
            p.sd_diff,
            p.se_diff,
            p.t,
            p.d_z,
            cohen_d_label(p.d_z),
            p.sig
        );
    }
    println!();
    println!("Significance (paired t, normal approx): ns |t|<1.96, * <2.58, ** <3.29, *** ≥3.29");
    println!(
        "Cohen's d_z magnitude: trivial <0.2, small <0.5, medium <0.8, large <1.2, very large ≥1.2"
    );
}
