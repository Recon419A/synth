//! Group B, Experiment 8: patch size vs. parameter efficiency.
//!
//! Same architecture and training regime as B7 (trained patches, random
//! He init, ReLU, linear discriminator, online SGD), but sweeps both
//! patch size and patch count. For each (size, count) we report total
//! patch parameters and best test accuracy across epochs.
//!
//! Question: is 5x5 the right scale, or is 3x3 / 7x7 more parameter-
//! efficient? The total-params axis lets us compare "spend X parameters
//! on patches" across all five size choices.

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

const PATCH_SIZES: &[usize] = &[3, 4, 5, 6, 7];
const PATCH_COUNTS: &[usize] = &[32, 80, 160, 320, 640];

const EPOCHS: usize = 10;
const LR: f32 = 0.05;
const SEED: u64 = 0xB8;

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
    weights: Vec<f32>, // length = size * size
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

fn run_one(
    patch_size: usize,
    n_patches: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> f32 {
    let patch_area = patch_size * patch_size;
    let mut rng = StdRng::seed_from_u64(
        base_seed
            .wrapping_add((patch_size as u64) * 100003)
            .wrapping_add(n_patches as u64),
    );

    let max_origin = IMG_W - patch_size;
    let pos_dist = Uniform::new_inclusive(0, max_origin).expect("uniform");
    let he_std = (2.0 / patch_area as f32).sqrt();

    let mut patches: Vec<Patch> = (0..n_patches)
        .map(|_| {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            let weights: Vec<f32> = (0..patch_area)
                .map(|_| sample_normal(&mut rng, he_std))
                .collect();
            Patch {
                top,
                left,
                size: patch_size,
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

    best_test
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);

    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!("Patch size sweep: trained patches, random init, backprop");
    println!("LR={}  Epochs={}  Seed=0x{:X}", LR, EPOCHS, SEED);
    println!();

    // Header: accuracy table
    println!("Best test accuracy:");
    print!("{:>8} |", "patches");
    for &s in PATCH_SIZES {
        print!("    {}x{}    ", s, s);
    }
    println!();
    println!("{:->8}-+{:->1$}", "", PATCH_SIZES.len() * 12);
    let mut results: Vec<Vec<(usize, f32)>> = Vec::new(); // [size_idx][count_idx] -> (params, acc)
    for _ in PATCH_SIZES {
        results.push(Vec::with_capacity(PATCH_COUNTS.len()));
    }

    for &n in PATCH_COUNTS {
        print!("{:>8} |", n);
        for (sidx, &s) in PATCH_SIZES.iter().enumerate() {
            let acc = run_one(
                s,
                n,
                &train_imgs_v,
                train_lbls,
                &test_imgs_v,
                test_lbls,
                SEED,
            );
            print!("  {:>6.2}%   ", acc * 100.0);
            let patch_params = n * s * s;
            let head_params = N_CLASSES * (n + 1);
            let total = patch_params + head_params + n; // include patch biases
            results[sidx].push((total, acc));
            // Flush so the table builds incrementally
            use std::io::Write;
            std::io::stdout().flush().ok();
        }
        println!();
    }

    println!();
    println!("Total parameters per (count, size):");
    print!("{:>8} |", "patches");
    for &s in PATCH_SIZES {
        print!("    {}x{}    ", s, s);
    }
    println!();
    println!("{:->8}-+{:->1$}", "", PATCH_SIZES.len() * 12);
    for (cidx, &n) in PATCH_COUNTS.iter().enumerate() {
        print!("{:>8} |", n);
        for sidx in 0..PATCH_SIZES.len() {
            let (params, _) = results[sidx][cidx];
            print!("  {:>7}   ", params);
        }
        println!();
    }

    // Also print a flat (params, accuracy) list per size for plotting/comparison.
    println!();
    println!(
        "Flat (params, accuracy) by size — sorted by params for parameter-efficiency comparison:"
    );
    let mut flat: Vec<(usize, usize, f32)> = Vec::new(); // (size, params, acc)
    for (sidx, &s) in PATCH_SIZES.iter().enumerate() {
        for (params, acc) in &results[sidx] {
            flat.push((s, *params, *acc));
        }
    }
    flat.sort_by_key(|&(_, p, _)| p);
    for (s, p, acc) in flat {
        println!("  {0}x{0}  params={1:>6}  acc={2:>5.2}%", s, p, acc * 100.0);
    }
}
