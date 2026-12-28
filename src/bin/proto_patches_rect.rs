//! Group B, Experiment 9: rectangular patches.
//!
//! Curveball — does aspect ratio matter? Pick a tight set of (height,
//! width) shapes including square baselines and matched-param-count
//! rectangular pairs (mirror images horizontal/vertical), train at two
//! N values, see if a picture or surprise emerges.
//!
//! Convention: height = row span, width = column span.
//!   3x7 = 3 rows × 7 cols = "wide" (horizontal band)
//!   7x3 = 7 rows × 3 cols = "tall" (vertical band)
//!
//! Same architecture and training as B7/B8 (trained patches, random
//! He init, ReLU, linear discriminator, online SGD lr=0.05, 10 epochs).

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

// Shapes ordered roughly by parameter count
const SHAPES: &[(usize, usize)] = &[
    // ~16-21 params: low capacity, asymmetric pairs
    (4, 4), // 16  square
    (3, 7), // 21  wide
    (7, 3), // 21  tall
    // ~24-27 params: mid capacity
    (4, 6), // 24  mild wide
    (6, 4), // 24  mild tall
    (5, 5), // 25  square baseline
    (3, 9), // 27  extreme wide
    (9, 3), // 27  extreme tall
    // ~35-36 params: high capacity
    (6, 6), // 36  square baseline
    (5, 7), // 35  wide
    (7, 5), // 35  tall
];
const PATCH_COUNTS: &[usize] = &[160, 320];

const EPOCHS: usize = 10;
const LR: f32 = 0.05;
const SEED: u64 = 0xB9;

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
    weights: Vec<f32>, // length = height * width, row-major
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

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);

    let train_imgs_v: Vec<Vec<f32>> = train_imgs.to_vec();
    let test_imgs_v: Vec<Vec<f32>> = test_imgs.to_vec();

    println!("Rectangular patch sweep: trained patches, random init, backprop");
    println!("LR={}  Epochs={}  Seed=0x{:X}", LR, EPOCHS, SEED);
    println!();

    println!(
        "{:>6} {:>10}  {}",
        "shape",
        "patch px",
        PATCH_COUNTS
            .iter()
            .map(|n| format!("N={:<4} (params)  ", n))
            .collect::<String>()
    );
    let dash_len = PATCH_COUNTS.len() * 23;
    let dashes: String = "-".repeat(dash_len);
    println!("{:->6} {:->10}--{}", "", "", dashes);

    use std::io::Write;
    for &(h, w_dim) in SHAPES {
        let area = h * w_dim;
        print!("{:>3}x{:<2} {:>10}  ", h, w_dim, area);
        for &n in PATCH_COUNTS {
            let acc = run_one(
                h,
                w_dim,
                n,
                &train_imgs_v,
                train_lbls,
                &test_imgs_v,
                test_lbls,
                SEED,
            );
            let total = n * area + N_CLASSES * (n + 1) + n;
            print!("{:>5.2}% ({:>5}p)  ", acc * 100.0, total);
            std::io::stdout().flush().ok();
        }
        println!();
    }
}
