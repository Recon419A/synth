//! Group B, calibration: where does each task sit on the difficulty curve?
//!
//! Trained 5x5 patches at N ∈ {80, 320} on a set of tasks ranging from
//! single-dataset (10 or 47 classes) to mixed (20-77 classes). One seed
//! per cell is enough to see the difficulty landscape — we'll use multi-
//! seed for actual hypothesis tests later.
//!
//! Goal: identify the task(s) where ~few hundred patches give ~92%
//! accuracy, leaving headroom to detect architectural differences.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use synth::data::mixed::{DatasetKind, DatasetSplit};

const IMG_W: usize = 28;
const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;
const PATCH_COUNTS: &[usize] = &[80, 320];
const EPOCHS: usize = 10;
const LR: f32 = 0.05;
const SEED: u64 = 0xC0;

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
    n_patches: usize,
    n_classes: usize,
    train_imgs: &[Vec<f32>],
    train_lbls: &[u32],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u32],
    base_seed: u64,
) -> f32 {
    let mut rng = StdRng::seed_from_u64(base_seed);
    let pos_dist = Uniform::new_inclusive(0, IMG_W - PATCH_SIZE).expect("uniform");
    let he_std_p = (2.0 / PATCH_AREA as f32).sqrt();
    let he_std_h = (2.0 / n_patches as f32).sqrt();

    let mut patches: Vec<Patch> = (0..n_patches)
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

    let mut w: Vec<Vec<f32>> = (0..n_classes)
        .map(|_| {
            (0..n_patches)
                .map(|_| sample_normal(&mut rng, he_std_h))
                .collect()
        })
        .collect();
    let mut b: Vec<f32> = vec![0.0f32; n_classes];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best = 0.0f32;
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
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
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
            for c in 0..n_classes {
                let g = dlogit[c];
                for k in 0..n_patches {
                    da[k] += w[c][k] * g;
                }
            }
            for c in 0..n_classes {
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
            let mut logits = vec![0.0f32; n_classes];
            for c in 0..n_classes {
                let mut s = b[c];
                for k in 0..n_patches {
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
    let tasks: Vec<Vec<DatasetKind>> = vec![
        vec![DatasetKind::Mnist],
        vec![DatasetKind::FashionMnist],
        vec![DatasetKind::Kmnist],
        vec![DatasetKind::EmnistBalanced],
        vec![DatasetKind::Mnist, DatasetKind::FashionMnist],
        vec![DatasetKind::Mnist, DatasetKind::Kmnist],
        vec![DatasetKind::Kmnist, DatasetKind::FashionMnist],
        vec![
            DatasetKind::Mnist,
            DatasetKind::FashionMnist,
            DatasetKind::Kmnist,
        ],
        vec![
            DatasetKind::Mnist,
            DatasetKind::FashionMnist,
            DatasetKind::Kmnist,
            DatasetKind::EmnistBalanced,
        ],
    ];

    println!("Task difficulty calibration: trained 5x5 patches");
    println!(
        "LR={}  Epochs={}  Seed=0x{:X}  N ∈ {:?}",
        LR, EPOCHS, SEED, PATCH_COUNTS
    );
    println!();
    println!(
        "{:>32}  {:>9}  {:>9}  {:>10}  {:>10}",
        "task", "classes", "train_n", "N=80 acc%", "N=320 acc%"
    );
    println!(
        "{:->32}--{:->9}--{:->9}--{:->10}--{:->10}",
        "", "", "", "", ""
    );

    use std::io::Write;
    for kinds in &tasks {
        let split = DatasetSplit::load(kinds, 5.0 / 6.0).expect("load");
        print!(
            "{:>32}  {:>9}  {:>9}  ",
            split.task_label(),
            split.n_classes,
            split.train_images.len()
        );
        std::io::stdout().flush().ok();
        for &n in PATCH_COUNTS {
            let acc = run_one(
                n,
                split.n_classes,
                &split.train_images,
                &split.train_labels,
                &split.test_images,
                &split.test_labels,
                SEED,
            );
            print!("{:>9.2}%  ", acc * 100.0);
            std::io::stdout().flush().ok();
        }
        println!();
    }
}
