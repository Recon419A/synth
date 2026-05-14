//! Group B, Experiment 5: prototype-slice features.
//!
//! Hybrid of B3 (whole-image prototype features) and B4 (random local
//! patches). Instead of a random 5x5 patch, copy 5x5 slices *from the
//! class-mean prototype images* — so each patch is a literal local
//! template from an "ideal digit." Sweep the number of slices per class
//! to see how accuracy scales.
//!
//! For each class c and slice index i:
//!   pick a random (top, left) position in [0..23]x[0..23],
//!   patch_weights = prototype[c][top..top+5, left..left+5] (raw copy)
//!   patch is applied to test images via cosine similarity at that
//!   same (top, left).
//!
//! This isolates the "local + meaningful" condition: B4 was local but
//! random (67%), B3 was meaningful but global (85%). B5 is both.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use synth::data::mnist::MnistDataset;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const IMG_W: usize = 28;
const TRAIN_SIZE: usize = 50_000;

const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;

const SLICES_PER_CLASS_SWEEP: &[usize] = &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64];

const EPOCHS: usize = 10;
const LR: f32 = 0.1;
const SEED: u64 = 0xB5;

#[derive(Clone)]
struct Patch {
    top: usize,
    left: usize,
    weights: [f32; PATCH_AREA],
    weight_norm: f32,
}

impl Patch {
    fn from_prototype_slice(top: usize, left: usize, prototype: &[f32]) -> Self {
        let mut weights = [0.0f32; PATCH_AREA];
        for r in 0..PATCH_SIZE {
            let row_start = (top + r) * IMG_W + left;
            for c in 0..PATCH_SIZE {
                weights[r * PATCH_SIZE + c] = prototype[row_start + c];
            }
        }
        let weight_norm = weights.iter().map(|w| w * w).sum::<f32>().sqrt().max(1e-8);
        Patch {
            top,
            left,
            weights,
            weight_norm,
        }
    }

    /// Cosine similarity with the image's patch at this location.
    fn apply(&self, image: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut img_sq = 0.0f32;
        for r in 0..PATCH_SIZE {
            let row_start = (self.top + r) * IMG_W + self.left;
            for c in 0..PATCH_SIZE {
                let pv = self.weights[r * PATCH_SIZE + c];
                let iv = image[row_start + c];
                dot += pv * iv;
                img_sq += iv * iv;
            }
        }
        let img_norm = img_sq.sqrt().max(1e-8);
        dot / (self.weight_norm * img_norm)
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

fn featurize(image: &[f32], patches: &[Patch]) -> Vec<f32> {
    patches.iter().map(|p| p.apply(image)).collect()
}

fn predict(x: &[f32], w: &[Vec<f32>], b: &[f32]) -> usize {
    let n_feat = x.len();
    let mut logits = vec![0.0f32; N_CLASSES];
    for c in 0..N_CLASSES {
        let mut s = b[c];
        for k in 0..n_feat {
            s += w[c][k] * x[k];
        }
        logits[c] = s;
    }
    argmax(&logits)
}

fn test_accuracy(feats: &[Vec<f32>], labels: &[u8], w: &[Vec<f32>], b: &[f32]) -> f32 {
    let mut correct = 0usize;
    for (x, &lbl) in feats.iter().zip(labels) {
        if predict(x, w, b) == lbl as usize {
            correct += 1;
        }
    }
    correct as f32 / feats.len() as f32
}

fn run_one(
    n_slices_per_class: usize,
    prototypes: &[Vec<f32>],
    train_imgs: &[Vec<f32>],
    train_lbls: &[u8],
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    base_seed: u64,
) -> (f32, f32, usize) {
    let n_features = N_CLASSES * n_slices_per_class;
    let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(n_slices_per_class as u64));

    let max_origin = IMG_W - PATCH_SIZE;
    let pos_dist = Uniform::new_inclusive(0, max_origin).expect("uniform");

    let mut patches: Vec<Patch> = Vec::with_capacity(n_features);
    for c in 0..N_CLASSES {
        for _ in 0..n_slices_per_class {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            patches.push(Patch::from_prototype_slice(top, left, &prototypes[c]));
        }
    }

    let train_feats: Vec<Vec<f32>> = train_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();
    let test_feats: Vec<Vec<f32>> = test_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();

    let mut w: Vec<Vec<f32>> = vec![vec![0.0f32; n_features]; N_CLASSES];
    let mut b: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..train_imgs.len()).collect();
    let mut best_test = 0.0f32;
    let mut final_test = 0.0f32;

    for _ in 0..EPOCHS {
        order.shuffle(&mut rng);
        for &i in &order {
            let x = &train_feats[i];
            let y = train_lbls[i] as usize;

            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for k in 0..n_features {
                    s += w[c][k] * x[k];
                }
                logits[c] = s;
            }

            let mut probs = logits.clone();
            softmax(&mut probs);
            for c in 0..N_CLASSES {
                let g = probs[c] - if c == y { 1.0 } else { 0.0 };
                for k in 0..n_features {
                    w[c][k] -= LR * g * x[k];
                }
                b[c] -= LR * g;
            }
        }

        let test_acc = test_accuracy(&test_feats, test_lbls, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
        final_test = test_acc;
    }

    (final_test, best_test, n_features)
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs_all, test_imgs_all) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls_all, test_lbls_all) = data.labels.split_at(TRAIN_SIZE);

    // Compute prototypes once
    let mut prototypes = vec![vec![0.0f32; IMG_W * IMG_W]; N_CLASSES];
    let mut counts = vec![0usize; N_CLASSES];
    for (img, &lbl) in train_imgs_all.iter().zip(train_lbls_all) {
        let c = lbl as usize;
        for i in 0..(IMG_W * IMG_W) {
            prototypes[c][i] += img[i];
        }
        counts[c] += 1;
    }
    for c in 0..N_CLASSES {
        let n = counts[c] as f32;
        for v in prototypes[c].iter_mut() {
            *v /= n;
        }
    }

    println!(
        "Sweep: prototype-slice patches at {}x{}",
        PATCH_SIZE, PATCH_SIZE
    );
    println!(
        "{:>8} {:>10} {:>10} {:>10}",
        "N/class", "features", "final %", "best %"
    );

    let train_imgs: Vec<Vec<f32>> = train_imgs_all.to_vec();
    let test_imgs: Vec<Vec<f32>> = test_imgs_all.to_vec();

    for &n_slices in SLICES_PER_CLASS_SWEEP {
        let (final_acc, best_acc, n_feat) = run_one(
            n_slices,
            &prototypes,
            &train_imgs,
            train_lbls_all,
            &test_imgs,
            test_lbls_all,
            SEED,
        );
        println!(
            "{:>8} {:>10} {:>9.2}% {:>9.2}%",
            n_slices,
            n_feat,
            final_acc * 100.0,
            best_acc * 100.0
        );
    }
}
