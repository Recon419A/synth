//! Group B, Experiment 4: random local patch features.
//!
//! 32 patches of size 5x5 placed at random positions across the 28x28
//! image. Each patch has random weights (He init) and a bias initialized
//! to 0. Patches are FROZEN — only the downstream linear classifier
//! trains. ReLU on the patch outputs to make them feature *detectors*
//! rather than weighted sums.
//!
//! Tests whether locality + nonlinearity alone — even with random,
//! unlearned filters — clears the 85% information-bottleneck ceiling
//! we hit in B3 with whole-image prototypes.
//!
//! Architecture:
//!   28x28 input -> 32 frozen random patches (5x5, ReLU) -> 10 logits
//!   linear classifier W (10x32) + b (10), softmax + CE, SGD.

use rand::SeedableRng;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngExt};
use synth::data::mnist::MnistDataset;

/// Box-Muller transform: sample one N(0, std).
fn sample_normal(rng: &mut StdRng, std: f32) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-12);
    let u2: f32 = rng.random::<f32>();
    let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
    z * std
}

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const IMG_W: usize = 28;
const TRAIN_SIZE: usize = 50_000;

const N_PATCHES: usize = 32;
const PATCH_SIZE: usize = 5;
const PATCH_AREA: usize = PATCH_SIZE * PATCH_SIZE;

const EPOCHS: usize = 10;
const LR: f32 = 0.1;
const SEED: u64 = 0xB4;

#[derive(Clone)]
struct Patch {
    top: usize,
    left: usize,
    weights: [f32; PATCH_AREA],
    bias: f32,
}

impl Patch {
    /// Apply patch to image, return ReLU(dot(weights, image_patch) + bias).
    fn apply(&self, image: &[f32]) -> f32 {
        let mut s = self.bias;
        for r in 0..PATCH_SIZE {
            let row_start = (self.top + r) * IMG_W + self.left;
            for c in 0..PATCH_SIZE {
                s += self.weights[r * PATCH_SIZE + c] * image[row_start + c];
            }
        }
        if s > 0.0 { s } else { 0.0 }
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
    let mut logits = vec![0.0f32; N_CLASSES];
    for c in 0..N_CLASSES {
        let mut s = b[c];
        for (k, xk) in x.iter().enumerate() {
            s += w[c][k] * xk;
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

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let test_size = test_imgs.len();

    let mut rng = StdRng::seed_from_u64(SEED);

    // === Step 1: random patches (positions and weights) ===
    let max_origin = IMG_W - PATCH_SIZE; // = 23
    let pos_dist = Uniform::new_inclusive(0, max_origin).expect("uniform");
    // He init: N(0, sqrt(2/fan_in)) for ReLU
    let he_std = (2.0 / PATCH_AREA as f32).sqrt();

    let patches: Vec<Patch> = (0..N_PATCHES)
        .map(|_| {
            let top = pos_dist.sample(&mut rng);
            let left = pos_dist.sample(&mut rng);
            let mut weights = [0.0f32; PATCH_AREA];
            for w in weights.iter_mut() {
                *w = sample_normal(&mut rng, he_std);
            }
            Patch {
                top,
                left,
                weights,
                bias: 0.0,
            }
        })
        .collect();

    println!(
        "{} patches @ {}x{}, random positions on {}x{} image",
        N_PATCHES, PATCH_SIZE, PATCH_SIZE, IMG_W, IMG_W
    );
    println!(
        "Total patch params: {}  (vs. B3's 7840 in 10 frozen prototypes)",
        N_PATCHES * (PATCH_AREA + 1)
    );

    // === Step 2: precompute features ===
    println!(
        "Precomputing patch features for {} train + {} test images...",
        TRAIN_SIZE, test_size
    );
    let train_feats: Vec<Vec<f32>> = train_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();
    let test_feats: Vec<Vec<f32>> = test_imgs
        .iter()
        .map(|img| featurize(img, &patches))
        .collect();

    // Sanity: how many patches are firing per image on average?
    let total_firing: usize = train_feats
        .iter()
        .map(|f| f.iter().filter(|&&v| v > 0.0).count())
        .sum();
    let avg_firing = total_firing as f32 / TRAIN_SIZE as f32;
    println!(
        "Average patches firing per image: {:.1} / {}",
        avg_firing, N_PATCHES
    );

    // === Step 3: linear softmax classifier on top, online SGD ===
    let mut w: Vec<Vec<f32>> = vec![vec![0.0f32; N_PATCHES]; N_CLASSES];
    let mut b: Vec<f32> = vec![0.0f32; N_CLASSES];

    let mut order: Vec<usize> = (0..TRAIN_SIZE).collect();
    let mut best_test = 0.0f32;
    for epoch in 0..EPOCHS {
        order.shuffle(&mut rng);

        let mut epoch_correct = 0usize;
        for &i in &order {
            let x = &train_feats[i];
            let y = train_lbls[i] as usize;

            // forward
            let mut logits = vec![0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for (k, xk) in x.iter().enumerate() {
                    s += w[c][k] * xk;
                }
                logits[c] = s;
            }
            let pred = argmax(&logits);
            if pred == y {
                epoch_correct += 1;
            }

            // softmax + CE gradient
            let mut probs = logits.clone();
            softmax(&mut probs);
            for c in 0..N_CLASSES {
                let g = probs[c] - if c == y { 1.0 } else { 0.0 };
                for (k, xk) in x.iter().enumerate() {
                    w[c][k] -= LR * g * xk;
                }
                b[c] -= LR * g;
            }
        }

        let train_acc = epoch_correct as f32 / TRAIN_SIZE as f32;
        let test_acc = test_accuracy(&test_feats, test_lbls, &w, &b);
        if test_acc > best_test {
            best_test = test_acc;
        }
        println!(
            "Epoch {:>2}: train={:.2}%  test={:.2}%  (best test={:.2}%)",
            epoch + 1,
            train_acc * 100.0,
            test_acc * 100.0,
            best_test * 100.0
        );
    }

    // === Final eval with confusion matrix ===
    let mut confusion = [[0u32; N_CLASSES]; N_CLASSES];
    let mut correct = 0usize;
    for (x, &lbl) in test_feats.iter().zip(test_lbls) {
        let pred = predict(x, &w, &b);
        let t = lbl as usize;
        confusion[t][pred] += 1;
        if pred == t {
            correct += 1;
        }
    }
    let acc = correct as f32 / test_size as f32;
    println!(
        "\nFinal: {:.2}% ({}/{})  (best across epochs: {:.2}%)",
        acc * 100.0,
        correct,
        test_size,
        best_test * 100.0
    );

    println!("\nPer-class accuracy:");
    for t in 0..N_CLASSES {
        let row_total: u32 = confusion[t].iter().sum();
        let row_correct = confusion[t][t];
        println!(
            "  {}: {:>5.1}% ({}/{})",
            t,
            100.0 * row_correct as f32 / row_total.max(1) as f32,
            row_correct,
            row_total
        );
    }

    println!("\nConfusion matrix (rows=true, cols=predicted):");
    print!("     ");
    for c in 0..N_CLASSES {
        print!("{:>5}", c);
    }
    println!();
    for t in 0..N_CLASSES {
        print!("{:>3}: ", t);
        for p in 0..N_CLASSES {
            print!("{:>5}", confusion[t][p]);
        }
        println!();
    }
}
