//! Group B, Experiment 3: prototype features → trained discriminator.
//!
//! Use the 10 cosine-similarity scores from B2 as the *features* of a
//! single hidden layer, then train a small softmax classifier on top of
//! them. Tests whether the prototypes are useful as fixed features once
//! you let downstream learn what to do with them, vs. the naive argmax.
//!
//! Architecture:
//!   784 input -> 10 frozen "prototype nodes" (cosine sim) -> 10 logits
//!   linear classifier W (10x10) + b (10), softmax + CE loss, SGD.
//!
//! If 83.5% (B2 argmax) was a useful floor, this should clear it
//! comfortably — argmax throws away calibration information that a
//! learned linear head can exploit.

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use synth::data::mnist::MnistDataset;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const N_FEATURES: usize = 10;
const IMG_SIZE: usize = 784;
const TRAIN_SIZE: usize = 50_000;
const EPOCHS: usize = 5;
const LR: f32 = 0.5;
const SEED: u64 = 0xB3;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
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

fn argmax(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

fn featurize(image: &[f32], protos: &[Vec<f32>], proto_norms: &[f32]) -> [f32; N_FEATURES] {
    let img_n = norm(image).max(1e-8);
    let mut feats = [0.0f32; N_FEATURES];
    for c in 0..N_FEATURES {
        feats[c] = dot(&protos[c], image) / (proto_norms[c] * img_n);
    }
    feats
}

fn predict(
    x: &[f32; N_FEATURES],
    w: &[[f32; N_FEATURES]; N_CLASSES],
    b: &[f32; N_CLASSES],
) -> usize {
    let mut logits = [0.0f32; N_CLASSES];
    for c in 0..N_CLASSES {
        let mut s = b[c];
        for k in 0..N_FEATURES {
            s += w[c][k] * x[k];
        }
        logits[c] = s;
    }
    argmax(&logits)
}

fn test_accuracy(
    feats: &[[f32; N_FEATURES]],
    labels: &[u8],
    w: &[[f32; N_FEATURES]; N_CLASSES],
    b: &[f32; N_CLASSES],
) -> f32 {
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

    // === Step 1: compute prototypes from training set ===
    let mut prototypes = vec![vec![0.0f32; IMG_SIZE]; N_CLASSES];
    let mut counts = vec![0usize; N_CLASSES];
    for (img, &lbl) in train_imgs.iter().zip(train_lbls) {
        let c = lbl as usize;
        for i in 0..IMG_SIZE {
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
    let proto_norms: Vec<f32> = prototypes.iter().map(|p| norm(p)).collect();

    // === Step 2: precompute features (frozen prototype layer) ===
    println!(
        "Precomputing prototype features for {} train + {} test images...",
        TRAIN_SIZE, test_size
    );
    let train_feats: Vec<[f32; N_FEATURES]> = train_imgs
        .iter()
        .map(|img| featurize(img, &prototypes, &proto_norms))
        .collect();
    let test_feats: Vec<[f32; N_FEATURES]> = test_imgs
        .iter()
        .map(|img| featurize(img, &prototypes, &proto_norms))
        .collect();

    // === Step 3: linear softmax classifier on top, online SGD ===
    let mut w = [[0.0f32; N_FEATURES]; N_CLASSES];
    let mut b = [0.0f32; N_CLASSES];

    let mut rng = StdRng::seed_from_u64(SEED);
    let mut order: Vec<usize> = (0..TRAIN_SIZE).collect();

    for epoch in 0..EPOCHS {
        order.shuffle(&mut rng);

        let mut epoch_correct = 0usize;
        for &i in &order {
            let x = &train_feats[i];
            let y = train_lbls[i] as usize;

            // forward
            let mut logits = [0.0f32; N_CLASSES];
            for c in 0..N_CLASSES {
                let mut s = b[c];
                for k in 0..N_FEATURES {
                    s += w[c][k] * x[k];
                }
                logits[c] = s;
            }
            let pred = argmax(&logits);
            if pred == y {
                epoch_correct += 1;
            }

            // softmax + CE gradient: dL/dlogits = softmax - one_hot
            let mut probs = logits;
            softmax(&mut probs);
            for c in 0..N_CLASSES {
                let g = probs[c] - if c == y { 1.0 } else { 0.0 };
                for k in 0..N_FEATURES {
                    w[c][k] -= LR * g * x[k];
                }
                b[c] -= LR * g;
            }
        }

        let train_acc = epoch_correct as f32 / TRAIN_SIZE as f32;
        let test_acc = test_accuracy(&test_feats, test_lbls, &w, &b);
        println!(
            "Epoch {}: train={:.2}%  test={:.2}%",
            epoch + 1,
            train_acc * 100.0,
            test_acc * 100.0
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
    println!("\nFinal: {:.2}% ({}/{})", acc * 100.0, correct, test_size);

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

    println!("\nLearned weights W (rows=class, cols=prototype feature):");
    print!("       ");
    for c in 0..N_FEATURES {
        print!("{:>7}", c);
    }
    println!();
    for r in 0..N_CLASSES {
        print!("  {} : ", r);
        for k in 0..N_FEATURES {
            print!(" {:>+6.2}", w[r][k]);
        }
        println!("    b={:+.2}", b[r]);
    }
}
