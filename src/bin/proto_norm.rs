//! Group B, Experiment 2: normalized prototype matcher.
//!
//! B1 hit 65% but with a magnitude-bias pathology — dense prototypes (8, 0)
//! scored high against everything, and class 5 had 0% accuracy because
//! "0" beat "5" on raw ink mass. B2 removes that confound.
//!
//! Three scoring variants reported on the same train/test split:
//!   1. Raw dot product (B1 baseline, for direct comparison)
//!   2. Cosine similarity:      <p, x> / (||p|| * ||x||)
//!   3. Centered + cosine:      same, but each prototype has the global
//!                              mean prototype subtracted first (so each
//!                              prototype encodes "what's distinctive
//!                              about this class" rather than "what's a
//!                              digit at all")

use synth::data::mnist::MnistDataset;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const IMG_SIZE: usize = 784;
const TRAIN_SIZE: usize = 50_000;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

fn argmax(scores: &[f32; N_CLASSES]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0
}

#[derive(Default, Clone, Copy)]
struct Stats {
    correct: usize,
    confusion: [[u32; N_CLASSES]; N_CLASSES],
}

impl Stats {
    fn record(&mut self, true_c: usize, pred: usize) {
        self.confusion[true_c][pred] += 1;
        if pred == true_c {
            self.correct += 1;
        }
    }

    fn report(&self, label: &str, total: usize) {
        let acc = self.correct as f32 / total as f32;
        println!("=== {} ===", label);
        println!("Accuracy: {:.2}% ({}/{})", acc * 100.0, self.correct, total);
        print!("Per-class:");
        for c in 0..N_CLASSES {
            let row_total: u32 = self.confusion[c].iter().sum();
            let row_correct = self.confusion[c][c];
            let pct = 100.0 * row_correct as f32 / row_total.max(1) as f32;
            print!("  {}: {:>4.1}", c, pct);
        }
        println!();
    }
}

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    assert_eq!(data.images.len(), 60_000);

    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let test_size = test_imgs.len();

    // Per-class mean prototypes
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

    // Centered prototypes: subtract the average-of-all-prototypes from each.
    // Captures only what's distinctive about a class vs. the "average digit".
    let mut grand_mean = vec![0.0f32; IMG_SIZE];
    for proto in &prototypes {
        for i in 0..IMG_SIZE {
            grand_mean[i] += proto[i];
        }
    }
    for v in grand_mean.iter_mut() {
        *v /= N_CLASSES as f32;
    }
    let centered: Vec<Vec<f32>> = prototypes
        .iter()
        .map(|p| {
            p.iter()
                .zip(&grand_mean)
                .map(|(pv, mv)| pv - mv)
                .collect()
        })
        .collect();

    let proto_norms: Vec<f32> = prototypes.iter().map(|p| norm(p)).collect();
    let centered_norms: Vec<f32> = centered.iter().map(|p| norm(p)).collect();

    let mut raw = Stats::default();
    let mut cosine = Stats::default();
    let mut centered_cos = Stats::default();

    for (img, &lbl) in test_imgs.iter().zip(test_lbls) {
        let img_n = norm(img).max(1e-8);
        let true_c = lbl as usize;

        let mut raw_s = [0.0f32; N_CLASSES];
        let mut cos_s = [0.0f32; N_CLASSES];
        let mut cen_s = [0.0f32; N_CLASSES];

        for c in 0..N_CLASSES {
            let raw_dot = dot(&prototypes[c], img);
            raw_s[c] = raw_dot;
            cos_s[c] = raw_dot / (proto_norms[c] * img_n);
            cen_s[c] = dot(&centered[c], img) / (centered_norms[c] * img_n);
        }

        raw.record(true_c, argmax(&raw_s));
        cosine.record(true_c, argmax(&cos_s));
        centered_cos.record(true_c, argmax(&cen_s));
    }

    println!(
        "Train: {} images   Test: {} images\n",
        TRAIN_SIZE, test_size
    );

    raw.report("B1: raw dot product (sanity check)", test_size);
    println!();
    cosine.report("B2a: cosine similarity", test_size);
    println!();
    centered_cos.report("B2b: centered prototypes + cosine", test_size);

    // Confusion matrix for the best variant
    println!("\nConfusion matrix for best variant (rows=true, cols=predicted):");
    let best = if centered_cos.correct >= cosine.correct {
        ("B2b: centered+cosine", &centered_cos)
    } else {
        ("B2a: cosine", &cosine)
    };
    println!("[{}]", best.0);
    print!("     ");
    for c in 0..N_CLASSES {
        print!("{:>5}", c);
    }
    println!();
    for t in 0..N_CLASSES {
        print!("{:>3}: ", t);
        for p in 0..N_CLASSES {
            print!("{:>5}", best.1.confusion[t][p]);
        }
        println!();
    }
}
