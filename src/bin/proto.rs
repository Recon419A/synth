//! Group B, Experiment 1: prototype matcher.
//!
//! For each digit class, compute the mean training image. Classify a test
//! image by taking dot products against all 10 prototypes and picking the
//! argmax. Pure template matching, no learning beyond the mean computation.
//!
//! Calibration baseline: tells us how much signal the raw dot-product
//! "neuron" carries before any learning, which sets the floor for any
//! patch-matcher work that follows.

use synth::data::mnist::MnistDataset;

const TRAIN_IMAGES: &str = "data/train-images-idx3-ubyte";
const TRAIN_LABELS: &str = "data/train-labels-idx1-ubyte";
const N_CLASSES: usize = 10;
const IMG_SIZE: usize = 784;
const TRAIN_SIZE: usize = 50_000;

fn main() {
    let data = MnistDataset::load(TRAIN_IMAGES, TRAIN_LABELS).expect("failed to load MNIST");
    assert_eq!(data.images.len(), 60_000);

    let (train_imgs, test_imgs) = data.images.split_at(TRAIN_SIZE);
    let (train_lbls, test_lbls) = data.labels.split_at(TRAIN_SIZE);
    let test_size = test_imgs.len();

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

    let mut correct = 0usize;
    let mut confusion = [[0u32; N_CLASSES]; N_CLASSES];
    let mut score_sum = [[0.0f32; N_CLASSES]; N_CLASSES];
    let mut score_count = [0u32; N_CLASSES];

    for (img, &lbl) in test_imgs.iter().zip(test_lbls) {
        let mut scores = [0.0f32; N_CLASSES];
        for c in 0..N_CLASSES {
            let mut s = 0.0;
            for i in 0..IMG_SIZE {
                s += prototypes[c][i] * img[i];
            }
            scores[c] = s;
        }
        let pred = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let true_c = lbl as usize;
        confusion[true_c][pred] += 1;
        score_count[true_c] += 1;
        for c in 0..N_CLASSES {
            score_sum[true_c][c] += scores[c];
        }
        if pred == true_c {
            correct += 1;
        }
    }

    let acc = correct as f32 / test_size as f32;
    println!("Prototype matcher (raw dot product)");
    println!("Train: {} images   Test: {} images", TRAIN_SIZE, test_size);
    println!(
        "Accuracy: {:.2}% ({}/{})\n",
        acc * 100.0,
        correct,
        test_size
    );

    println!("Confusion matrix (rows = true, cols = predicted):");
    print!("     ");
    for c in 0..N_CLASSES {
        print!("{:>6}", c);
    }
    println!();
    for t in 0..N_CLASSES {
        print!("{:>3}: ", t);
        for p in 0..N_CLASSES {
            print!("{:>6}", confusion[t][p]);
        }
        let row_total: u32 = confusion[t].iter().sum();
        let row_correct = confusion[t][t];
        println!(
            "    {:>5.1}%",
            100.0 * row_correct as f32 / row_total as f32
        );
    }

    println!("\nMean dot-product score (rows = true class, cols = prototype):");
    print!("     ");
    for c in 0..N_CLASSES {
        print!("{:>7}", c);
    }
    println!();
    for t in 0..N_CLASSES {
        print!("{:>3}: ", t);
        let n = score_count[t] as f32;
        for c in 0..N_CLASSES {
            print!(" {:>6.3}", score_sum[t][c] / n);
        }
        println!();
    }

    println!("\nPrototype self-similarity (diag) vs. nearest off-diagonal:");
    for t in 0..N_CLASSES {
        let n = score_count[t] as f32;
        let self_score = score_sum[t][t] / n;
        let (worst_c, worst_score) = (0..N_CLASSES)
            .filter(|&c| c != t)
            .map(|c| (c, score_sum[t][c] / n))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let margin = self_score - worst_score;
        println!(
            "  class {}: self={:.3}  nearest={} ({:.3})  margin={:+.3}",
            t, self_score, worst_c, worst_score, margin
        );
    }
}
