//! Group B, B31: per-pixel class-discriminability and its spatial structure.
//!
//! B27 showed simple pairwise pixel correlation doesn't predict the locality
//! sign flip between MNIST (spatial wins) and KMNIST (indexed wins). This
//! probe is more targeted: for each pixel position, compute an F-like ratio
//! of between-class variance to within-class variance — a measure of how
//! class-discriminative that pixel is. Then look at the spatial structure
//! of this discriminability map.
//!
//! Hypothesis: MNIST/EMNIST have *spatially clustered* high-discriminability
//! regions (specific pixels matter a lot, and they cluster). KMNIST has
//! discriminability *spread more evenly* across pixels. Spatial 5×5 patches
//! benefit from clustering (one patch can capture a high-discrimination
//! cluster); random-index "patches" benefit from spreading (sampling many
//! mid-discrimination pixels).
//!
//! Reports:
//! - Total discriminability (sum of F-like ratios across pixels)
//! - Std of discriminability across pixels (concentration measure)
//! - Top-K (K=25) discriminability — what would the best fixed pixels score?
//! - Spatial autocorrelation of the discriminability map

use synth::data::mixed::{DatasetKind, DatasetSplit};

const IMG_W: usize = 28;
const IMG_SIZE: usize = IMG_W * IMG_W;
const TOP_K: usize = 25;

fn class_discriminability(images: &[Vec<f32>], labels: &[u32], n_classes: usize) -> Vec<f64> {
    // Per-pixel: between-class-var / within-class-var
    let mut sum_per_class = vec![vec![0.0f64; n_classes]; IMG_SIZE];
    let mut sum_sq_per_class = vec![vec![0.0f64; n_classes]; IMG_SIZE];
    let mut count_per_class = vec![0u64; n_classes];

    for (img, &lbl) in images.iter().zip(labels) {
        let c = lbl as usize;
        count_per_class[c] += 1;
        for i in 0..IMG_SIZE {
            let x = img[i] as f64;
            sum_per_class[i][c] += x;
            sum_sq_per_class[i][c] += x * x;
        }
    }

    let total: u64 = count_per_class.iter().sum();
    let total_f = total as f64;

    (0..IMG_SIZE)
        .map(|i| {
            // Class means
            let mut grand_sum = 0.0f64;
            let mut means = vec![0.0f64; n_classes];
            for c in 0..n_classes {
                if count_per_class[c] > 0 {
                    means[c] = sum_per_class[i][c] / count_per_class[c] as f64;
                    grand_sum += sum_per_class[i][c];
                }
            }
            let grand_mean = grand_sum / total_f;
            // Between-class variance (weighted by class size)
            let mut between = 0.0f64;
            for c in 0..n_classes {
                if count_per_class[c] > 0 {
                    let d = means[c] - grand_mean;
                    between += count_per_class[c] as f64 * d * d;
                }
            }
            between /= total_f;
            // Within-class variance (pooled, weighted)
            let mut within = 0.0f64;
            for c in 0..n_classes {
                if count_per_class[c] > 0 {
                    let mc = means[c];
                    // sum_sq - n * mean^2 = within-class SS
                    let ss = sum_sq_per_class[i][c] - count_per_class[c] as f64 * mc * mc;
                    within += ss;
                }
            }
            within /= total_f;
            // F-like: between / within
            between / (within + 1e-9)
        })
        .collect()
}

/// Spatial autocorrelation: Pearson r between the discriminability map
/// at offset (dr, dc), pooled over all valid positions.
fn spatial_autocorr(map: &[f64], dr: i32, dc: i32) -> f64 {
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_yy = 0.0;
    let mut sum_xy = 0.0;
    let mut n = 0u64;
    for r in 0..IMG_W as i32 {
        let r2 = r + dr;
        if r2 < 0 || r2 >= IMG_W as i32 {
            continue;
        }
        for c in 0..IMG_W as i32 {
            let c2 = c + dc;
            if c2 < 0 || c2 >= IMG_W as i32 {
                continue;
            }
            let x = map[(r as usize) * IMG_W + (c as usize)];
            let y = map[(r2 as usize) * IMG_W + (c2 as usize)];
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_yy += y * y;
            sum_xy += x * y;
            n += 1;
        }
    }
    let nf = n as f64;
    let mean_x = sum_x / nf;
    let mean_y = sum_y / nf;
    let var_x = sum_xx / nf - mean_x * mean_x;
    let var_y = sum_yy / nf - mean_y * mean_y;
    let cov = sum_xy / nf - mean_x * mean_y;
    cov / (var_x.sqrt() * var_y.sqrt() + 1e-12)
}

fn main() {
    let datasets = [
        (DatasetKind::Mnist, "spatial wins +0.6-0.9 ***"),
        (DatasetKind::FashionMnist, "null"),
        (DatasetKind::Kmnist, "indexed wins -1.2 ***"),
        (DatasetKind::EmnistBalanced, "spatial wins +1.0 ***"),
    ];

    println!("Per-pixel class-discriminability (F-like ratio) and spatial structure");
    println!();
    println!(
        "{:>12}  {:>9}  {:>9}  {:>9}  {:>9}  {:>10}  {:>10}  {:>10}  {:>9}",
        "dataset",
        "total F",
        "max F",
        "mean F",
        "std F",
        "top-25 F",
        "autoc d=1",
        "autoc d=2",
        "autoc d=5"
    );
    println!(
        "{:->12}--{:->9}--{:->9}--{:->9}--{:->9}--{:->10}--{:->10}--{:->10}--{:->9}",
        "", "", "", "", "", "", "", "", ""
    );

    for (kind, locality_note) in datasets {
        let split = DatasetSplit::load(&[kind], 1.0).expect("load");
        // Subsample for speed if needed
        let n_use = 10000.min(split.train_images.len());
        let imgs = &split.train_images[..n_use];
        let lbls = &split.train_labels[..n_use];

        let map = class_discriminability(imgs, lbls, split.n_classes);
        let total: f64 = map.iter().sum();
        let max = map.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mean = total / map.len() as f64;
        let var: f64 = map.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / map.len() as f64;
        let std = var.sqrt();
        let mut sorted = map.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let top_k_sum: f64 = sorted.iter().take(TOP_K).sum();
        let ac1 = spatial_autocorr(&map, 0, 1);
        let ac2 = spatial_autocorr(&map, 0, 2);
        let ac5 = spatial_autocorr(&map, 0, 5);

        println!(
            "{:>12}  {:>9.3}  {:>9.4}  {:>9.4}  {:>9.4}  {:>10.3}  {:>10.4}  {:>10.4}  {:>9.4}",
            kind.short_name(),
            total,
            max,
            mean,
            std,
            top_k_sum,
            ac1,
            ac2,
            ac5
        );
        println!("              [locality: {}]", locality_note);
    }
}
