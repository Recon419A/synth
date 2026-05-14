//! Group B, B27: pixel-correlation statistics across datasets.
//!
//! Direct mechanistic probe of why spatial-locality wins on MNIST/EMNIST
//! but loses on KMNIST. Hypothesis: MNIST/EMNIST have higher Pearson
//! correlation between adjacent pixels (within-stroke smoothness) than
//! KMNIST. If so, 5x5 spatial patches benefit from local-correlation
//! structure that KMNIST lacks.
//!
//! For each dataset, computes:
//! - Average pixel intensity (sanity check)
//! - Per-pixel std (variance over images)
//! - Pearson correlation of adjacent horizontal pairs (r, c) ~ (r, c+1)
//! - Pearson correlation of adjacent vertical pairs (r, c) ~ (r+1, c)
//! - Pearson correlation at distance 2 (r, c) ~ (r, c+2)
//! - Pearson correlation at distance 5 (the patch-edge distance)
//! - Pearson correlation at distance 10 (well beyond patch size)
//!
//! Constant-time given precomputed sums of x, x², x*y over the dataset.
//! Cheap: O(N_images * N_pixels), runs in seconds per dataset.

use synth::data::mixed::{DatasetKind, DatasetSplit};

const IMG_W: usize = 28;
const IMG_SIZE: usize = IMG_W * IMG_W;

/// Pearson r between pixel pairs at given offset (dr, dc), averaged over
/// all valid (r, c) starting positions and all images.
///
/// Computes the *pooled* statistic — concatenate all (x, y) pairs across
/// all valid positions and images, then compute Pearson r once.
fn pooled_correlation(images: &[Vec<f32>], dr: i32, dc: i32) -> f64 {
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_xx = 0.0f64;
    let mut sum_yy = 0.0f64;
    let mut sum_xy = 0.0f64;
    let mut n: u64 = 0;

    for img in images {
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
                let x = img[(r as usize) * IMG_W + (c as usize)] as f64;
                let y = img[(r2 as usize) * IMG_W + (c2 as usize)] as f64;
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_yy += y * y;
                sum_xy += x * y;
                n += 1;
            }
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

fn dataset_summary(images: &[Vec<f32>]) -> (f64, f64) {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n: u64 = 0;
    for img in images {
        for &px in img {
            let x = px as f64;
            sum += x;
            sum_sq += x * x;
            n += 1;
        }
    }
    let nf = n as f64;
    let mean = sum / nf;
    let var = sum_sq / nf - mean * mean;
    (mean, var.sqrt())
}

fn main() {
    let datasets = [
        DatasetKind::Mnist,
        DatasetKind::FashionMnist,
        DatasetKind::Kmnist,
        DatasetKind::EmnistBalanced,
    ];

    println!("Pixel correlation statistics across datasets");
    println!(
        "{} pixels per image, training set only (subsampled to 5000 images for speed)",
        IMG_SIZE
    );
    println!();
    println!(
        "{:>12}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}",
        "dataset", "mean px", "std px", "r(0,1) H", "r(1,0) V", "r(0,5) H5", "r(0,10) H10"
    );
    println!(
        "{:->12}--{:->9}--{:->9}--{:->9}--{:->9}--{:->9}--{:->9}",
        "", "", "", "", "", "", ""
    );

    for &kind in &datasets {
        let split = DatasetSplit::load(&[kind], 1.0).expect("load");
        // Subsample for speed — 5000 images is plenty for stable Pearson r at dataset scale
        let n_use = 5000.min(split.train_images.len());
        let imgs = &split.train_images[..n_use];

        let (mean_px, std_px) = dataset_summary(imgs);
        let r_h1 = pooled_correlation(imgs, 0, 1);
        let r_v1 = pooled_correlation(imgs, 1, 0);
        let r_h5 = pooled_correlation(imgs, 0, 5);
        let r_h10 = pooled_correlation(imgs, 0, 10);

        println!(
            "{:>12}  {:>9.4}  {:>9.4}  {:>9.4}  {:>9.4}  {:>9.4}  {:>9.4}",
            kind.short_name(),
            mean_px,
            std_px,
            r_h1,
            r_v1,
            r_h5,
            r_h10
        );
    }
}
