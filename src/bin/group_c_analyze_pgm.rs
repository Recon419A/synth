//! Analyze D1's 28×28 coverage heatmaps. Extracts numeric summaries
//! (per-quadrant coverage, center-vs-edge ratio, top-pixel concentration)
//! that quantify what the coverage PGM would show visually.

use std::fs::read;

const IMG_W: usize = 28;

fn parse_pgm(path: &str) -> Vec<u8> {
    let raw = read(path).expect("read");
    // Header: "P5\n28 28\n255\n" — find third newline.
    let mut idx = 0;
    let mut newlines = 0;
    while idx < raw.len() && newlines < 3 {
        if raw[idx] == b'\n' {
            newlines += 1;
        }
        idx += 1;
    }
    raw[idx..].to_vec()
}

fn analyze(name: &str, path: &str) {
    let px = parse_pgm(path);
    assert_eq!(px.len(), IMG_W * IMG_W);

    let total: u64 = px.iter().map(|&p| p as u64).sum();
    if total == 0 {
        println!("{:>14} : empty", name);
        return;
    }

    // Quadrants
    let (mut nw, mut ne, mut sw, mut se) = (0u64, 0u64, 0u64, 0u64);
    // Center (rows/cols 7-20) vs edge (rest)
    let (mut center, mut edge) = (0u64, 0u64);
    // Row/col marginal masses for centroid + spread
    let mut row_sum = 0.0f64;
    let mut col_sum = 0.0f64;
    let mut row_sq = 0.0f64;
    let mut col_sq = 0.0f64;
    for r in 0..IMG_W {
        for c in 0..IMG_W {
            let v = px[r * IMG_W + c] as u64;
            if v == 0 {
                continue;
            }
            if r < 14 && c < 14 {
                nw += v;
            } else if r < 14 {
                ne += v;
            } else if c < 14 {
                sw += v;
            } else {
                se += v;
            }
            if (7..=20).contains(&r) && (7..=20).contains(&c) {
                center += v;
            } else {
                edge += v;
            }
            row_sum += (r as f64) * (v as f64);
            col_sum += (c as f64) * (v as f64);
            row_sq += (r as f64).powi(2) * (v as f64);
            col_sq += (c as f64).powi(2) * (v as f64);
        }
    }
    let tot_f = total as f64;
    let r_mu = row_sum / tot_f;
    let c_mu = col_sum / tot_f;
    let r_std = (row_sq / tot_f - r_mu * r_mu).max(0.0).sqrt();
    let c_std = (col_sq / tot_f - c_mu * c_mu).max(0.0).sqrt();

    // Top-pixel concentration: what fraction of mass is in the top 5% pixels?
    let mut sorted: Vec<u64> = px.iter().map(|&p| p as u64).collect();
    sorted.sort_by(|a, b| b.cmp(a));
    let top5_n = (IMG_W * IMG_W) / 20;
    let top5_mass: u64 = sorted.iter().take(top5_n).copied().sum();
    let top5_frac = top5_mass as f64 / tot_f;

    let center_pct = 100.0 * center as f64 / tot_f;
    let edge_pct = 100.0 * edge as f64 / tot_f;

    println!(
        "{:>14} : centroid=({:.2},{:.2})  spread=({:.2},{:.2})  center={:5.1}%  edge={:5.1}%  top5%px={:5.1}%",
        name,
        r_mu,
        c_mu,
        r_std,
        c_std,
        center_pct,
        edge_pct,
        top5_frac * 100.0,
    );
}

fn main() {
    let dir = "notes/group_c/runs/d1";
    println!("=== per-niche coverage heatmap analysis (best individual) ===");
    for niche in &["mnist", "fashion", "kmnist", "emnist", "mixed"] {
        analyze(niche, &format!("{}/{}_coverage.pgm", dir, niche));
    }
    println!("\n=== population coverage (all individuals) ===");
    for niche in &["mnist", "fashion", "kmnist", "emnist", "mixed"] {
        analyze(niche, &format!("{}/{}_popcoverage.pgm", dir, niche));
    }
}
