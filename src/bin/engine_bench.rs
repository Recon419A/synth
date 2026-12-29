//! Throughput of the training hot path: single-threaded forward + backward on
//! real MNIST digits. `cargo run --release --bin engine_bench`

use rand::SeedableRng;
use rand::rngs::StdRng;
use std::time::Instant;
use synth::data::mnist::MnistDataset;
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::network::phenotype::Network;

fn main() {
    let d = MnistDataset::load(
        "data/train-images-idx3-ubyte",
        "data/train-labels-idx1-ubyte",
    )
    .expect("MNIST in data/");
    let nonzero: usize = d.images[..5000]
        .iter()
        .map(|i| i.iter().filter(|&&x| x != 0.0).count())
        .sum();
    println!(
        "non-zero pixels per digit: {:.1}%",
        nonzero as f64 / 5000.0 / 7.84
    );
    for (layers, inter) in [(vec![32], 1.0), (vec![128], 1.0), (vec![128, 64], 1.0)] {
        let mut rng = StdRng::seed_from_u64(1);
        let mut t = InnovationTracker::new(1000);
        let g = Genome::new_seeded(784, 10, &layers, 0.1, inter, &mut t, &mut rng);
        let mut net = Network::from_genome(&g);
        // Best of several blocks: the minimum is robust to other load on the box.
        let n = 5_000;
        let (mut best, mut loss) = (f64::MAX, 0.0f64);
        for block in 0..8 {
            let start = Instant::now();
            loss = 0.0;
            for i in block * n..(block + 1) * n {
                net.forward(&d.images[i]);
                loss += net.backward(d.labels[i] as usize, 0.005) as f64;
            }
            best = best.min(start.elapsed().as_secs_f64());
        }
        let s = best;
        println!(
            "{:<10} {:>6} connections  {:>6.2} us/example  {:>8.0} examples/s  last-block loss {:.4}",
            format!("{layers:?}"),
            net.connection_count,
            s * 1e6 / n as f64,
            n as f64 / s,
            loss / n as f64
        );
    }
}
