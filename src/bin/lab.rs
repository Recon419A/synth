//! Group H lab: held-out, multi-seed experiments with the controls that Groups
//! A-G lacked. One JSON object per line on stdout; progress on stderr.
//!
//! ```text
//! cargo run --release --bin lab -- frontier  [steps] [seeds] [dataset] [arm] [rates]
//! cargo run --release --bin lab -- ablation  [steps] [seeds] [pop] [layers]
//! cargo run --release --bin lab -- growth    [steps] [budget] [dataset] [arm] [lr]
//! ```
//!
//! Protocol for all three: train on the first 55,000 training images, make every
//! choice (learning rate, best individual) on the last 5,000, report accuracy on
//! the official 10,000 test images. Seeds are shared across arms, so
//! comparisons are paired.

use std::io::Write;
use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::genome::node::NodeKind;
use synth::genome::rewire::{Growth, Scope, rewire};
use synth::network::phenotype::Network;
use synth::population::niche::Niche;
use synth::population::population::{EvolutionConfig, Population};

const N_TRAIN: usize = 55_000;
const CHUNK: usize = 1_000;
const REWIRE_EVERY: usize = 5_000;
const PROBE_EXAMPLES: usize = 512;

struct Data {
    name: String,
    train: Dataset,
    val: Dataset,
    test: Dataset,
}

impl Arm {
    fn is_pooled(self) -> bool {
        matches!(self, Arm::DensePooled | Arm::PooledRewired)
    }
}

impl Data {
    /// The same split with every image average-pooled from 28x28 to 14x14.
    fn pooled(&self) -> Data {
        let pool = |d: &Dataset| Dataset {
            images: d
                .images
                .iter()
                .map(|x| {
                    (0..14 * 14)
                        .map(|k| {
                            let i = k / 14 * 2 * 28 + k % 14 * 2;
                            (x[i] + x[i + 1] + x[i + 28] + x[i + 29]) / 4.0
                        })
                        .collect()
                })
                .collect(),
            labels: d.labels.clone(),
        };
        Data {
            name: self.name.clone(),
            train: pool(&self.train),
            val: pool(&self.val),
            test: pool(&self.test),
        }
    }
}

fn load(name: &str) -> Data {
    let prefix = if name == "mnist" {
        "data/".to_string()
    } else {
        format!("data/{name}-")
    };
    let read = |split: &str| {
        MnistDataset::load(
            &format!("{prefix}{split}-images-idx3-ubyte"),
            &format!("{prefix}{split}-labels-idx1-ubyte"),
        )
        .unwrap_or_else(|e| panic!("{name} {split}: {e} (run scripts/fetch_data.sh)"))
    };
    let mut full = read("train");
    let test = read("t10k");
    let val = Dataset {
        images: full.images.split_off(N_TRAIN),
        labels: full.labels.split_off(N_TRAIN),
    };
    Data {
        name: name.into(),
        train: Dataset {
            images: full.images,
            labels: full.labels,
        },
        val,
        test: Dataset {
            images: test.images,
            labels: test.labels,
        },
    }
}

fn accuracy(net: &mut Network, d: &Dataset) -> f64 {
    let correct = d
        .images
        .iter()
        .zip(&d.labels)
        .filter(|(x, y)| {
            let out = net.forward(x);
            let best = (0..out.len()).max_by(|&a, &b| out[a].total_cmp(&out[b]));
            best == Some(**y as usize)
        })
        .count();
    correct as f64 / d.images.len() as f64
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn arg<T: std::str::FromStr>(n: usize, default: T) -> T {
    std::env::args()
        .nth(n)
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

// ---------------------------------------------------------------- single nets

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    /// The big rectangle: fully connected, as wide as the budget allows.
    Dense,
    /// A fairer rectangle: fully connected on the 2x2-average-pooled 14x14 image,
    /// which buys about four times the width for the same parameters.
    DensePooled,
    /// Wide but sparse; random wiring, never changed.
    SparseFixed,
    /// Same start; weakest edges replaced at random (SET).
    SparseRandom,
    /// SparseRandom on the 14x14 image: does rewiring still help once the
    /// rectangle's best trick is available to both?
    PooledRewired,
    /// Same start; input edges move to where the gradient points (RigL).
    SparseGuided,
    /// Same start; no layers. Any forward edge can be grown, by gradient.
    FreeForm,
    /// Same, but grown at random.
    FreeRandom,
}

const ARMS: [(Arm, &str); 8] = [
    (Arm::Dense, "dense"),
    (Arm::DensePooled, "dense_pooled"),
    (Arm::SparseFixed, "sparse_fixed"),
    (Arm::SparseRandom, "sparse_random_rewire"),
    (Arm::PooledRewired, "pooled_rewired"),
    (Arm::SparseGuided, "sparse_guided"),
    (Arm::FreeForm, "free_form"),
    (Arm::FreeRandom, "free_random"),
];

/// Build a genome with (almost) exactly `budget` trainable parameters.
fn build(arm: Arm, budget: usize, rng: &mut StdRng) -> (Genome, InnovationTracker) {
    let inputs: usize = if arm.is_pooled() { 14 * 14 } else { 28 * 28 };
    let (hidden, fraction) = if matches!(arm, Arm::Dense | Arm::DensePooled) {
        let per_hidden = (inputs + 1 + 10) as f64;
        (
            ((budget - 10) as f64 / per_hidden).round().max(1.0) as u32,
            1.0,
        )
    } else {
        let h: usize = match budget {
            0..2_000 => 32,
            2_000..5_000 => 64,
            5_000..10_000 => 128,
            _ => 256,
        };
        let input_edges = budget - 10 * h - h - 10;
        (h as u32, input_edges as f32 / (inputs * h) as f32)
    };
    let inputs = inputs as u32;
    let mut tracker = InnovationTracker::new(inputs + 1 + hidden + 10);
    let mut g = Genome::new_seeded(inputs, 10, &[hidden], fraction, 1.0, &mut tracker, rng);
    g.rescale_he();
    (g, tracker)
}

struct RunResult {
    val: f64,
    test: f64,
    params: usize,
    depth: usize,
}

/// Train one network with per-example SGD and a linear LR decay to 1% of `lr`.
/// `on_snapshot` sees the genome before training and at every rewiring point.
fn train_single(
    arm: Arm,
    budget: usize,
    lr: f32,
    steps: usize,
    seed: u64,
    data: &Data,
    mut on_snapshot: impl FnMut(usize, &Genome, &mut Network),
) -> RunResult {
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut genome, mut tracker) = build(arm, budget, &mut rng);
    let mut net = Network::from_genome(&genome);
    on_snapshot(0, &genome, &mut net);
    let train = &data.train;
    let pick = |rng: &mut StdRng| rng.random_range(0..train.images.len());

    for step in 0..steps {
        let i = pick(&mut rng);
        let t = step as f32 / steps as f32;
        net.forward(&train.images[i]);
        net.backward(train.labels[i] as usize, lr * (1.0 - 0.99 * t));

        if (step + 1) % REWIRE_EVERY != 0 {
            continue;
        }
        net.write_weights_to_genome(&mut genome);
        // Rewire in the first 75% of training, tapering off; then settle.
        let progress = (step + 1) as f32 / (0.75 * steps as f32);
        let rule = match arm {
            Arm::Dense | Arm::DensePooled | Arm::SparseFixed => None,
            Arm::SparseRandom | Arm::PooledRewired => Some((Growth::Random, Scope::InputToHidden)),
            Arm::SparseGuided => Some((Growth::Gradient, Scope::InputToHidden)),
            Arm::FreeForm => Some((Growth::Gradient, Scope::AnyForward)),
            Arm::FreeRandom => Some((Growth::Random, Scope::AnyForward)),
        };
        if let Some((growth, scope)) = rule
            && progress < 1.0
        {
            let fraction = 0.15 * (1.0 + (std::f32::consts::PI * progress).cos());
            let idx: Vec<usize> = (0..PROBE_EXAMPLES).map(|_| pick(&mut rng)).collect();
            let probe = net.probe(
                idx.iter()
                    .map(|&i| (&train.images[i][..], train.labels[i] as usize)),
            );
            rewire(
                &mut genome,
                &probe,
                growth,
                scope,
                fraction,
                &mut tracker,
                &mut rng,
            );
            tracker.new_generation();
            net = Network::from_genome(&genome);
        }
        on_snapshot(step + 1, &genome, &mut net);
    }
    RunResult {
        val: accuracy(&mut net, &data.val),
        test: accuracy(&mut net, &data.test),
        params: net.connection_count,
        depth: genome.depth(),
    }
}

fn frontier() {
    let steps: usize = arg(2, 600_000);
    let seeds: u64 = arg(3, 5);
    let data = load(&arg::<String>(4, "mnist".into()));
    let only: String = arg(5, "all".into());
    let rates: Vec<f32> = arg::<String>(6, "0.003,0.01,0.03,0.1".into())
        .split(',')
        .map(|s| s.parse().expect("bad learning rate"))
        .collect();
    let pooled = data.pooled();
    let mut jobs = Vec::new();
    for &budget in &[1_500, 3_000, 6_000, 12_000, 24_000] {
        for &(arm, name) in ARMS.iter().filter(|a| only == "all" || only == a.1) {
            for &lr in &rates {
                for seed in 0..seeds {
                    jobs.push((budget, arm, name, lr, seed));
                }
            }
        }
    }
    let total = jobs.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    jobs.into_par_iter().for_each(|(budget, arm, name, lr, seed)| {
        let input = if arm.is_pooled() { &pooled } else { &data };
        let r = train_single(arm, budget, lr, steps, seed, input, |_, _, _| {});
        println!(
            "{{\"exp\":\"frontier\",\"data\":\"{}\",\"steps\":{steps},\"arm\":\"{name}\",\"budget\":{budget},\"lr\":{lr},\"seed\":{seed},\"params\":{},\"depth\":{},\"val\":{:.4},\"test\":{:.4}}}",
            data.name, r.params, r.depth, r.val, r.test
        );
        let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n % 25 == 0 || n == total {
            eprintln!("frontier {n}/{total}");
        }
    });
}

// ---------------------------------------------------------------- populations

/// Does evolution help? Same founders, same examples in the same order; the arms
/// differ only in what happens every 10,000 steps.
fn ablation() {
    let steps: usize = arg(2, 300_000);
    let seeds: u64 = arg(3, 5);
    let pop: usize = arg(4, 40);
    let layers: Vec<u32> = arg::<String>(5, "32".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let data = load("mnist");
    let Data {
        train, val, test, ..
    } = data;
    let shared = Arc::new(vec![train]);

    for seed in 0..seeds {
        for he in [false, true] {
            for arm in ["no_evolution", "evolution", "evolution_no_crossover"] {
                let mut rng = StdRng::seed_from_u64(seed);
                let hidden: u32 = layers.iter().sum();
                let mut tracker = InnovationTracker::new(785 + hidden + 10);
                let mut population = Population::new(
                    pop,
                    784,
                    10,
                    &layers,
                    0.1,
                    1.0,
                    1000,
                    1,
                    &mut tracker,
                    &mut rng,
                );
                if he {
                    for ind in &mut population.individuals {
                        ind.genome.rescale_he();
                        ind.network = Network::from_genome(&ind.genome);
                    }
                }
                let mut config = EvolutionConfig::default();
                config.population_size = pop;
                if arm == "evolution_no_crossover" {
                    config.crossover_prob = 0.0;
                }
                let stream = DataStream::new(Arc::clone(&shared), vec![1.0], vec![0]);
                // Evolution uses its own RNG so every arm sees identical examples.
                let mut evo_rng = StdRng::seed_from_u64(seed ^ 0xe501);
                let mut niche = Niche::new(
                    population,
                    stream,
                    arm.into(),
                    StdRng::seed_from_u64(seed + 1),
                );

                let mut step = 0;
                while step < steps {
                    let t = step as f32 / steps as f32;
                    niche.train_batch(0.01 + (0.001 - 0.01) * t, CHUNK);
                    step += CHUNK;
                    if step % 10_000 == 0 && step < steps && arm != "no_evolution" {
                        niche.population.evolve(&mut tracker, &config, &mut evo_rng);
                    }
                }

                let inds = &mut niche.population.individuals;
                let scores: Vec<(f64, f64, f64)> = inds
                    .par_iter_mut()
                    .map(|i| {
                        let fit = i.fitness_score() as f64;
                        (
                            fit,
                            accuracy(&mut i.network, &val),
                            accuracy(&mut i.network, &test),
                        )
                    })
                    .collect();
                let by = |f: fn(&(f64, f64, f64)) -> f64| {
                    scores
                        .iter()
                        .max_by(|a, b| f(a).total_cmp(&f(b)))
                        .unwrap()
                        .2
                };
                let tests: Vec<f64> = scores.iter().map(|s| s.2).collect();
                let best_fit = (0..scores.len())
                    .max_by(|&a, &b| scores[a].0.total_cmp(&scores[b].0))
                    .unwrap();
                let train_acc = accuracy(&mut inds[best_fit].network, &shared[0]);
                println!(
                    "{{\"exp\":\"ablation\",\"layers\":{layers:?},\"pop\":{pop},\"steps\":{steps},\"seed\":{seed},\"init\":\"{}\",\"arm\":\"{arm}\",\"conn\":{},\"train_fittest\":{train_acc:.4},\"test_fittest\":{:.4},\"test_val_best\":{:.4},\"test_mean\":{:.4}}}",
                    if he { "he" } else { "uniform" },
                    inds[best_fit].network.connection_count,
                    by(|s| s.0),
                    by(|s| s.1),
                    mean(&tests),
                );
                std::io::stdout().flush().unwrap();
                eprintln!("ablation seed {seed} he={he} {arm} done");
            }
        }
    }
}

// ------------------------------------------------------------------- growth

/// One network, with its wiring saved at every rewiring point.
fn growth() {
    let steps: usize = arg(2, 600_000);
    let budget: usize = arg(3, 3_000);
    let data = load(&arg::<String>(4, "mnist".into()));
    let name: String = arg(5, "free_random".into());
    let arm = ARMS.iter().find(|a| a.1 == name).expect("unknown arm").0;
    let lr: f32 = arg(6, 0.03);
    let mut frames = 0;
    let r = train_single(arm, budget, lr, steps, 0, &data, |step, g, net| {
        // Dense in time early on, when the wiring changes fastest.
        let k = step / REWIRE_EVERY;
        if !(k <= 20 || k % 5 == 0) {
            return;
        }
        let test = accuracy(net, &data.test);
        let hidden: Vec<u32> = net
            .topo_ids
            .iter()
            .copied()
            .filter(|&id| {
                g.nodes
                    .iter()
                    .any(|n| n.id == id && n.kind == NodeKind::Hidden)
            })
            .collect();
        let edges: Vec<String> = g
            .connections
            .iter()
            .filter(|c| c.enabled)
            .map(|c| format!("[{},{},{:.3}]", c.from_node, c.to_node, c.weight))
            .collect();
        println!(
            "{{\"exp\":\"growth\",\"data\":\"{}\",\"step\":{step},\"test\":{test:.4},\"depth\":{},\"hidden_order\":{hidden:?},\"edges\":[{}]}}",
            data.name,
            g.depth(),
            edges.join(",")
        );
        frames += 1;
    });
    eprintln!(
        "growth: {frames} frames, final test {:.4}, depth {}",
        r.test, r.depth
    );
}

fn main() {
    match arg::<String>(1, String::new()).as_str() {
        "frontier" => frontier(),
        "ablation" => ablation(),
        "growth" => growth(),
        other => {
            eprintln!("unknown experiment {other:?}; use frontier | ablation | growth");
            std::process::exit(2);
        }
    }
}
