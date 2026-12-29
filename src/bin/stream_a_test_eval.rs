//! Re-runs a Stream A single-task MNIST configuration with the training loop
//! from `main.rs`, then scores the final population on the 60,000 training
//! images AND on the standard 10,000-image test set, which is never sampled
//! during training or selection. The individual reported as "selected" is the
//! one with the highest rolling training fitness, so the test set plays no
//! part in choosing it.
//!
//! Usage: stream_a_test_eval <hidden, e.g. 128,64> [interlayer=1.0] [seed=42] [steps=1800000]

use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::population::niche::Niche;
use synth::population::population::Population;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let hidden: Vec<u32> = args
        .first()
        .expect("first argument: hidden layers, e.g. 128,64")
        .split(',')
        .map(|s| s.parse().expect("hidden layer size"))
        .collect();
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or(default.into());
    let interlayer: f32 = arg(1, "1.0").parse().expect("interlayer fraction");
    let seed: u64 = arg(2, "42").parse().expect("seed");
    let total_steps: u64 = arg(3, "1800000").parse().expect("steps");

    let config = Config {
        seed,
        hidden_layers: hidden,
        interlayer_fraction: interlayer,
        ..Config::default()
    };

    let train = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("training set");
    let test = MnistDataset::load("data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte")
        .expect("test set");
    assert_eq!((train.images.len(), test.images.len()), (60_000, 10_000));
    let datasets = Arc::new(vec![Dataset {
        images: train.images,
        labels: train.labels,
    }]);

    // From here to the end of the loop: same sequence as main.rs run_single_task.
    let mut rng = StdRng::seed_from_u64(config.seed);
    let total_hidden = Genome::total_hidden_nodes(&config.hidden_layers);
    let mut tracker =
        InnovationTracker::new(config.input_count + 1 + total_hidden + config.output_count);
    let population = Population::new(
        config.evolution.population_size,
        config.input_count,
        config.output_count,
        &config.hidden_layers,
        config.hidden_input_fraction,
        config.interlayer_fraction,
        config.evolution.fitness_window,
        1,
        &mut tracker,
        &mut rng,
    );
    let batch_size: u64 = if population.individuals[0].network.connection_count > 5000 {
        500
    } else {
        100
    };
    println!(
        "hidden={:?} interlayer={} seed={} steps={} pop={} lr {}->{}",
        config.hidden_layers,
        config.interlayer_fraction,
        config.seed,
        total_steps,
        config.evolution.population_size,
        config.learning_rate_start,
        config.learning_rate_end,
    );

    let stream = DataStream::new(Arc::clone(&datasets), vec![1.0], vec![0]);
    let niche_rng = StdRng::seed_from_u64(rng.random());
    let mut niche = Niche::new(population, stream, "mnist".into(), niche_rng);
    let start = std::time::Instant::now();
    let mut step = 0u64;
    while step < total_steps {
        let t = (step as f32 / total_steps as f32).min(1.0);
        let lr = config.learning_rate_start
            + (config.learning_rate_end - config.learning_rate_start) * t;
        niche.train_batch(lr, batch_size as usize);
        step += batch_size;
        if step % 100_000 == 0 {
            println!(
                "step {:>7} | gen {:>3} | best_fit={:.4} avg_fit={:.4} | conn={} | {:.0}s",
                step,
                niche.population.generation,
                niche.best_fitness(),
                niche.avg_fitness(),
                niche.best_individual().network.connection_count,
                start.elapsed().as_secs_f32(),
            );
        }
        if step % config.evolve_interval == 0 && step < total_steps {
            niche.evolve(&mut tracker, &config.evolution);
        }
    }

    let individuals = &mut niche.population.individuals;
    individuals.sort_by(|a, b| b.fitness_score().partial_cmp(&a.fitness_score()).unwrap());
    println!("\nrank | id | fitness | train (60K) | test (10K) | connections");
    for (rank, ind) in individuals.iter_mut().take(5).enumerate() {
        let train_acc = ind.evaluate(&datasets[0].images, &datasets[0].labels, 0);
        let test_acc = ind.evaluate(&test.images, &test.labels, 0);
        println!(
            "{}{} | {} | {:.4} | {:.2}% | {:.2}% ({}/10000) | {}",
            rank + 1,
            if rank == 0 { " (selected)" } else { "" },
            ind.id,
            ind.fitness_score(),
            train_acc * 100.0,
            test_acc * 100.0,
            (test_acc * 10_000.0).round() as u32,
            ind.network.connection_count,
        );
    }
}
