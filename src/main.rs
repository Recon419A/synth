use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::population::niche::Niche;
use synth::population::population::Population;

/// Learning rate schedule: linear decay over training.
fn learning_rate(config: &Config, step: u64) -> f32 {
    let t = (step as f32 / config.training_steps as f32).min(1.0);
    config.learning_rate_start + (config.learning_rate_end - config.learning_rate_start) * t
}

fn main() {
    let config = Config::default();
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Load MNIST
    println!("Loading MNIST from {}...", config.mnist_images_path);
    let mnist = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("Failed to load MNIST. Download from https://yann.lecun.com/exdb/mnist/ into data/");
    println!("Loaded {} MNIST examples", mnist.images.len());

    // Shared dataset storage
    let datasets = Arc::new(vec![Dataset {
        images: mnist.images,
        labels: mnist.labels,
    }]);

    let total_hidden = Genome::total_hidden_nodes(&config.hidden_layers);
    let mut tracker = InnovationTracker::new(
        config.input_count + 1 + total_hidden + config.output_count,
    );

    let num_datasets = datasets.len();
    let population = Population::new(
        config.evolution.population_size,
        config.input_count,
        config.output_count,
        &config.hidden_layers,
        config.hidden_input_fraction,
        config.evolution.fitness_window,
        num_datasets,
        &mut tracker,
        &mut rng,
    );
    let layers_str: Vec<String> = config.hidden_layers.iter().map(|s| s.to_string()).collect();
    println!(
        "Population: {} individuals, hidden=[{}] + {} outputs, ~{} connections each",
        config.evolution.population_size,
        layers_str.join(", "),
        config.output_count,
        population.individuals[0].network.connection_count,
    );

    // Single data stream: 100% MNIST
    let stream = DataStream::new(
        Arc::clone(&datasets),
        vec![1.0],
        vec![0],
    );
    let niche_rng = StdRng::seed_from_u64(rng.random());
    let mut niche = Niche::new(population, stream, "mnist".into(), niche_rng);

    // ===== Training loop =====
    println!(
        "\n=== Training ({} steps, lr {:.4}→{:.4}) ===",
        config.training_steps, config.learning_rate_start, config.learning_rate_end,
    );

    let batch_size: u64 = 100;
    let mut step = 0u64;

    loop {
        let lr = learning_rate(&config, step);
        niche.train_batch(lr, batch_size as usize);
        step += batch_size;

        if step % config.log_interval == 0 {
            let best = niche.best_individual();
            println!(
                "Step {:>7} | gen {:>3} | best_fit={:.4} avg_fit={:.4} | lr={:.5} | best_acc={:.4} | best_conn={} avg_conn={:.0} | nodes={}",
                step,
                niche.population.generation,
                niche.best_fitness(),
                niche.avg_fitness(),
                lr,
                best.dataset_accuracy(0),
                best.network.connection_count,
                niche.avg_connections(),
                best.genome.nodes.len(),
            );
        }

        if step % config.evolve_interval == 0 && step < config.training_steps {
            niche.evolve(&mut tracker, &config.evolution);
        }

        if step >= config.training_steps {
            break;
        }
    }

    // ===== Final summary =====
    let best = niche.best_individual();
    println!("\n=== Training Complete ===");
    println!(
        "Steps: {} | gen {} | fitness={:.4} | connections={} | nodes={}",
        step,
        niche.population.generation,
        best.fitness_score(),
        best.network.connection_count,
        best.genome.nodes.len(),
    );

    // ===== Cross-evaluation on full dataset =====
    println!("\n=== Evaluation (full 60K MNIST) ===");
    let mnist_images = &datasets[0].images;
    let mnist_labels = &datasets[0].labels;

    // Evaluate top 5 individuals
    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });

    for &idx in indices.iter().take(5) {
        let ind = &mut niche.population.individuals[idx];
        let acc = ind.evaluate(mnist_images, mnist_labels, 0);
        println!(
            "  id={:>5} fitness={:.4} MNIST={:.4} ({}/{}) connections={} nodes={}",
            ind.id,
            ind.fitness_score(),
            acc,
            (acc * mnist_images.len() as f32) as usize,
            mnist_images.len(),
            ind.network.connection_count,
            ind.genome.nodes.len(),
        );
    }
}
