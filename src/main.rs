use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::population::niche::{clone_population, Niche};
use synth::population::population::Population;

/// Niche-phase learning rate: linear decay over niche_steps.
fn niche_learning_rate(config: &Config, niche_step: u64) -> f32 {
    let t = (niche_step as f32 / config.niche_steps as f32).min(1.0);
    config.learning_rate_start + (config.learning_rate_end - config.learning_rate_start) * t
}

fn main() {
    let config = Config::default();
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Load MNIST
    println!("Loading MNIST from {}...", config.mnist_images_path);
    let mnist = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("Failed to load MNIST");
    println!("Loaded {} MNIST examples", mnist.images.len());

    // Load Fashion-MNIST
    println!("Loading Fashion-MNIST from {}...", config.fashion_images_path);
    let fashion = MnistDataset::load(&config.fashion_images_path, &config.fashion_labels_path)
        .expect("Failed to load Fashion-MNIST");
    println!("Loaded {} Fashion-MNIST examples", fashion.images.len());

    // Shared dataset storage
    let datasets = Arc::new(vec![
        Dataset {
            images: mnist.images,
            labels: mnist.labels,
        },
        Dataset {
            images: fashion.images,
            labels: fashion.labels,
        },
    ]);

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
        "Population: {} individuals, {} outputs, hidden=[{}], ~{} connections each",
        config.evolution.population_size,
        config.output_count,
        layers_str.join(", "),
        population.individuals[0].network.connection_count,
    );

    // ===== Phase 1: Warm-up (MNIST only) =====
    println!("\n=== Phase 1: Warm-up (MNIST only) ===");
    let warmup_stream = DataStream::new(
        Arc::clone(&datasets),
        vec![1.0, 0.0],
        vec![0, config.output_count as usize / 2], // MNIST labels 0-9, Fashion offset by half
    );
    let niche_rng = StdRng::seed_from_u64(rng.random());
    let mut warmup_niche = Niche::new(population, warmup_stream, "warmup".into(), niche_rng);

    let batch_size: u64 = 100;
    let mut step = 0u64;
    let mut prev_avg_fitness = 0.0f32;
    let mut stabilization_count = 0u32;

    loop {
        let lr = config.learning_rate_start; // Constant LR during warm-up
        warmup_niche.train_batch(lr, batch_size as usize);
        step += batch_size;

        if step % config.log_interval == 0 {
            let best = warmup_niche.best_individual();
            println!(
                "Step {:>7} | gen {:>3} | best_fit={:.4} avg_fit={:.4} | lr={:.5} | best_conn={} avg_conn={:.0} | nodes={}",
                step,
                warmup_niche.population.generation,
                warmup_niche.best_fitness(),
                warmup_niche.avg_fitness(),
                lr,
                best.network.connection_count,
                warmup_niche.avg_connections(),
                best.genome.nodes.len(),
            );
        }

        if step % config.evolve_interval == 0 {
            warmup_niche.evolve(&mut tracker, &config.evolution);

            // Stabilization detection (after min_warmup_steps)
            if step >= config.min_warmup_steps {
                let avg = warmup_niche.avg_fitness();
                let delta = (avg - prev_avg_fitness).abs();
                if delta < config.stabilization_threshold {
                    stabilization_count += 1;
                    eprintln!(
                        "  [stabilization] avg_delta={:.4} < {:.4}, count={}/{}",
                        delta, config.stabilization_threshold,
                        stabilization_count, config.stabilization_patience,
                    );
                    if stabilization_count >= config.stabilization_patience {
                        println!(
                            "Fitness stabilized (avg={:.4}) after {} steps, {} generations",
                            avg, step, warmup_niche.population.generation,
                        );
                        break;
                    }
                } else {
                    stabilization_count = 0;
                }
                prev_avg_fitness = avg;
            }
        }

        if step >= config.max_warmup_steps {
            println!("  Warm-up reached max_steps ({}) without stabilizing", config.max_warmup_steps);
            break;
        }
    }

    // ===== Phase 2: Niche split =====
    println!("\n=== Phase 2: Niche Training ===");
    let niche_configs: Vec<(&str, Vec<f32>)> = vec![
        ("100/0", vec![1.0, 0.0]),
        ("80/20", vec![0.8, 0.2]),
        ("50/50", vec![0.5, 0.5]),
        ("20/80", vec![0.2, 0.8]),
        ("0/100", vec![0.0, 1.0]),
    ];

    let label_offsets = vec![0, config.output_count as usize / 2];
    let warmup_pop = warmup_niche.population;
    let mut next_id = warmup_pop.next_individual_id;

    let mut niches: Vec<Niche> = niche_configs
        .iter()
        .map(|(name, ratios)| {
            let pop = clone_population(
                &warmup_pop,
                config.evolution.fitness_window,
                num_datasets,
                &mut next_id,
            );
            let stream = DataStream::new(
                Arc::clone(&datasets),
                ratios.clone(),
                label_offsets.clone(),
            );
            let niche_rng = StdRng::seed_from_u64(rng.random());
            Niche::new(pop, stream, name.to_string(), niche_rng)
        })
        .collect();

    let mut niche_step = 0u64;
    let total_step_start = step;

    loop {
        let lr = niche_learning_rate(&config, niche_step);
        for niche in &mut niches {
            niche.train_batch(lr, batch_size as usize);
        }
        niche_step += batch_size;

        if niche_step % config.log_interval == 0 {
            println!(
                "Step {} (total {}) lr={:.5}",
                niche_step,
                total_step_start + niche_step,
                lr,
            );
            for niche in &niches {
                let best = niche.best_individual();
                println!(
                    "  {:>5} | best_fit={:.4} avg_fit={:.4} | mnist={:.4} fashion={:.4} | conn={} avg_conn={:.0} | nodes={}",
                    niche.name,
                    niche.best_fitness(),
                    niche.avg_fitness(),
                    best.dataset_accuracy(0),
                    best.dataset_accuracy(1),
                    best.network.connection_count,
                    niche.avg_connections(),
                    best.genome.nodes.len(),
                );
            }
        }

        if niche_step % config.evolve_interval == 0 && niche_step < config.niche_steps {
            for niche in &mut niches {
                niche.evolve(&mut tracker, &config.evolution);
            }
        }

        if niche_step >= config.niche_steps {
            break;
        }
    }

    // ===== Final summary =====
    println!("\n=== Training Complete ===");
    println!(
        "Total steps: {} (warmup) + {} (niche) = {}",
        total_step_start, niche_step, total_step_start + niche_step,
    );
    for niche in &niches {
        let best = niche.best_individual();
        println!(
            "Niche {:>5}: id={} fitness={:.4} mnist_acc={:.4} fashion_acc={:.4} connections={} nodes={} gen={}",
            niche.name,
            best.id,
            best.fitness_score(),
            best.dataset_accuracy(0),
            best.dataset_accuracy(1),
            best.network.connection_count,
            best.genome.nodes.len(),
            niche.population.generation,
        );
    }

    // ===== Cross-evaluation on full datasets =====
    println!("\n=== Cross-Evaluation (best individual from each niche on full datasets) ===");
    let mnist_images = &datasets[0].images;
    let mnist_labels = &datasets[0].labels;
    let fashion_images = &datasets[1].images;
    let fashion_labels = &datasets[1].labels;

    for niche in &mut niches {
        let best_idx = niche
            .population
            .individuals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let ind = &mut niche.population.individuals[best_idx];
        let mnist_acc = ind.evaluate(mnist_images, mnist_labels, 0);
        let fashion_acc = ind.evaluate(fashion_images, fashion_labels, config.output_count as usize / 2);
        println!(
            "  {:>5} (id={}): MNIST={:.4} ({}/{})  Fashion={:.4} ({}/{})  connections={} nodes={}",
            niche.name,
            ind.id,
            mnist_acc,
            (mnist_acc * mnist_images.len() as f32) as usize,
            mnist_images.len(),
            fashion_acc,
            (fashion_acc * fashion_images.len() as f32) as usize,
            fashion_images.len(),
            ind.network.connection_count,
            ind.genome.nodes.len(),
        );
    }
}
