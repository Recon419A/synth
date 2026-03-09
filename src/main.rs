use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::{clone_population, Niche};
use synth::population::population::Population;

/// Learning rate schedule: constant during warm-up, linear decay during niche phase.
fn niche_learning_rate(config: &Config, niche_step: u64) -> f32 {
    let t = (niche_step as f32 / config.niche_steps as f32).min(1.0);
    config.learning_rate_start + (config.learning_rate_end - config.learning_rate_start) * t
}

fn main() {
    let config = Config::default();
    let mut rng = StdRng::seed_from_u64(config.seed);

    // Load datasets
    println!("Loading MNIST from {}...", config.mnist_images_path);
    let mnist = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("Failed to load MNIST. Download from https://yann.lecun.com/exdb/mnist/ into data/");
    println!("Loaded {} MNIST examples", mnist.images.len());

    println!("Loading Fashion-MNIST from {}...", config.fashion_images_path);
    let fashion = MnistDataset::load(&config.fashion_images_path, &config.fashion_labels_path)
        .expect("Failed to load Fashion-MNIST. Download from https://github.com/zalandoresearch/fashion-mnist into data/");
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

    let mut tracker = InnovationTracker::new(config.input_count + 1 + config.output_count);

    let num_datasets = datasets.len();
    let population = Population::new(
        config.evolution.population_size,
        config.input_count,
        config.output_count,
        config.initial_connection_fraction,
        config.evolution.fitness_window,
        num_datasets,
        &mut tracker,
        &mut rng,
    );
    println!(
        "Population: {} individuals, {} outputs, ~{} connections each",
        config.evolution.population_size,
        config.output_count,
        population.individuals[0].network.connection_count,
    );

    // ===== Phase 1: Warm-up on MNIST-only =====
    println!("\n=== Phase 1: Warm-up (MNIST only) ===");
    let warmup_stream = DataStream::new(
        Arc::clone(&datasets),
        vec![1.0, 0.0], // 100% MNIST, 0% Fashion
        vec![0, 10],     // MNIST labels 0-9, Fashion labels 10-19
    );
    let warmup_rng = StdRng::seed_from_u64(rng.random());
    let mut warmup_niche = Niche::new(population, warmup_stream, "warmup".into(), warmup_rng);

    let mut step = 0u64;
    let mut prev_avg_fitness = f32::NEG_INFINITY;
    let mut stable_count: u32 = 0;
    let mut warmup_complete = false;
    let batch_size: u64 = 100; // Must evenly divide log_interval and evolve_interval

    loop {
        warmup_niche.train_batch(config.learning_rate_start, batch_size as usize);
        step += batch_size;

        if step % config.log_interval == 0 {
            let best = warmup_niche.best_individual();
            println!(
                "Step {:>7} | gen {:>3} | best_fit={:.4} avg_fit={:.4} | lr={:.5} | best_conn={} avg_conn={:.0} | nodes={}",
                step,
                warmup_niche.population.generation,
                warmup_niche.best_fitness(),
                warmup_niche.avg_fitness(),
                config.learning_rate_start,
                best.network.connection_count,
                warmup_niche.avg_connections(),
                best.genome.nodes.len(),
            );
        }

        if step % config.evolve_interval == 0 {
            // Check for stabilization only after minimum warm-up period
            if step >= config.min_warmup_steps {
                let current_avg = warmup_niche.avg_fitness();
                let delta = (current_avg - prev_avg_fitness).abs();

                if delta < config.stabilization_threshold {
                    stable_count += 1;
                    println!(
                        "  [stabilization] avg_delta={:.4} < {:.4}, count={}/{}",
                        delta, config.stabilization_threshold, stable_count, config.stabilization_patience,
                    );
                } else {
                    stable_count = 0;
                }
                prev_avg_fitness = current_avg;

                if stable_count >= config.stabilization_patience {
                    println!(
                        "\n  Fitness stabilized (avg={:.4}) after {} steps, {} generations",
                        current_avg, step, warmup_niche.population.generation,
                    );
                    warmup_complete = true;
                    break;
                }
            }

            warmup_niche.evolve(&mut tracker, &config.evolution);
        }

        if step >= config.max_steps {
            println!("\n  Warm-up reached max_steps ({}) without stabilizing", config.max_steps);
            break;
        }
    }

    if !warmup_complete {
        println!("  Proceeding to niche split anyway.");
    }

    // ===== Phase 2: Split into niches =====
    println!("\n=== Phase 2: Niche Split ===");

    // Write trained weights back before cloning
    for ind in &mut warmup_niche.population.individuals {
        ind.network.write_weights_to_genome(&mut ind.genome);
    }

    let niche_configs: Vec<(&str, Vec<f32>)> = vec![
        ("100/0", vec![1.0, 0.0]),
        ("80/20", vec![0.8, 0.2]),
        ("50/50", vec![0.5, 0.5]),
        ("20/80", vec![0.2, 0.8]),
        ("0/100", vec![0.0, 1.0]),
    ];

    let label_offsets = vec![0, 10]; // MNIST: 0-9, Fashion: 10-19

    let mut next_id = warmup_niche.population.next_individual_id;
    let mut niches: Vec<Niche> = niche_configs
        .iter()
        .map(|(name, ratios)| {
            let pop = clone_population(
                &warmup_niche.population,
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
            println!(
                "  Niche '{}': {} individuals, ratios={:?}",
                name,
                pop.individuals.len(),
                ratios,
            );
            Niche::new(pop, stream, name.to_string(), niche_rng)
        })
        .collect();

    // Drop the warmup niche — its population is no longer needed
    drop(warmup_niche);

    // ===== Phase 2 training loop =====
    println!("\n=== Phase 2: Multi-Niche Training ({} steps) ===", config.niche_steps);
    let mut niche_step = 0u64;

    loop {
        let lr = niche_learning_rate(&config, niche_step);
        niches.par_iter_mut().for_each(|niche| {
            niche.train_batch(lr, batch_size as usize);
        });
        niche_step += batch_size;

        if niche_step % config.log_interval == 0 {
            println!("Step {:>7} (total {:>7}) lr={:.5}", niche_step, step + niche_step, lr);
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

        // Ring migration: best from niche[i] → replaces worst in niche[(i+1) % n]
        if config.migration_interval > 0
            && niche_step % config.migration_interval == 0
            && niche_step < config.niche_steps
        {
            // Write weights back for the best individual in each niche
            for niche in &mut niches {
                let best_idx = niche.population.individuals.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.fitness_score().partial_cmp(&b.1.fitness_score()).unwrap())
                    .unwrap().0;
                let ind = &mut niche.population.individuals[best_idx];
                ind.network.write_weights_to_genome(&mut ind.genome);
            }

            // Collect best genomes
            let best_genomes: Vec<_> = niches.iter()
                .map(|n| n.best_individual().genome.clone())
                .collect();

            // Inject into next niche (ring topology)
            let n = niches.len();
            let num_datasets = niches[0].population.individuals[0].fitness.num_datasets();
            for i in 0..n {
                let target = (i + 1) % n;
                let worst_idx = niches[target].population.individuals.iter()
                    .enumerate()
                    .min_by(|a, b| a.1.fitness_score().partial_cmp(&b.1.fitness_score()).unwrap())
                    .unwrap().0;
                let id = niches[target].population.next_individual_id;
                niches[target].population.next_individual_id += 1;
                niches[target].population.individuals[worst_idx] = Individual::from_genome(
                    best_genomes[i].clone(),
                    id,
                    config.evolution.fitness_window,
                    num_datasets,
                );
            }
            println!("  [migration] Ring migration at niche step {}", niche_step);
        }

        if niche_step >= config.niche_steps {
            break;
        }
    }

    // ===== Final summary =====
    println!("\n=== Training Complete ===");
    println!("Total steps: {} (warmup) + {} (niche) = {}", step, niche_step, step + niche_step);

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

    // ===== Cross-evaluation =====
    println!("\n=== Cross-Evaluation (best individual from each niche on full datasets) ===");
    let mnist_images = &datasets[0].images;
    let mnist_labels = &datasets[0].labels;
    let fashion_images = &datasets[1].images;
    let fashion_labels = &datasets[1].labels;

    for niche in &mut niches {
        // Find the best individual's index, then evaluate it mutably
        let best_idx = niche
            .population
            .individuals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.fitness_score().partial_cmp(&b.1.fitness_score()).unwrap())
            .unwrap()
            .0;

        let best = &mut niche.population.individuals[best_idx];
        let mnist_acc = best.evaluate(mnist_images, mnist_labels, 0);
        let fashion_acc = best.evaluate(fashion_images, fashion_labels, 10);
        println!(
            "  {:>5} (id={:>4}): MNIST={:.4} ({}/{})  Fashion={:.4} ({}/{})  connections={} nodes={}",
            niche.name,
            best.id,
            mnist_acc,
            (mnist_acc * mnist_images.len() as f32) as usize,
            mnist_images.len(),
            fashion_acc,
            (fashion_acc * fashion_images.len() as f32) as usize,
            fashion_images.len(),
            best.network.connection_count,
            best.genome.nodes.len(),
        );
    }
}
