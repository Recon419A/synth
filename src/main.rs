use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::Genome;
use synth::genome::innovation::InnovationTracker;
use synth::population::niche::{Niche, clone_population};
use synth::population::population::Population;

/// Learning rate: linear decay over total steps.
fn learning_rate_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
}

fn main() {
    let config = Config::default();
    let mut rng = StdRng::seed_from_u64(config.seed);
    let multi_task = config.output_count > 10;

    // Load MNIST
    println!("Loading MNIST from {}...", config.mnist_images_path);
    let mnist = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("Failed to load MNIST");
    println!("Loaded {} MNIST examples", mnist.images.len());

    // Load Fashion-MNIST (only in multi-task mode)
    let datasets = if multi_task {
        println!(
            "Loading Fashion-MNIST from {}...",
            config.fashion_images_path
        );
        let fashion = MnistDataset::load(&config.fashion_images_path, &config.fashion_labels_path)
            .expect("Failed to load Fashion-MNIST");
        println!("Loaded {} Fashion-MNIST examples", fashion.images.len());
        Arc::new(vec![
            Dataset {
                images: mnist.images,
                labels: mnist.labels,
            },
            Dataset {
                images: fashion.images,
                labels: fashion.labels,
            },
        ])
    } else {
        Arc::new(vec![Dataset {
            images: mnist.images,
            labels: mnist.labels,
        }])
    };

    let total_hidden = Genome::total_hidden_nodes(&config.hidden_layers);
    let mut tracker =
        InnovationTracker::new(config.input_count + 1 + total_hidden + config.output_count);

    let num_datasets = datasets.len();
    let population = Population::new(
        config.evolution.population_size,
        config.input_count,
        config.output_count,
        &config.hidden_layers,
        config.hidden_input_fraction,
        config.interlayer_fraction,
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

    // Scale batch size with network complexity to amortize rayon overhead.
    // Must divide evenly into log_interval and evolve_interval.
    let conn_count = population.individuals[0].network.connection_count;
    let batch_size: u64 = if conn_count > 5000 { 500 } else { 100 };

    if multi_task {
        run_multi_task(config, population, datasets, tracker, rng, batch_size);
    } else {
        run_single_task(config, population, datasets, tracker, rng, batch_size);
    }
}

fn run_single_task(
    config: Config,
    population: Population,
    datasets: Arc<Vec<Dataset>>,
    mut tracker: InnovationTracker,
    mut rng: StdRng,
    batch_size: u64,
) {
    let total_steps = config.max_warmup_steps + config.niche_steps;
    println!(
        "\n=== Training ({} steps, lr {:.4}→{:.4}) ===",
        total_steps, config.learning_rate_start, config.learning_rate_end,
    );

    let stream = DataStream::new(Arc::clone(&datasets), vec![1.0], vec![0]);
    let niche_rng = StdRng::seed_from_u64(rng.random());
    let mut niche = Niche::new(population, stream, "mnist".into(), niche_rng);

    let mut step = 0u64;
    loop {
        let lr = learning_rate_at(
            config.learning_rate_start,
            config.learning_rate_end,
            step,
            total_steps,
        );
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

        if step % config.evolve_interval == 0 && step < total_steps {
            niche.evolve(&mut tracker, &config.evolution);
        }

        if step >= total_steps {
            break;
        }
    }

    // Final summary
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

    // The training images say how well the network fits, not how well it
    // generalizes, so report both.
    println!("\n=== Evaluation ===");
    let train_images = &datasets[0].images;
    let train_labels = &datasets[0].labels;
    let test = MnistDataset::load(
        &config.mnist_test_images_path,
        &config.mnist_test_labels_path,
    )
    .map_err(|e| println!("  (no held-out score: {e}; run scripts/fetch_data.sh)"))
    .ok();

    let mut indices: Vec<usize> = (0..niche.population.individuals.len()).collect();
    indices.sort_by(|&a, &b| {
        niche.population.individuals[b]
            .fitness_score()
            .partial_cmp(&niche.population.individuals[a].fitness_score())
            .unwrap()
    });

    for &idx in indices.iter().take(5) {
        let ind = &mut niche.population.individuals[idx];
        let train = ind.evaluate(train_images, train_labels, 0);
        let held_out = test.as_ref().map_or("n/a".to_string(), |t| {
            format!("{:.4}", ind.evaluate(&t.images, &t.labels, 0))
        });
        println!(
            "  id={:>5} fitness={:.4} test={} train={:.4} connections={} nodes={}",
            ind.id,
            ind.fitness_score(),
            held_out,
            train,
            ind.network.connection_count,
            ind.genome.nodes.len(),
        );
    }
}

fn run_multi_task(
    config: Config,
    population: Population,
    datasets: Arc<Vec<Dataset>>,
    mut tracker: InnovationTracker,
    mut rng: StdRng,
    batch_size: u64,
) {
    let fashion_label_offset = config.output_count as usize / 2;

    // ===== Phase 1: Warm-up (MNIST only) =====
    println!("\n=== Phase 1: Warm-up (MNIST only) ===");
    let warmup_stream = DataStream::new(
        Arc::clone(&datasets),
        vec![1.0, 0.0],
        vec![0, fashion_label_offset],
    );
    let niche_rng = StdRng::seed_from_u64(rng.random());
    let mut warmup_niche = Niche::new(population, warmup_stream, "warmup".into(), niche_rng);

    let mut step = 0u64;
    let mut prev_avg_fitness = 0.0f32;
    let mut stabilization_count = 0u32;

    loop {
        let lr = config.learning_rate_start;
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

            if step >= config.min_warmup_steps {
                let avg = warmup_niche.avg_fitness();
                let delta = (avg - prev_avg_fitness).abs();
                if delta < config.stabilization_threshold {
                    stabilization_count += 1;
                    eprintln!(
                        "  [stabilization] avg_delta={:.4} < {:.4}, count={}/{}",
                        delta,
                        config.stabilization_threshold,
                        stabilization_count,
                        config.stabilization_patience,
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
            println!(
                "  Warm-up reached max_steps ({}) without stabilizing",
                config.max_warmup_steps
            );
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

    let label_offsets = vec![0, fashion_label_offset];
    let warmup_pop = warmup_niche.population;
    let mut next_id = warmup_pop.next_individual_id;

    let mut niches: Vec<Niche> = niche_configs
        .iter()
        .map(|(name, ratios)| {
            let pop = clone_population(
                &warmup_pop,
                config.evolution.fitness_window,
                num_datasets_count(&datasets),
                &mut next_id,
            );
            let stream =
                DataStream::new(Arc::clone(&datasets), ratios.clone(), label_offsets.clone());
            let niche_rng = StdRng::seed_from_u64(rng.random());
            Niche::new(pop, stream, name.to_string(), niche_rng)
        })
        .collect();

    let mut niche_step = 0u64;
    let total_step_start = step;

    loop {
        let lr = learning_rate_at(
            config.learning_rate_start,
            config.learning_rate_end,
            niche_step,
            config.niche_steps,
        );
        for niche in &mut niches {
            niche.train_batch(lr, batch_size as usize);
        }
        niche_step += batch_size;

        if niche_step % config.log_interval == 0 {
            println!(
                "Step {} (total {}) lr={:.5}",
                niche_step,
                total_step_start + niche_step,
                lr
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

    // Final summary
    println!("\n=== Training Complete ===");
    println!(
        "Total steps: {} (warmup) + {} (niche) = {}",
        total_step_start,
        niche_step,
        total_step_start + niche_step,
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

    // Cross-evaluation
    println!("\n=== Cross-Evaluation (best individual from each niche, on TRAINING images) ===");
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
        let fashion_acc = ind.evaluate(fashion_images, fashion_labels, fashion_label_offset);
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

fn num_datasets_count(datasets: &Arc<Vec<Dataset>>) -> usize {
    datasets.len()
}
