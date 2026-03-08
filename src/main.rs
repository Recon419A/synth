use rand::rngs::StdRng;
use rand::SeedableRng;

use synth::config::Config;
use synth::data::mnist::MnistDataset;
use synth::data::stream::DataStream;
use synth::genome::innovation::InnovationTracker;
use synth::population::population::Population;

fn main() {
    let config = Config::default();
    let mut rng = StdRng::seed_from_u64(config.seed);

    println!("Loading MNIST from {}...", config.mnist_images_path);
    let mnist = MnistDataset::load(&config.mnist_images_path, &config.mnist_labels_path)
        .expect("Failed to load MNIST. Download from https://yann.lecun.com/exdb/mnist/ into data/");
    println!("Loaded {} examples", mnist.images.len());

    // Build data stream (single dataset for now; add more here for multi-task)
    let mut stream = DataStream::new(vec![(mnist.images, mnist.labels)], &mut rng);
    println!("Data stream: {} total examples", stream.total_examples());

    let input_count = 784u32;
    let output_count = 10u32;
    let mut tracker = InnovationTracker::new(input_count + 1 + output_count);

    let mut population = Population::new(
        config.evolution.population_size,
        input_count,
        output_count,
        config.initial_connection_fraction,
        config.evolution.fitness_window,
        &mut tracker,
        &mut rng,
    );
    println!(
        "Population: {} individuals, ~{} connections each",
        config.evolution.population_size,
        population.individuals[0].network.connection_count,
    );

    let mut step = 0u64;
    loop {
        let example = stream.next_example(&mut rng);

        population.train_step(&example.input, example.label, config.learning_rate);
        step += 1;

        if step % config.log_interval == 0 {
            let best = population
                .individuals
                .iter()
                .max_by(|a, b| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
                .unwrap();
            println!(
                "Step {:>7} | gen {:>3} | best_fit={:.4} avg_fit={:.4} | best_conn={} avg_conn={:.0} | nodes={}",
                step,
                population.generation,
                population.best_fitness(),
                population.avg_fitness(),
                best.network.connection_count,
                population.avg_connections(),
                best.genome.nodes.len(),
            );
        }

        if step % config.evolve_interval == 0 {
            population.evolve(&mut tracker, &config.evolution, &mut rng);
        }

        if step >= config.max_steps {
            break;
        }
    }

    let best = population
        .individuals
        .iter()
        .max_by(|a, b| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
        .unwrap();
    println!("\n=== Training complete ===");
    println!("Steps: {step}");
    println!("Generations: {}", population.generation);
    println!(
        "Best: id={} fitness={:.4} connections={} nodes={}",
        best.id,
        best.fitness_score(),
        best.network.connection_count,
        best.genome.nodes.len(),
    );
}
