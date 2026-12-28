//! Group G / G3: The neural ecosystem — routing across an evolved population
//! of specialists.
//!
//! G1 established that mix-pressure causes 100-200× more functional variance
//! across niches than the isolated-population-drift control. The five
//! varied-mix specialists are genuine ecological species. G3 asks the
//! practical question: can we *route* across this population to outperform
//! any single network on the joint task?
//!
//! Setup:
//!   - Train the 5 varied-mix specialists (100/0, 75/25, 50/50, 25/75, 0/100)
//!     identical to G1A.
//!   - Also train a single u50/50 niche as the "single-network" baseline.
//!   - Build a joint test set: 10K MNIST + 10K Fashion = 20K examples with
//!     joint labels [0..20).
//!   - Evaluate routing strategies:
//!     1. Single-niche baselines: each specialist alone on the joint task.
//!     2. Oracle routing (upper bound): per example, count it correct if ANY
//!        specialist gets it right.
//!     3. Confidence routing: pick the specialist with the highest max-softmax.
//!     4. Entropy routing: pick the specialist with the lowest entropy.
//!     5. Naive ensemble: argmax of softmax-averaged across all 5 specialists.
//!     6. Masked ensemble: each specialist only votes on classes it trained on
//!        (with at least min_ratio of its training mix from that dataset).
//!
//! Run:
//!   cargo run --release --bin group_g_ecosystem

use std::sync::Arc;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::{Rng, RngExt};

use synth::data::mixed::{self, DatasetKind};
use synth::data::stream::{DataStream, Dataset};
use synth::genome::genome::{Genome, PatchInit};
use synth::genome::innovation::InnovationTracker;
use synth::population::individual::Individual;
use synth::population::niche::{Niche, clone_population};
use synth::population::population::{EvolutionConfig, Population};

const INPUT_COUNT: u32 = 784;
const OUTPUT_COUNT: u32 = 20;
const FASHION_LABEL_OFFSET: usize = 10;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;

const POP_SIZE: usize = 30;
const NICHE_STEPS: u64 = 150_000;
const BATCH_SIZE: u64 = 100;
const EVOLVE_INTERVAL: u64 = 10_000;
const LOG_INTERVAL: u64 = 75_000;
const LR_START: f32 = 0.01;
const LR_END: f32 = 0.001;
const FITNESS_WINDOW: usize = 1000;

const SEED: u64 = 0x6301;

fn lr_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

fn entropy(probs: &[f32]) -> f32 {
    let mut e = 0.0f32;
    for &p in probs {
        if p > 1e-12 {
            e -= p * p.ln();
        }
    }
    e
}

fn build_population(
    pop_size: usize,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
) -> Population {
    let mut individuals = Vec::with_capacity(pop_size);
    for i in 0..pop_size {
        let init = if i % 2 == 0 {
            PatchInit::Spatial
        } else {
            PatchInit::Random
        };
        let genome = Genome::new_with_patches(
            INPUT_COUNT,
            OUTPUT_COUNT,
            IMG_WIDTH,
            N_SEED_PATCHES,
            PATCH_SIDE,
            init,
            0,
            tracker,
            rng,
        );
        individuals.push(Individual::from_genome(genome, i as u32, FITNESS_WINDOW, 2));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

struct Specialist {
    name: String,
    ratios: Vec<f32>,
    individual: Individual,
}

fn train_one_specialist(
    name: String,
    ratios: Vec<f32>,
    seed_pop: &Population,
    train_datasets: Arc<Vec<Dataset>>,
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    evolution: &EvolutionConfig,
) -> Specialist {
    println!(
        "\n--- training specialist {} (ratios {:?}) ---",
        name, ratios
    );
    let mut next_id = seed_pop.next_individual_id;
    let pop = clone_population(seed_pop, FITNESS_WINDOW, 2, &mut next_id);
    let label_offsets = vec![0, FASHION_LABEL_OFFSET];
    let stream = DataStream::new(Arc::clone(&train_datasets), ratios.clone(), label_offsets);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, stream, name.clone(), niche_rng);

    let mut step = 0u64;
    let mut next_log = LOG_INTERVAL;
    while step < NICHE_STEPS {
        let lr = lr_at(LR_START, LR_END, step, NICHE_STEPS);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;
        if step % EVOLVE_INTERVAL == 0 && step < NICHE_STEPS {
            niche.evolve(tracker, evolution);
        }
        if step >= next_log {
            println!(
                "  step {:>7} gen {:>3} best={:.4}",
                step,
                niche.population.generation,
                niche.best_fitness()
            );
            next_log += LOG_INTERVAL;
        }
    }
    let best_idx = niche
        .population
        .individuals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.fitness_score().partial_cmp(&b.fitness_score()).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    let individual = niche.population.individuals.swap_remove(best_idx);
    Specialist {
        name,
        ratios,
        individual,
    }
}

/// Build the joint test set: 10K MNIST (labels 0-9) + 10K Fashion (labels 10-19).
/// Returns (images, true_joint_labels, source_indicator) where source_indicator
/// is 0 for MNIST, 1 for Fashion — used for per-task breakdowns.
fn build_joint_test(
    mnist_test: &(Vec<Vec<f32>>, Vec<u8>),
    fashion_test: &(Vec<Vec<f32>>, Vec<u8>),
) -> (Vec<Vec<f32>>, Vec<usize>, Vec<u8>) {
    let mut imgs = Vec::with_capacity(mnist_test.0.len() + fashion_test.0.len());
    let mut labels = Vec::with_capacity(imgs.capacity());
    let mut sources = Vec::with_capacity(imgs.capacity());
    for (img, &lbl) in mnist_test.0.iter().zip(mnist_test.1.iter()) {
        imgs.push(img.clone());
        labels.push(lbl as usize);
        sources.push(0u8);
    }
    for (img, &lbl) in fashion_test.0.iter().zip(fashion_test.1.iter()) {
        imgs.push(img.clone());
        labels.push(lbl as usize + FASHION_LABEL_OFFSET);
        sources.push(1u8);
    }
    (imgs, labels, sources)
}

/// Compute softmax outputs for each specialist on each test example.
/// Returns a vector of (n_specialists × n_examples) softmax arrays, each 20-dim.
fn compute_all_outputs(specialists: &mut [Specialist], imgs: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
    let n_spec = specialists.len();
    let n_ex = imgs.len();
    let mut out: Vec<Vec<Vec<f32>>> = (0..n_spec).map(|_| Vec::with_capacity(n_ex)).collect();
    println!(
        "\nComputing softmax outputs: {} specialists × {} examples = {} forward passes",
        n_spec,
        n_ex,
        n_spec * n_ex
    );
    for (si, spec) in specialists.iter_mut().enumerate() {
        for img in imgs {
            let probs = spec.individual.network.forward(img).to_vec();
            out[si].push(probs);
        }
        println!("  specialist {} ({}) done", si, spec.name);
    }
    out
}

#[derive(Clone, Copy)]
struct EvalBreakdown {
    overall: f32,
    mnist: f32,
    fashion: f32,
}

fn breakdown(predictions: &[usize], labels: &[usize], sources: &[u8]) -> EvalBreakdown {
    let mut correct_total = 0usize;
    let mut correct_mnist = 0usize;
    let mut correct_fashion = 0usize;
    let mut n_mnist = 0usize;
    let mut n_fashion = 0usize;
    for ((p, l), s) in predictions.iter().zip(labels.iter()).zip(sources.iter()) {
        let is_correct = *p == *l;
        if is_correct {
            correct_total += 1;
        }
        if *s == 0 {
            n_mnist += 1;
            if is_correct {
                correct_mnist += 1;
            }
        } else {
            n_fashion += 1;
            if is_correct {
                correct_fashion += 1;
            }
        }
    }
    EvalBreakdown {
        overall: correct_total as f32 / predictions.len() as f32,
        mnist: if n_mnist > 0 {
            correct_mnist as f32 / n_mnist as f32
        } else {
            0.0
        },
        fashion: if n_fashion > 0 {
            correct_fashion as f32 / n_fashion as f32
        } else {
            0.0
        },
    }
}

/// Single specialist baseline: argmax of its own softmax.
fn predict_single(outputs_for_spec: &[Vec<f32>]) -> Vec<usize> {
    outputs_for_spec.iter().map(|p| argmax(p)).collect()
}

/// Oracle upper bound: per-example, count it correct if ANY specialist's argmax matches the label.
fn predict_oracle(all_outputs: &[Vec<Vec<f32>>], labels: &[usize]) -> Vec<usize> {
    let n_ex = labels.len();
    let mut out = Vec::with_capacity(n_ex);
    for ex_idx in 0..n_ex {
        // If any specialist gets it right, count as correct (i.e. predict the true label
        // when at least one does). Otherwise predict whatever the first specialist says.
        let mut any_correct = false;
        for spec_outputs in all_outputs.iter() {
            if argmax(&spec_outputs[ex_idx]) == labels[ex_idx] {
                any_correct = true;
                break;
            }
        }
        if any_correct {
            out.push(labels[ex_idx]);
        } else {
            out.push(argmax(&all_outputs[0][ex_idx]));
        }
    }
    out
}

/// Confidence routing: per example, pick the specialist with the highest max-softmax,
/// use its argmax as the prediction.
fn predict_confidence(all_outputs: &[Vec<Vec<f32>>]) -> Vec<usize> {
    let n_ex = all_outputs[0].len();
    let mut out = Vec::with_capacity(n_ex);
    for ex_idx in 0..n_ex {
        let mut best_spec = 0usize;
        let mut best_conf = f32::NEG_INFINITY;
        for (si, spec_outputs) in all_outputs.iter().enumerate() {
            let probs = &spec_outputs[ex_idx];
            let conf = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if conf > best_conf {
                best_conf = conf;
                best_spec = si;
            }
        }
        out.push(argmax(&all_outputs[best_spec][ex_idx]));
    }
    out
}

/// Entropy routing: per example, pick the specialist with the LOWEST entropy.
fn predict_entropy(all_outputs: &[Vec<Vec<f32>>]) -> Vec<usize> {
    let n_ex = all_outputs[0].len();
    let mut out = Vec::with_capacity(n_ex);
    for ex_idx in 0..n_ex {
        let mut best_spec = 0usize;
        let mut best_ent = f32::INFINITY;
        for (si, spec_outputs) in all_outputs.iter().enumerate() {
            let e = entropy(&spec_outputs[ex_idx]);
            if e < best_ent {
                best_ent = e;
                best_spec = si;
            }
        }
        out.push(argmax(&all_outputs[best_spec][ex_idx]));
    }
    out
}

/// Naive ensemble: averaged softmax across all specialists, take argmax.
fn predict_naive_ensemble(all_outputs: &[Vec<Vec<f32>>]) -> Vec<usize> {
    let n_ex = all_outputs[0].len();
    let n_spec = all_outputs.len();
    let n_cls = OUTPUT_COUNT as usize;
    let mut out = Vec::with_capacity(n_ex);
    for ex_idx in 0..n_ex {
        let mut avg = vec![0.0f32; n_cls];
        for spec_outputs in all_outputs.iter() {
            for (c, &p) in spec_outputs[ex_idx].iter().enumerate() {
                avg[c] += p;
            }
        }
        for c in &mut avg {
            *c /= n_spec as f32;
        }
        out.push(argmax(&avg));
    }
    out
}

/// Masked ensemble: each specialist only votes on classes from datasets it trained on.
/// Specialists with ratios[d] > 0 vote on classes belonging to dataset d.
fn predict_masked_ensemble(
    all_outputs: &[Vec<Vec<f32>>],
    specialists: &[Specialist],
) -> Vec<usize> {
    let n_ex = all_outputs[0].len();
    let n_cls = OUTPUT_COUNT as usize;
    let mut out = Vec::with_capacity(n_ex);
    // Per-specialist class mask: which classes is this specialist allowed to vote on?
    // ratios[0] > 0 → classes 0..10 (MNIST). ratios[1] > 0 → classes 10..20 (Fashion).
    let masks: Vec<Vec<bool>> = specialists
        .iter()
        .map(|s| {
            let mut m = vec![false; n_cls];
            if s.ratios[0] > 1e-6 {
                for c in 0..FASHION_LABEL_OFFSET {
                    m[c] = true;
                }
            }
            if s.ratios[1] > 1e-6 {
                for c in FASHION_LABEL_OFFSET..n_cls {
                    m[c] = true;
                }
            }
            m
        })
        .collect();

    for ex_idx in 0..n_ex {
        let mut avg = vec![0.0f32; n_cls];
        let mut counts = vec![0u32; n_cls];
        for (si, spec_outputs) in all_outputs.iter().enumerate() {
            let mask = &masks[si];
            for c in 0..n_cls {
                if mask[c] {
                    avg[c] += spec_outputs[ex_idx][c];
                    counts[c] += 1;
                }
            }
        }
        for c in 0..n_cls {
            if counts[c] > 0 {
                avg[c] /= counts[c] as f32;
            }
        }
        out.push(argmax(&avg));
    }
    out
}

fn main() {
    println!("=== Group G / G3: Neural ecosystem — routing across specialists ===");
    println!(
        "POP_SIZE={} N_SEED_PATCHES={} NICHE_STEPS={} per specialist",
        POP_SIZE, N_SEED_PATCHES, NICHE_STEPS
    );

    // Load data
    println!("\nLoading MNIST + Fashion...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist images");
    let mnist_lbls =
        mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist labels");
    let fashion_imgs = mixed::load_idx_images(
        DatasetKind::FashionMnist.images_path(),
        DatasetKind::FashionMnist.transpose(),
    )
    .expect("fashion images");
    let fashion_lbls =
        mixed::load_idx_labels(DatasetKind::FashionMnist.labels_path()).expect("fashion labels");

    fn split_train_test(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let train_n = (n as f32 * TRAIN_FRACTION) as usize;
        let (train_imgs, test_imgs): (Vec<_>, Vec<_>) = imgs
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let train_imgs: Vec<Vec<f32>> = train_imgs.into_iter().map(|(_, v)| v).collect();
        let test_imgs: Vec<Vec<f32>> = test_imgs.into_iter().map(|(_, v)| v).collect();
        let (train_lbls, test_lbls): (Vec<_>, Vec<_>) = lbls
            .into_iter()
            .enumerate()
            .partition(|(i, _)| *i < train_n);
        let train_lbls: Vec<u8> = train_lbls.into_iter().map(|(_, v)| v).collect();
        let test_lbls: Vec<u8> = test_lbls.into_iter().map(|(_, v)| v).collect();
        (train_imgs, train_lbls, test_imgs, test_lbls)
    }
    let (mnist_train_imgs, mnist_train_lbls, mnist_test_imgs, mnist_test_lbls) =
        split_train_test(mnist_imgs, mnist_lbls);
    let (fashion_train_imgs, fashion_train_lbls, fashion_test_imgs, fashion_test_lbls) =
        split_train_test(fashion_imgs, fashion_lbls);

    let train_datasets = Arc::new(vec![
        Dataset {
            images: mnist_train_imgs,
            labels: mnist_train_lbls,
        },
        Dataset {
            images: fashion_train_imgs,
            labels: fashion_train_lbls,
        },
    ]);
    let mnist_test = (mnist_test_imgs, mnist_test_lbls);
    let fashion_test = (fashion_test_imgs, fashion_test_lbls);
    println!(
        "  test set: {} MNIST + {} Fashion = {} total",
        mnist_test.0.len(),
        fashion_test.0.len(),
        mnist_test.0.len() + fashion_test.0.len()
    );

    // Build shared seed population
    let mut seed_rng = StdRng::seed_from_u64(SEED);
    let mut seed_tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let seed_pop = build_population(POP_SIZE, &mut seed_tracker, &mut seed_rng);

    let mut evolution = EvolutionConfig::default();
    evolution.population_size = POP_SIZE;
    evolution.fitness_window = FITNESS_WINDOW;
    evolution.mutation.add_connection_prob = 0.05;
    evolution.mutation.add_node_prob = 0.0;
    evolution.mutation.remove_connection_prob = 0.05;
    evolution.mutation.toggle_connection_prob = 0.0;
    evolution.mutation.mutate_activation_prob = 0.0;
    evolution.mutation.add_patch_prob = 0.10;
    evolution.mutation.add_patch_burst_prob = 0.05;
    evolution.mutation.add_patch_burst_count = 4;
    evolution.mutation.warm_patch_insertion = true;
    evolution.mutation.warm_parent_ratio = 0.5;
    evolution.mutation.mutate_patch_indices_prob = 0.30;
    evolution.mutation.per_patch_index_swap_prob = 0.02;
    evolution.mutation.patch_img_width = IMG_WIDTH;
    evolution.mutation.patch_side = PATCH_SIDE;

    let specialist_specs = vec![
        ("100/0".to_string(), vec![1.0, 0.0]),
        ("75/25".to_string(), vec![0.75, 0.25]),
        ("50/50".to_string(), vec![0.5, 0.5]),
        ("25/75".to_string(), vec![0.25, 0.75]),
        ("0/100".to_string(), vec![0.0, 1.0]),
    ];

    let mut rng = StdRng::seed_from_u64(SEED + 100);
    let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
    let mut specialists: Vec<Specialist> = specialist_specs
        .into_iter()
        .map(|(name, ratios)| {
            train_one_specialist(
                name,
                ratios,
                &seed_pop,
                Arc::clone(&train_datasets),
                &mut tracker,
                &mut rng,
                &evolution,
            )
        })
        .collect();

    // Build joint test set
    let (joint_imgs, joint_labels, joint_sources) = build_joint_test(&mnist_test, &fashion_test);

    // Per-specialist softmax outputs
    let all_outputs = compute_all_outputs(&mut specialists, &joint_imgs);

    println!("\n=== EVALUATION ===");

    // 1. Single-specialist baselines
    println!("\n--- Per-specialist baselines (single specialist on joint task) ---");
    println!(
        "{:<12}{:<14}{:<14}{:<14}",
        "specialist", "joint_acc", "MNIST_acc", "Fashion_acc"
    );
    for (si, spec) in specialists.iter().enumerate() {
        let preds = predict_single(&all_outputs[si]);
        let b = breakdown(&preds, &joint_labels, &joint_sources);
        println!(
            "{:<12}{:<14.4}{:<14.4}{:<14.4}",
            spec.name, b.overall, b.mnist, b.fashion
        );
    }

    // 2. Routing strategies
    println!("\n--- Routing strategies ---");
    println!(
        "{:<28}{:<14}{:<14}{:<14}",
        "strategy", "joint_acc", "MNIST_acc", "Fashion_acc"
    );

    let oracle_preds = predict_oracle(&all_outputs, &joint_labels);
    let b_oracle = breakdown(&oracle_preds, &joint_labels, &joint_sources);
    println!(
        "{:<28}{:<14.4}{:<14.4}{:<14.4}",
        "oracle (upper bound)", b_oracle.overall, b_oracle.mnist, b_oracle.fashion
    );

    let conf_preds = predict_confidence(&all_outputs);
    let b_conf = breakdown(&conf_preds, &joint_labels, &joint_sources);
    println!(
        "{:<28}{:<14.4}{:<14.4}{:<14.4}",
        "confidence (max softmax)", b_conf.overall, b_conf.mnist, b_conf.fashion
    );

    let ent_preds = predict_entropy(&all_outputs);
    let b_ent = breakdown(&ent_preds, &joint_labels, &joint_sources);
    println!(
        "{:<28}{:<14.4}{:<14.4}{:<14.4}",
        "entropy (min entropy)", b_ent.overall, b_ent.mnist, b_ent.fashion
    );

    let naive_preds = predict_naive_ensemble(&all_outputs);
    let b_naive = breakdown(&naive_preds, &joint_labels, &joint_sources);
    println!(
        "{:<28}{:<14.4}{:<14.4}{:<14.4}",
        "naive ensemble (avg softmax)", b_naive.overall, b_naive.mnist, b_naive.fashion
    );

    let masked_preds = predict_masked_ensemble(&all_outputs, &specialists);
    let b_masked = breakdown(&masked_preds, &joint_labels, &joint_sources);
    println!(
        "{:<28}{:<14.4}{:<14.4}{:<14.4}",
        "masked ensemble (class-aware)", b_masked.overall, b_masked.mnist, b_masked.fashion
    );

    // 3. Routing diagnostics: when confidence routes, which specialist gets picked?
    println!("\n--- Confidence-routing chooses (per task) ---");
    let mut route_count = vec![0u32; specialists.len()];
    let mut route_count_per_source = vec![[0u32; 2]; specialists.len()];
    for ex_idx in 0..joint_imgs.len() {
        let mut best_spec = 0usize;
        let mut best_conf = f32::NEG_INFINITY;
        for (si, spec_outputs) in all_outputs.iter().enumerate() {
            let conf = spec_outputs[ex_idx]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            if conf > best_conf {
                best_conf = conf;
                best_spec = si;
            }
        }
        route_count[best_spec] += 1;
        route_count_per_source[best_spec][joint_sources[ex_idx] as usize] += 1;
    }
    println!(
        "{:<12}{:<14}{:<14}{:<14}",
        "specialist", "total", "from MNIST", "from Fashion"
    );
    for (si, spec) in specialists.iter().enumerate() {
        println!(
            "{:<12}{:<14}{:<14}{:<14}",
            spec.name,
            route_count[si],
            route_count_per_source[si][0],
            route_count_per_source[si][1],
        );
    }
}
