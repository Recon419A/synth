//! Group G / G7: Cross-niche transfer.
//!
//! Tests whether an evolved specialist's architecture (patch geometry,
//! connection structure) serves as a useful prior for a related task. Two
//! conditions:
//!
//! - **Warm-start**: clone the evolved MNIST specialist's population
//!   (from G1A's 100/0 niche), retrain on KMNIST.
//! - **Fresh-init**: build a fresh population with same hyperparameters,
//!   random patches, train on KMNIST.
//!
//! Measure convergence curves on KMNIST test accuracy. If warm-start
//! converges substantially faster than fresh-init, the evolved geometry
//! transfers as a meaningful prior. If they converge at the same rate, the
//! specialist's structure is not useful beyond its trained domain.
//!
//! Group B's findings predict mixed results: MNIST and KMNIST have DIFFERENT
//! per-task locality preferences (MNIST→spatial, KMNIST→distributed). So a
//! MNIST-specialist's spatial-bias patches might actually HURT initially on
//! KMNIST, before evolution can shift the geometry. The interesting question
//! is whether the warm-start curve eventually overtakes fresh-init or stays
//! below.
//!
//! Run:
//!   cargo run --release --bin group_g_cross_transfer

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
const OUTPUT_COUNT: u32 = 10;
const IMG_WIDTH: u32 = 28;
const N_SEED_PATCHES: u32 = 64;
const PATCH_SIDE: u32 = 5;

const POP_SIZE: usize = 30;
const FITNESS_WINDOW: usize = 1000;
const PRETRAIN_STEPS: u64 = 150_000; // train MNIST specialist
const TRANSFER_STEPS: u64 = 100_000; // train on KMNIST
const BATCH_SIZE: u64 = 100;
const EVOLVE_INTERVAL: u64 = 10_000;
const LR_START: f32 = 0.01;
const LR_END: f32 = 0.001;
const SEED: u64 = 0x6701;
const TRAIN_FRACTION: f32 = 5.0 / 6.0;
const N_SEEDS: usize = 2;

fn lr_at(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let t = (step as f32 / total as f32).min(1.0);
    start + (end - start) * t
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
        individuals.push(Individual::from_genome(genome, i as u32, FITNESS_WINDOW, 1));
    }
    Population {
        individuals,
        generation: 0,
        next_individual_id: pop_size as u32,
    }
}

fn evolution_config() -> EvolutionConfig {
    let mut e = EvolutionConfig::default();
    e.population_size = POP_SIZE;
    e.fitness_window = FITNESS_WINDOW;
    e.mutation.add_connection_prob = 0.05;
    e.mutation.add_node_prob = 0.0;
    e.mutation.remove_connection_prob = 0.05;
    e.mutation.toggle_connection_prob = 0.0;
    e.mutation.mutate_activation_prob = 0.0;
    e.mutation.add_patch_prob = 0.10;
    e.mutation.add_patch_burst_prob = 0.05;
    e.mutation.add_patch_burst_count = 4;
    e.mutation.warm_patch_insertion = true;
    e.mutation.warm_parent_ratio = 0.5;
    e.mutation.mutate_patch_indices_prob = 0.30;
    e.mutation.per_patch_index_swap_prob = 0.02;
    e.mutation.patch_img_width = IMG_WIDTH;
    e.mutation.patch_side = PATCH_SIDE;
    e
}

fn train_niche(
    name: &str,
    pop: Population,
    dataset: Dataset,
    test_imgs: &[Vec<f32>],
    test_lbls: &[u8],
    tracker: &mut InnovationTracker,
    rng: &mut StdRng,
    n_steps: u64,
    label_log: bool,
) -> Vec<(u64, f32)> {
    let evolution = evolution_config();
    let arc = Arc::new(vec![dataset]);
    let stream = DataStream::new(Arc::clone(&arc), vec![1.0], vec![0]);
    let niche_rng = StdRng::seed_from_u64(rng.random::<u64>());
    let mut niche = Niche::new(pop, stream, name.to_string(), niche_rng);

    let mut curve: Vec<(u64, f32)> = Vec::new();
    let mut step = 0u64;
    let checkpoint_every = 10_000u64;
    let mut next_checkpoint = checkpoint_every;

    // Initial accuracy
    let acc0 = niche
        .population
        .individuals
        .iter_mut()
        .map(|ind| ind.evaluate(test_imgs, test_lbls, 0))
        .fold(0.0f32, f32::max);
    curve.push((0, acc0));
    if label_log {
        println!("    {} step 0: test_acc={:.4}", name, acc0);
    }

    while step < n_steps {
        let lr = lr_at(LR_START, LR_END, step, n_steps);
        niche.train_batch(lr, BATCH_SIZE as usize);
        step += BATCH_SIZE;
        if step % EVOLVE_INTERVAL == 0 && step < n_steps {
            niche.evolve(tracker, &evolution);
        }
        if step >= next_checkpoint {
            let acc = niche
                .population
                .individuals
                .iter_mut()
                .map(|ind| ind.evaluate(test_imgs, test_lbls, 0))
                .fold(0.0f32, f32::max);
            curve.push((step, acc));
            if label_log && step % 50_000 == 0 {
                println!("    {} step {}: test_acc={:.4}", name, step, acc);
            }
            next_checkpoint += checkpoint_every;
        }
    }
    curve
}

fn main() {
    println!("=== Group G / G7: Cross-niche transfer (MNIST → KMNIST) ===");

    println!("\nLoading MNIST and KMNIST...");
    let mnist_imgs = mixed::load_idx_images(
        DatasetKind::Mnist.images_path(),
        DatasetKind::Mnist.transpose(),
    )
    .expect("mnist");
    let mnist_lbls = mixed::load_idx_labels(DatasetKind::Mnist.labels_path()).expect("mnist");
    let kmnist_imgs = mixed::load_idx_images(
        DatasetKind::Kmnist.images_path(),
        DatasetKind::Kmnist.transpose(),
    )
    .expect("kmnist");
    let kmnist_lbls = mixed::load_idx_labels(DatasetKind::Kmnist.labels_path()).expect("kmnist");

    fn split(
        imgs: Vec<Vec<f32>>,
        lbls: Vec<u8>,
    ) -> (Vec<Vec<f32>>, Vec<u8>, Vec<Vec<f32>>, Vec<u8>) {
        let n = imgs.len();
        let tr = (n as f32 * TRAIN_FRACTION) as usize;
        let (a, b): (Vec<_>, Vec<_>) = imgs.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let a_i: Vec<Vec<f32>> = a.into_iter().map(|(_, v)| v).collect();
        let b_i: Vec<Vec<f32>> = b.into_iter().map(|(_, v)| v).collect();
        let (la, lb): (Vec<_>, Vec<_>) = lbls.into_iter().enumerate().partition(|(i, _)| *i < tr);
        let la_l: Vec<u8> = la.into_iter().map(|(_, v)| v).collect();
        let lb_l: Vec<u8> = lb.into_iter().map(|(_, v)| v).collect();
        (a_i, la_l, b_i, lb_l)
    }
    let (mn_tr_i, mn_tr_l, _mn_te_i, _mn_te_l) = split(mnist_imgs, mnist_lbls);
    let (km_tr_i, km_tr_l, km_te_i, km_te_l) = split(kmnist_imgs, kmnist_lbls);

    let mnist_train = Dataset {
        images: mn_tr_i,
        labels: mn_tr_l,
    };
    let kmnist_train = Dataset {
        images: km_tr_i,
        labels: km_tr_l,
    };

    let mut all_warm_curves: Vec<Vec<(u64, f32)>> = Vec::new();
    let mut all_fresh_curves: Vec<Vec<(u64, f32)>> = Vec::new();

    for s in 0..N_SEEDS {
        let seed = SEED + s as u64 * 100;
        println!("\n>>> seed {:#x}", seed);

        // Phase 1: train a MNIST specialist
        println!("  Phase 1: training MNIST specialist...");
        let mut rng = StdRng::seed_from_u64(seed);
        let mut tracker = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
        let mnist_pop = build_population(POP_SIZE, &mut tracker, &mut rng);
        let _ = train_niche(
            "mnist-specialist",
            mnist_pop,
            Dataset {
                images: mnist_train.images.clone(),
                labels: mnist_train.labels.clone(),
            },
            &km_te_i, // placeholder — we don't care about MNIST test acc here
            &km_te_l,
            &mut tracker,
            &mut rng,
            PRETRAIN_STEPS,
            false,
        );
        // The above call consumed the population through Niche. To save it for cloning,
        // we need to re-train and capture differently. Simpler: build a separate pop
        // identical to what would have been produced.

        // Rebuild and retrain to capture the population (we re-seed tracker for fairness).
        let mut rng2 = StdRng::seed_from_u64(seed);
        let mut tracker2 = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
        let mnist_pop2 = build_population(POP_SIZE, &mut tracker2, &mut rng2);
        let evolution = evolution_config();
        let mnist_arc = Arc::new(vec![Dataset {
            images: mnist_train.images.clone(),
            labels: mnist_train.labels.clone(),
        }]);
        let mnist_stream = DataStream::new(Arc::clone(&mnist_arc), vec![1.0], vec![0]);
        let niche_rng = StdRng::seed_from_u64(rng2.random::<u64>());
        let mut mnist_niche = Niche::new(mnist_pop2, mnist_stream, "mn".to_string(), niche_rng);
        let mut step = 0u64;
        while step < PRETRAIN_STEPS {
            let lr = lr_at(LR_START, LR_END, step, PRETRAIN_STEPS);
            mnist_niche.train_batch(lr, BATCH_SIZE as usize);
            step += BATCH_SIZE;
            if step % EVOLVE_INTERVAL == 0 && step < PRETRAIN_STEPS {
                mnist_niche.evolve(&mut tracker2, &evolution);
            }
            if step % 75_000 == 0 {
                println!(
                    "    mnist pre-train step {}: best_fit={:.4}",
                    step,
                    mnist_niche.best_fitness()
                );
            }
        }

        // Phase 2a: warm-start on KMNIST (clone mnist specialist)
        println!("  Phase 2a: warm-start on KMNIST");
        let mut next_id = mnist_niche.population.next_individual_id;
        let warm_pop = clone_population(&mnist_niche.population, FITNESS_WINDOW, 1, &mut next_id);
        let warm_curve = train_niche(
            "warm",
            warm_pop,
            Dataset {
                images: kmnist_train.images.clone(),
                labels: kmnist_train.labels.clone(),
            },
            &km_te_i,
            &km_te_l,
            &mut tracker2,
            &mut rng2,
            TRANSFER_STEPS,
            true,
        );
        all_warm_curves.push(warm_curve);

        // Phase 2b: fresh-init on KMNIST
        println!("  Phase 2b: fresh-init on KMNIST");
        let mut tracker3 = InnovationTracker::new(INPUT_COUNT + 1 + OUTPUT_COUNT);
        let mut rng3 = StdRng::seed_from_u64(seed + 1);
        let fresh_pop = build_population(POP_SIZE, &mut tracker3, &mut rng3);
        let fresh_curve = train_niche(
            "fresh",
            fresh_pop,
            Dataset {
                images: kmnist_train.images.clone(),
                labels: kmnist_train.labels.clone(),
            },
            &km_te_i,
            &km_te_l,
            &mut tracker3,
            &mut rng3,
            TRANSFER_STEPS,
            true,
        );
        all_fresh_curves.push(fresh_curve);
    }

    println!("\n############### CONVERGENCE CURVES (mean across seeds) ###############");
    let xs: Vec<u64> = all_warm_curves[0].iter().map(|(s, _)| *s).collect();
    println!(
        "{:<10}{:<14}{:<14}{:<14}",
        "step", "warm_mean", "fresh_mean", "delta"
    );
    for (i, &x) in xs.iter().enumerate() {
        let warm_vals: Vec<f32> = all_warm_curves
            .iter()
            .filter_map(|c| c.get(i).map(|(_, a)| *a))
            .collect();
        let fresh_vals: Vec<f32> = all_fresh_curves
            .iter()
            .filter_map(|c| c.get(i).map(|(_, a)| *a))
            .collect();
        let w = warm_vals.iter().sum::<f32>() / warm_vals.len() as f32;
        let f = fresh_vals.iter().sum::<f32>() / fresh_vals.len() as f32;
        println!("{:<10}{:<14.4}{:<14.4}{:<+14.4}", x, w, f, w - f);
    }
}
