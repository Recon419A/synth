use rand::Rng;
use std::sync::Arc;

/// A loaded dataset: images (as f32 pixel vectors) and their labels.
pub struct Dataset {
    pub images: Vec<Vec<f32>>,
    pub labels: Vec<u8>,
}

/// Result of sampling: indices into the shared dataset storage.
/// Use with `DataStream::get_input()` to borrow the actual data.
pub struct SampledExample {
    pub dataset_idx: usize,
    pub example_idx: usize,
    pub label: usize,
    pub dataset_id: usize,
}

/// Streams examples from multiple datasets according to configurable mix ratios.
/// Datasets are shared via Arc so multiple DataStreams (one per niche) can reference
/// the same underlying data without cloning, and can be sent across threads.
pub struct DataStream {
    datasets: Arc<Vec<Dataset>>,
    /// Mix ratios (must sum to ~1.0). E.g. [0.8, 0.2] for 80% dataset 0, 20% dataset 1.
    ratios: Vec<f32>,
    /// Cumulative ratios for weighted random selection. E.g. [0.8, 1.0].
    cumulative: Vec<f32>,
    /// Label offset per dataset. E.g. [0, 10] means dataset 1 labels are shifted by 10.
    label_offsets: Vec<usize>,
}

impl DataStream {
    /// Create a stream with explicit mix ratios and label offsets.
    pub fn new(
        datasets: Arc<Vec<Dataset>>,
        ratios: Vec<f32>,
        label_offsets: Vec<usize>,
    ) -> Self {
        assert_eq!(datasets.len(), ratios.len());
        assert_eq!(datasets.len(), label_offsets.len());
        assert!(!ratios.is_empty());

        // Filter out zero-ratio datasets for cumulative computation
        let mut cumulative = Vec::with_capacity(ratios.len());
        let mut running = 0.0f32;
        for &r in &ratios {
            running += r;
            cumulative.push(running);
        }
        // Normalize in case ratios don't sum to exactly 1.0
        if running > 0.0 {
            for c in &mut cumulative {
                *c /= running;
            }
        }

        DataStream {
            datasets,
            ratios,
            cumulative,
            label_offsets,
        }
    }

    /// Pick a random example — returns indices for zero-copy access.
    pub fn sample(&self, rng: &mut impl Rng) -> SampledExample {
        // Pick dataset by weighted random selection
        let roll: f32 = rng.random();
        let ds_idx = self
            .cumulative
            .iter()
            .position(|&c| roll < c)
            .unwrap_or(self.cumulative.len() - 1);

        // Pick random example from that dataset
        let dataset = &self.datasets[ds_idx];
        let ex_idx = rng.random_range(0..dataset.images.len());

        SampledExample {
            dataset_idx: ds_idx,
            example_idx: ex_idx,
            label: dataset.labels[ex_idx] as usize + self.label_offsets[ds_idx],
            dataset_id: ds_idx,
        }
    }

    /// Borrow the input data for a sampled example.
    pub fn get_input(&self, sample: &SampledExample) -> &[f32] {
        &self.datasets[sample.dataset_idx].images[sample.example_idx]
    }

    pub fn total_examples(&self) -> usize {
        self.datasets.iter().map(|d| d.images.len()).sum()
    }

    /// Returns the mix ratios.
    pub fn ratios(&self) -> &[f32] {
        &self.ratios
    }

    /// Borrow the underlying datasets (for cross-evaluation etc).
    pub fn datasets(&self) -> &[Dataset] {
        &self.datasets
    }
}
