use rand::Rng;
use rand::seq::SliceRandom;

pub struct Example {
    pub input: Vec<f32>,
    pub label: usize,
    /// Which dataset this example came from (for analysis).
    pub dataset_id: usize,
}

/// Streams interleaved examples from multiple datasets in random order.
pub struct DataStream {
    datasets: Vec<(Vec<Vec<f32>>, Vec<u8>)>,
    /// (dataset_idx, example_idx) pairs, shuffled.
    indices: Vec<(usize, usize)>,
    cursor: usize,
}

impl DataStream {
    pub fn new(datasets: Vec<(Vec<Vec<f32>>, Vec<u8>)>, rng: &mut impl Rng) -> Self {
        let mut indices = Vec::new();
        for (ds_idx, (images, _)) in datasets.iter().enumerate() {
            for ex_idx in 0..images.len() {
                indices.push((ds_idx, ex_idx));
            }
        }
        indices.shuffle(rng);

        DataStream {
            datasets,
            indices,
            cursor: 0,
        }
    }

    pub fn next_example(&mut self, rng: &mut impl Rng) -> Example {
        if self.cursor >= self.indices.len() {
            self.indices.shuffle(rng);
            self.cursor = 0;
        }
        let (ds_idx, ex_idx) = self.indices[self.cursor];
        self.cursor += 1;
        Example {
            input: self.datasets[ds_idx].0[ex_idx].clone(),
            label: self.datasets[ds_idx].1[ex_idx] as usize,
            dataset_id: ds_idx,
        }
    }

    pub fn total_examples(&self) -> usize {
        self.indices.len()
    }
}
