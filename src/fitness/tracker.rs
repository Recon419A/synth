use std::f32::consts::PI;

/// Per-dataset accuracy tracking over a rolling window.
struct DatasetCounter {
    /// Ring buffer: each entry is (correct, seen) — was this slot a correct prediction,
    /// and was this slot used at all for this dataset?
    correct: Vec<bool>,
    seen: Vec<bool>,
    cursor: usize,
    window_size: usize,
    total_correct: usize,
    total_seen: usize,
}

impl DatasetCounter {
    fn new(window_size: usize) -> Self {
        DatasetCounter {
            correct: vec![false; window_size],
            seen: vec![false; window_size],
            cursor: 0,
            window_size,
            total_correct: 0,
            total_seen: 0,
        }
    }

    fn record(&mut self, correct: bool) {
        // Remove old entry's contribution
        if self.seen[self.cursor] {
            self.total_seen -= 1;
            if self.correct[self.cursor] {
                self.total_correct -= 1;
            }
        }
        // Write new entry
        self.seen[self.cursor] = true;
        self.correct[self.cursor] = correct;
        self.total_seen += 1;
        if correct {
            self.total_correct += 1;
        }
        self.cursor = (self.cursor + 1) % self.window_size;
    }

    /// Advance cursor without recording (this dataset wasn't sampled this step).
    fn skip(&mut self) {
        if self.seen[self.cursor] {
            self.total_seen -= 1;
            if self.correct[self.cursor] {
                self.total_correct -= 1;
            }
        }
        self.seen[self.cursor] = false;
        self.correct[self.cursor] = false;
        self.cursor = (self.cursor + 1) % self.window_size;
    }

    fn accuracy(&self) -> f32 {
        if self.total_seen == 0 {
            return 0.0;
        }
        self.total_correct as f32 / self.total_seen as f32
    }
}

pub struct FitnessTracker {
    /// Ring buffer of recent results: true = correct prediction.
    results: Vec<bool>,
    /// Next write position in the ring buffer.
    cursor: usize,
    /// Total results recorded (may exceed window_size).
    total_seen: usize,
    /// Window size.
    window_size: usize,
    /// Per-dataset accuracy counters.
    dataset_counters: Vec<DatasetCounter>,
}

impl FitnessTracker {
    pub fn new(window_size: usize, num_datasets: usize) -> Self {
        let mut dataset_counters = Vec::with_capacity(num_datasets);
        for _ in 0..num_datasets {
            dataset_counters.push(DatasetCounter::new(window_size));
        }
        FitnessTracker {
            results: vec![false; window_size],
            cursor: 0,
            total_seen: 0,
            window_size,
            dataset_counters,
        }
    }

    pub fn record(&mut self, correct: bool, dataset_id: usize) {
        self.results[self.cursor] = correct;
        self.cursor = (self.cursor + 1) % self.window_size;
        self.total_seen += 1;

        // Update per-dataset counters
        for (i, counter) in self.dataset_counters.iter_mut().enumerate() {
            if i == dataset_id {
                counter.record(correct);
            } else {
                counter.skip();
            }
        }
    }

    /// Weighted accuracy over the window using half-cosine weighting.
    /// w(t) = (1 - cos(pi * t)) / 2, where t=0 is oldest, t=1 is newest.
    pub fn weighted_accuracy(&self) -> f32 {
        let n = self.total_seen.min(self.window_size);
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return if self.results[0] { 1.0 } else { 0.0 };
        }

        let mut weighted_sum = 0.0f32;
        let mut weight_total = 0.0f32;

        for i in 0..n {
            // Map ring buffer: i=0 is oldest in window, i=n-1 is newest
            let ring_idx = if self.total_seen >= self.window_size {
                (self.cursor + i) % self.window_size
            } else {
                i
            };

            let t = i as f32 / (n - 1) as f32;
            let weight = (1.0 - (PI * t).cos()) / 2.0;

            if self.results[ring_idx] {
                weighted_sum += weight;
            }
            weight_total += weight;
        }

        weighted_sum / weight_total
    }

    /// Composite fitness: weighted accuracy minus energy penalty.
    pub fn score(&self, active_connections: usize) -> f32 {
        let accuracy = self.weighted_accuracy();
        let energy_penalty = active_connections as f32 * 1e-6;
        accuracy - energy_penalty
    }

    /// Unweighted accuracy for a specific dataset over the rolling window.
    pub fn dataset_accuracy(&self, dataset_id: usize) -> f32 {
        if dataset_id < self.dataset_counters.len() {
            self.dataset_counters[dataset_id].accuracy()
        } else {
            0.0
        }
    }

    pub fn total_seen(&self) -> usize {
        self.total_seen
    }

    pub fn num_datasets(&self) -> usize {
        self.dataset_counters.len()
    }
}
