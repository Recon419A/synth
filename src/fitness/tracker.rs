use std::f32::consts::PI;

pub struct FitnessTracker {
    /// Ring buffer of recent results: true = correct prediction.
    results: Vec<bool>,
    /// Next write position in the ring buffer.
    cursor: usize,
    /// Total results recorded (may exceed window_size).
    total_seen: usize,
    /// Window size.
    window_size: usize,
}

impl FitnessTracker {
    pub fn new(window_size: usize) -> Self {
        FitnessTracker {
            results: vec![false; window_size],
            cursor: 0,
            total_seen: 0,
            window_size,
        }
    }

    pub fn record(&mut self, correct: bool) {
        self.results[self.cursor] = correct;
        self.cursor = (self.cursor + 1) % self.window_size;
        self.total_seen += 1;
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

    pub fn total_seen(&self) -> usize {
        self.total_seen
    }
}
