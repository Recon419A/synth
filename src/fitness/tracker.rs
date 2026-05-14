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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tracker_has_zero_accuracy() {
        let t = FitnessTracker::new(100, 1);
        assert_eq!(t.weighted_accuracy(), 0.0);
        assert_eq!(t.total_seen(), 0);
    }

    #[test]
    fn single_correct_record_yields_full_accuracy() {
        let mut t = FitnessTracker::new(100, 1);
        t.record(true, 0);
        assert_eq!(t.weighted_accuracy(), 1.0);
        assert_eq!(t.total_seen(), 1);
    }

    #[test]
    fn single_incorrect_record_yields_zero_accuracy() {
        let mut t = FitnessTracker::new(100, 1);
        t.record(false, 0);
        assert_eq!(t.weighted_accuracy(), 0.0);
    }

    #[test]
    fn weighted_accuracy_favors_recent() {
        // 100-window. First 50 wrong, then 50 right.
        // Half-cosine weighting puts more mass on the back half (recent),
        // so weighted accuracy should be well above 0.5.
        let mut t = FitnessTracker::new(100, 1);
        for _ in 0..50 {
            t.record(false, 0);
        }
        for _ in 0..50 {
            t.record(true, 0);
        }
        let acc = t.weighted_accuracy();
        assert!(
            acc > 0.7,
            "recent-correct weighted accuracy should be well above 0.5, got {}",
            acc
        );
    }

    #[test]
    fn weighted_accuracy_punishes_recent_wrongs() {
        // Inverse of above: recent wrong, earlier right.
        let mut t = FitnessTracker::new(100, 1);
        for _ in 0..50 {
            t.record(true, 0);
        }
        for _ in 0..50 {
            t.record(false, 0);
        }
        let acc = t.weighted_accuracy();
        assert!(
            acc < 0.3,
            "recent-wrong weighted accuracy should be well below 0.5, got {}",
            acc
        );
    }

    #[test]
    fn ring_buffer_wraps_correctly() {
        // 10-window, push 100. weighted_accuracy considers only the last 10.
        let mut t = FitnessTracker::new(10, 1);
        for _ in 0..90 {
            t.record(false, 0);
        }
        for _ in 0..10 {
            t.record(true, 0);
        }
        let acc = t.weighted_accuracy();
        assert!(
            (acc - 1.0).abs() < 1e-6,
            "ring buffer of only-correct should yield 1.0, got {}",
            acc
        );
        assert_eq!(t.total_seen(), 100);
    }

    #[test]
    fn dataset_accuracy_isolates_per_dataset() {
        // 2 datasets. Record alternately: ds 0 all correct, ds 1 all wrong.
        let mut t = FitnessTracker::new(100, 2);
        for _ in 0..40 {
            t.record(true, 0);
            t.record(false, 1);
        }
        assert!(
            (t.dataset_accuracy(0) - 1.0).abs() < 1e-6,
            "dataset 0 should be 100% correct"
        );
        assert!(
            t.dataset_accuracy(1) < 1e-6,
            "dataset 1 should be 0% correct"
        );
    }

    #[test]
    fn score_penalises_more_connections() {
        let mut t = FitnessTracker::new(10, 1);
        for _ in 0..10 {
            t.record(true, 0);
        }
        let cheap = t.score(100);
        let expensive = t.score(10_000);
        assert!(
            cheap > expensive,
            "more connections must lower the score: cheap={} expensive={}",
            cheap,
            expensive,
        );
        // Penalty is 1e-6 per connection; difference of 9900 connections ~= 9.9e-3.
        let diff = cheap - expensive;
        assert!(
            (diff - 9.9e-3).abs() < 1e-5,
            "penalty should be 1e-6/conn, got diff {}",
            diff
        );
    }
}
