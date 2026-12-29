//! Time the same H3 batches as tools/benchmark.py without Python or NumPy.
use rosetta_ptf::Model;
use std::{hint::black_box, time::Instant};

const SOILS: [[f64; 4]; 3] = [
    [45.0, 35.0, 20.0, 1.45],
    [90.0, 5.0, 5.0, 1.60],
    [15.0, 15.0, 70.0, 1.05],
];

fn main() {
    let expected = SOILS.map(|soil| Model::H3.predict(&soil).unwrap());
    for (size, calls) in [(1, 100), (100, 10), (10_000, 1)] {
        let rows: Vec<_> = SOILS.into_iter().cycle().take(size).collect();

        // Warm up Rayon and check all seven properties before starting the clock.
        let warmup = Model::H3.predict_batch(&rows);
        assert_eq!(warmup.len(), size);
        for (i, result) in warmup.into_iter().enumerate() {
            assert_eq!(result.unwrap(), expected[i % SOILS.len()]);
        }

        let mut trials = [0.0; 7];
        for trial in &mut trials {
            let start = Instant::now();
            for _ in 0..calls {
                black_box(Model::H3.predict_batch(black_box(&rows)));
            }
            *trial = start.elapsed().as_secs_f64() / f64::from(calls);
        }
        trials.sort_unstable_by(f64::total_cmp);
        let seconds = trials[trials.len() / 2];
        println!(
            "{size} rows/call, {:.3} ms per call, {:.0} rows/s",
            seconds * 1e3,
            size as f64 / seconds
        );
    }
}
