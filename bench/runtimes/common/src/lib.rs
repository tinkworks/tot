//! What every prototype shares: the toy problem (synthetic data from a fixed seed), the files `gen`
//! writes, and the measurement harness each runtime binary calls with its own `decide` closure.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Features per input row.
pub const FEATURES: usize = 32;
/// Rows in the training set (only `gen` uses it).
pub const TRAIN_ROWS: usize = 20_000;
/// Rows in the test set every runtime scores.
pub const TEST_ROWS: usize = 10_000;
/// The decision threshold on the probability.
pub const THRESHOLD: f32 = 0.5;
/// The models, in the order the docs list them.
pub const MODELS: [&str; 3] = ["linear", "gbdt", "mlp"];

/// splitmix64: a small, seeded, platform-independent generator, so the data is the same everywhere.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `rows` rows of `FEATURES` standard-normal features, row-major, and a 0/1 label drawn from a
/// logistic of a mostly linear signal with a few interactions and steps, so trees and nets have
/// something linear models miss.
pub fn dataset(rows: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let mut x = Vec::with_capacity(rows * FEATURES);
    let mut y = Vec::with_capacity(rows);
    for _ in 0..rows {
        let row: Vec<f64> = (0..FEATURES).map(|_| rng.normal()).collect();
        let mut s = -0.3;
        for (i, v) in row.iter().take(12).enumerate() {
            s += v * (1.0 - i as f64 / 12.0);
        }
        s += 1.5 * row[12] * row[13];
        s += if row[14] > 0.5 { 1.2 } else { -0.4 };
        s += 0.8 * (row[15].abs() - 0.8);
        y.push(u8::from(rng.uniform() < sigmoid(2.0 * s)));
        x.extend(row.iter().map(|&v| v as f32));
    }
    (x, y)
}

pub fn write_f32s(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

pub fn read_f32s(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// `<binary> <model> <dir>`: which model to load and the directory `gen` wrote.
pub struct Args {
    pub model: String,
    pub dir: PathBuf,
}

impl Args {
    pub fn parse() -> Self {
        let mut args = std::env::args().skip(1);
        let usage = "usage: <binary> linear|gbdt|mlp <models dir>";
        let model = args.next().expect(usage);
        assert!(MODELS.contains(&model.as_str()), "{usage}");
        let dir = PathBuf::from(args.next().expect(usage));
        Self { model, dir }
    }
}

/// The test set and `gen`'s reference probabilities for one model.
pub struct TestSet {
    pub x: Vec<f32>,
    pub y: Vec<u8>,
    pub reference: Vec<f32>,
}

impl TestSet {
    pub fn load(dir: &Path, model: &str) -> Self {
        let x = read_f32s(&dir.join("test-x.f32"));
        let y = std::fs::read(dir.join("test-y.u8")).expect("test-y.u8");
        let reference = read_f32s(&dir.join(format!("ref-{model}.f32")));
        assert_eq!(x.len(), TEST_ROWS * FEATURES);
        assert_eq!(y.len(), TEST_ROWS);
        assert_eq!(reference.len(), TEST_ROWS);
        Self { x, y, reference }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let i = i % TEST_ROWS;
        &self.x[i * FEATURES..(i + 1) * FEATURES]
    }
}

/// Decisions timed one by one for the percentiles, and again untimed for throughput: as many as
/// fit in about two seconds at the warm-up's rate, within these bounds.
const TIMED_MIN: usize = 5_000;
const TIMED_MAX: usize = 200_000;
/// Rows per call in the batched throughput run.
pub const BATCH: usize = 1_000;

/// Runs the measurement and prints one JSON line.
///
/// `decide` scores one row (batch of 1, as a server deciding per request would). `batch` scores
/// `BATCH` consecutive rows in one call and returns their probabilities.
pub fn measure(
    runtime: &str,
    model: &str,
    load: Duration,
    data: &TestSet,
    decide: &mut dyn FnMut(&[f32]) -> f32,
    batch: &mut dyn FnMut(&[f32]) -> Vec<f32>,
) {
    // Agreement with gen's reference, and accuracy; this pass doubles as the first warm-up.
    let mut max_diff = 0f32;
    let mut flipped = 0usize;
    let mut correct = 0usize;
    for i in 0..TEST_ROWS {
        let p = decide(data.row(i));
        max_diff = max_diff.max((p - data.reference[i]).abs());
        flipped += usize::from((p >= THRESHOLD) != (data.reference[i] >= THRESHOLD));
        correct += usize::from(u8::from(p >= THRESHOLD) == data.y[i]);
    }
    let mut batch_diff = 0f32;
    for start in (0..TEST_ROWS).step_by(BATCH) {
        let ps = batch(&data.x[start * FEATURES..(start + BATCH) * FEATURES]);
        assert_eq!(ps.len(), BATCH);
        for (j, p) in ps.iter().enumerate() {
            batch_diff = batch_diff.max((p - data.reference[start + j]).abs());
        }
    }

    // Warm-up: a second pass, then at least half a second of decisions.
    let warm = Instant::now();
    let mut i = 0;
    while warm.elapsed() < Duration::from_millis(500) || i < TEST_ROWS {
        black_box(decide(black_box(data.row(i))));
        i += 1;
    }
    let rate = i as f64 / warm.elapsed().as_secs_f64();
    let timed = ((rate * 2.0) as usize).clamp(TIMED_MIN, TIMED_MAX);

    // Latency: each decision timed on its own. Instant has the OS clock's resolution (on macOS,
    // 1/24 MHz = 41.7 ns), so values under about 100 ns are coarse; the throughput below is not.
    let mut ns = Vec::with_capacity(timed);
    for i in 0..timed {
        let row = data.row(i);
        let t = Instant::now();
        black_box(decide(black_box(row)));
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let pct = |q: f64| ns[((ns.len() as f64 * q) as usize).min(ns.len() - 1)];

    // Throughput, one row per call.
    let t = Instant::now();
    for i in 0..timed {
        black_box(decide(black_box(data.row(i))));
    }
    let per_sec_1 = timed as f64 / t.elapsed().as_secs_f64();

    // Throughput, BATCH rows per call.
    let calls = (timed / BATCH).max(5);
    let t = Instant::now();
    for c in 0..calls {
        let start = (c * BATCH) % TEST_ROWS;
        black_box(batch(black_box(&data.x[start * FEATURES..(start + BATCH) * FEATURES])));
    }
    let per_sec_batch = (calls * BATCH) as f64 / t.elapsed().as_secs_f64();

    println!(
        "{{\"runtime\":\"{runtime}\",\"model\":\"{model}\",\"load_us\":{},\"p50_ns\":{},\"p99_ns\":{},\
         \"per_sec_1\":{per_sec_1:.0},\"per_sec_batch\":{per_sec_batch:.0},\"accuracy\":{:.4},\
         \"max_abs_diff\":{max_diff:e},\"batch_max_abs_diff\":{batch_diff:e},\"flipped\":{flipped},\"timed\":{timed}}}",
        load.as_micros(),
        pct(0.50),
        pct(0.99),
        correct as f64 / TEST_ROWS as f64,
    );
}
