//! Benchmarks a shipped string model on a dataset: warm per-decision latency and throughput, or
//! `--cold` for model load and one decision (for process cold start, measured by the driver).
//!
//! ```bash
//! cargo build --release --locked -p tot --example bench_secret
//! target/release/examples/bench_secret models/secret.json datasets/secret-vs-not
//! target/release/examples/bench_secret models/secret.json --cold
//! target/release/examples/bench_secret models/secret.json datasets/secret-vs-not --report run.json
//! ```
//!
//! `--report FILE` also writes the run's numbers and machine as a perf-report report
//! (<https://github.com/tinkworks/perf-report>, docs/report.md), with the allocations per decision;
//! `scripts/ci/secret-speed.sh` compares such runs with main's.
//!
//! The reported per-decision path is `StringModel::decide` on a prepared `Candidate` (feature
//! extraction plus the linear model decision); `bench/secret/run.py` drives rounds, peak RSS and
//! cold-start wall time for `docs/benchmarks.md`.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a benchmark timing: bounded counts and nanos fit the target types"
)]

use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use serde_json::{Value, json};
use tot_core::dataset::{Limits, load as load_dataset};
use tot_model::classify::{Classifier, Context as ClassifyContext};
use tot_model::features::{self, Candidate, Context, StringModel};
use tot_model::{Limits as ModelLimits, Model as _, id_of, load as load_model};

fn context(meta: &BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"))
}

fn load_string_model(path: &Path) -> anyhow::Result<StringModel> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let limits = ModelLimits::default();
    let id = id_of(&bytes, &limits).with_context(|| format!("model {}", path.display()))?;
    let loaded = load_model(&bytes, &id, &limits).with_context(|| format!("model {}", path.display()))?;
    features::fits(loaded).with_context(|| format!("model {} does not read the string features", path.display()))
}

/// What one run measures.
#[derive(Debug)]
struct Numbers {
    p50_ns: u64,
    p99_ns: u64,
    per_sec: f64,
    timed: usize,
    /// Over one pass of the dataset, so it doesn't depend on how many decisions the clock allowed.
    allocations: f64,
}

/// Runs `decide` on each of `len` cases in turn: warm-up, latency of each call, throughput, then the
/// allocations of one pass.
fn measure(len: usize, mut decide: impl FnMut(usize) -> anyhow::Result<()>) -> anyhow::Result<Numbers> {
    anyhow::ensure!(len > 0, "dataset has no examples");
    let warm = Instant::now();
    let mut i = 0_usize;
    while warm.elapsed() < Duration::from_millis(300) || i < len {
        decide(i % len)?;
        i = i.saturating_add(1);
    }
    let rate = i as f64 / warm.elapsed().as_secs_f64();
    let timed = ((rate * 2.0) as usize).clamp(5_000, 200_000);

    let mut ns = Vec::with_capacity(timed);
    for i in 0..timed {
        let case = i % len;
        let t = Instant::now();
        decide(case)?;
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let pct = |q: f64| ns[((ns.len() as f64 * q) as usize).min(ns.len().saturating_sub(1))];
    let t = Instant::now();
    for i in 0..timed {
        decide(i % len)?;
    }
    let per_sec = timed as f64 / t.elapsed().as_secs_f64();
    let allocations = allocations_per_call(len, decide)?;
    Ok(Numbers { p50_ns: pct(0.50), p99_ns: pct(0.99), per_sec, timed, allocations })
}

/// The mean number of heap allocations of `decide`, over one pass of the `len` cases.
fn allocations_per_call(len: usize, mut decide: impl FnMut(usize) -> anyhow::Result<()>) -> anyhow::Result<f64> {
    let mut result = Ok(());
    let counted = allocation_counter::measure(|| result = (0..len).try_for_each(&mut decide));
    result?;
    Ok(counted.count_total as f64 / len as f64)
}

/// The run as a perf-report report, version 1.
fn report(numbers: &Numbers, machine: &Value) -> Value {
    let metric =
        |name: &str, value: Value, unit: &str, better: &str| json!({ "name": name, "value": value, "unit": unit, "better": better });
    json!({
        "version": 1,
        "machine": machine,
        "metrics": [
            metric("decision p50", json!(numbers.p50_ns), "ns", "lower"),
            metric("decision p99", json!(numbers.p99_ns), "ns", "lower"),
            metric("decisions per second", json!(numbers.per_sec), "1/s", "higher"),
            metric("allocations per decision", json!(numbers.allocations), "count", "lower"),
        ],
    })
}

/// The kind of machine this runs on, in the fields perf-report compares.
fn this_machine() -> anyhow::Result<Value> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "machdep.cpu.brand_string", "hw.memsize"]).output()?;
        let text = String::from_utf8(out.stdout)?;
        let (cpu, bytes) = text.trim().split_once('\n').context("sysctl did not give the cpu and the memory")?;
        return machine(cpu, bytes.trim().parse()?);
    }
    let read = |path: &str| std::fs::read_to_string(path).with_context(|| format!("reading {path} to name the machine"));
    let (cpu, bytes) = linux_machine(&read("/proc/cpuinfo")?, &read("/proc/meminfo")?)?;
    machine(&cpu, bytes)
}

fn machine(cpu: &str, memory_bytes: u64) -> anyhow::Result<Value> {
    let gib = (memory_bytes as f64 / f64::from(1_u32 << 30)).round() as u32;
    let cpus = std::thread::available_parallelism()?.get();
    Ok(json!({ "os": std::env::consts::OS, "arch": std::env::consts::ARCH, "cpu": cpu, "cpus": cpus, "memory_gib": gib }))
}

/// The cpu's name and the bytes of memory, from `/proc/cpuinfo` and `/proc/meminfo`.
fn linux_machine(cpuinfo: &str, meminfo: &str) -> anyhow::Result<(String, u64)> {
    let field = |text: &str, key: &str| {
        text.lines().filter_map(|line| line.split_once(':')).find(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().to_owned())
    };
    // Arm's cpuinfo has no name for the model.
    let cpu = field(cpuinfo, "model name").unwrap_or_else(|| std::env::consts::ARCH.to_owned());
    let memory = field(meminfo, "MemTotal").context("no MemTotal in /proc/meminfo")?;
    let kib: u64 = memory.trim_end_matches("kB").trim().parse().with_context(|| format!("MemTotal {memory:?}"))?;
    Ok((cpu, kib.saturating_mul(1024)))
}

#[derive(Debug, PartialEq)]
struct Args {
    model: String,
    dataset: String,
    cold: bool,
    classify: bool,
    report: Option<String>,
}

fn parse_args(mut from: impl Iterator<Item = String>) -> anyhow::Result<Args> {
    let mut args =
        Args { model: "models/secret.json".into(), dataset: "datasets/secret-vs-not".into(), cold: false, classify: false, report: None };
    let mut places = 0_u8;
    while let Some(arg) = from.next() {
        match (arg.as_str(), places) {
            ("--cold", _) => args.cold = true,
            ("--classify", _) => args.classify = true,
            ("--report", _) => args.report = Some(from.next().context("--report needs a file")?),
            (_, 0) if !arg.starts_with("--") => (args.model, places) = (arg, 1),
            (_, 1) if !arg.starts_with("--") => (args.dataset, places) = (arg, 2),
            _ => anyhow::bail!("unexpected argument {arg:?}"),
        }
    }
    anyhow::ensure!(!args.cold || args.report.is_none(), "--cold times one decision: it has no report");
    Ok(args)
}

/// Prints the run's line and, when asked, writes its report.
fn finish(args: &Args, mode: &str, load_us: u128, examples: usize, numbers: &Numbers) -> anyhow::Result<()> {
    let Numbers { p50_ns, p99_ns, per_sec, timed, .. } = numbers;
    println!(
        "{{\"mode\":\"{mode}\",\"load_us\":{load_us},\"p50_ns\":{p50_ns},\"p99_ns\":{p99_ns},\"per_sec\":{per_sec:.0},\"timed\":{timed},\"examples\":{examples}}}"
    );
    if let Some(path) = &args.report {
        std::fs::write(path, format!("{:#}\n", report(numbers, &this_machine()?))).with_context(|| format!("writing {path}"))?;
    }
    Ok(())
}

fn bench_classify(args: &Args, start: Instant) -> anyhow::Result<()> {
    let Args { model: model_path, dataset: dataset_path, .. } = args;
    let bytes = std::fs::read(Path::new(model_path)).with_context(|| format!("reading {model_path}"))?;
    let limits = ModelLimits::default();
    let pin = id_of(&bytes, &limits).with_context(|| format!("model {model_path}"))?;
    let classifier = Classifier::load(&bytes, &pin, &limits).with_context(|| format!("model {model_path}"))?;
    let ds = load_dataset(Path::new(dataset_path), None, &Limits::default()).with_context(|| format!("dataset {dataset_path}"))?;
    let cases: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = ds
        .examples()
        .iter()
        .map(|ex| {
            let before = ex.meta.get("prefix").map_or_else(Vec::new, |v| v.as_bytes().to_vec());
            let after = ex.meta.get("surrounding").map_or_else(Vec::new, |v| v.as_bytes().to_vec());
            (ex.input.as_deref().unwrap_or_default().as_bytes().to_vec(), before, after)
        })
        .collect();
    let load_us = start.elapsed().as_micros();
    let numbers = measure(cases.len(), |i| {
        let (candidate, before, after) = &cases[i];
        let ctx = ClassifyContext { before, after, kind: "high-entropy", truncated_before: false, truncated_after: false };
        black_box(classifier.classify(black_box(candidate), black_box(&ctx))?);
        Ok(())
    })?;
    finish(args, "classify", load_us, cases.len(), &numbers)
}

fn main() -> anyhow::Result<()> {
    let args = parse_args(std::env::args().skip(1))?;
    let start = Instant::now();
    if args.classify {
        return bench_classify(&args, start);
    }
    let model = load_string_model(Path::new(&args.model))?;
    if args.cold {
        let candidate = Candidate::new(b"ZZZZ-example-key", &Context::new().name(b"api_key"));
        let t = Instant::now();
        let decision = model.decide(black_box(&candidate))?;
        let decide_ns = t.elapsed().as_nanos() as u64;
        println!(
            "{{\"mode\":\"cold\",\"load_us\":{},\"decide_ns\":{decide_ns},\"positive\":{},\"margin\":{:.17e}}}",
            start.elapsed().as_micros(),
            decision.positive(),
            decision.margin()
        );
        return Ok(());
    }
    let dataset_path = &args.dataset;
    let ds = load_dataset(Path::new(dataset_path), None, &Limits::default()).with_context(|| format!("dataset {dataset_path}"))?;
    let candidates: Vec<Candidate> =
        ds.examples().iter().map(|ex| Candidate::new(ex.input.as_deref().unwrap_or_default().as_bytes(), &context(&ex.meta))).collect();
    let load_us = start.elapsed().as_micros();
    let numbers = measure(candidates.len(), |i| {
        black_box(model.decide(black_box(&candidates[i]))?);
        Ok(())
    })?;
    finish(&args, "warm", load_us, candidates.len(), &numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> anyhow::Result<Args> {
        parse_args(words.iter().map(ToString::to_string))
    }

    /// perf-report refuses unknown fields and other versions, so the whole document is the contract.
    #[test]
    fn a_report_has_the_fields_perf_report_reads() {
        let numbers = Numbers { p50_ns: 1_420, p99_ns: 15_000, per_sec: 333_000.5, timed: 5_000, allocations: 2.25 };
        let machine = json!({ "os": "linux", "arch": "x86_64", "cpu": "Example CPU", "cpus": 4, "memory_gib": 16 });
        let want = json!({
            "version": 1,
            "machine": machine,
            "metrics": [
                { "name": "decision p50", "value": 1_420, "unit": "ns", "better": "lower" },
                { "name": "decision p99", "value": 15_000, "unit": "ns", "better": "lower" },
                { "name": "decisions per second", "value": 333_000.5, "unit": "1/s", "better": "higher" },
                { "name": "allocations per decision", "value": 2.25, "unit": "count", "better": "lower" },
            ],
        });
        assert_eq!(report(&numbers, &machine), want);
    }

    #[test]
    fn allocations_are_the_mean_of_one_pass() {
        let sizes = [0_usize, 1, 3, 0];
        let count = || {
            allocations_per_call(sizes.len(), |i| {
                for _ in 0..sizes[i] {
                    black_box(Box::new(i));
                }
                Ok(())
            })
            .expect("no error")
        };
        assert_eq!(count().to_bits(), 1.0_f64.to_bits());
        assert_eq!(count().to_bits(), 1.0_f64.to_bits(), "a count is the same every time");
        assert!(allocations_per_call(1, |_| anyhow::bail!("refused")).is_err());
    }

    #[test]
    fn linux_names_its_cpu_and_memory() {
        let (cpu, bytes) =
            linux_machine("processor\t: 0\nmodel name\t: Example CPU @ 2.20GHz\n", "MemTotal:       16384000 kB\nMemFree: 1 kB\n")
                .expect("machine");
        assert_eq!((cpu.as_str(), bytes), ("Example CPU @ 2.20GHz", 16_384_000 * 1024));
        assert_eq!(machine(&cpu, bytes).expect("machine")["memory_gib"], 16);
        let (arm, _) = linux_machine("processor\t: 0\n", "MemTotal: 1024 kB\n").expect("machine");
        assert_eq!(arm, std::env::consts::ARCH);
        assert!(linux_machine("", "MemFree: 1 kB\n").is_err());
    }

    #[test]
    fn arguments_keep_their_places_around_the_flags() {
        let got = args(&["m.json", "--report", "out.json", "data", "--classify"]).expect("arguments");
        let want = Args { model: "m.json".into(), dataset: "data".into(), cold: false, classify: true, report: Some("out.json".into()) };
        assert_eq!(got, want);
        assert_eq!(args(&[]).expect("defaults").model, "models/secret.json");
        for refused in [&["--report"][..], &["--cold", "--report", "f"], &["--unknown"], &["a", "b", "c"]] {
            assert!(args(refused).is_err(), "{refused:?}");
        }
    }
}
