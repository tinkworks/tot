//! Candidate 3: `ort`, Microsoft's ONNX Runtime (C++) behind a Rust API, running `gen`'s ONNX
//! files. One thread per session (a server deciding per request would not fan one decision out),
//! full graph optimization, inputs passed as views without a copy.
//!
//! CPU only: on macOS, `ort` 2.0.0-rc.15 registers the CoreML execution provider by default
//! (`AutoDevicePolicy::MaxEfficiency`), so the session asks for `PreferCPU`. With
//! `RT_ORT_DEVICE=default` it keeps ort's default instead, reported as runtime `ort-default`.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]

use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::TensorRef;
use rt_common::{Args, FEATURES, TestSet, measure};
use std::time::Instant;

fn session(env: &ort::environment::Environment, path: &std::path::Path, cpu_only: bool) -> Session {
    let mut builder = Session::builder(env).expect("session builder");
    if cpu_only {
        builder = builder.with_auto_device(AutoDevicePolicy::PreferCPU).expect("device policy");
    }
    builder
        .with_optimization_level(GraphOptimizationLevel::All)
        .expect("optimization level")
        .with_intra_threads(1)
        .expect("intra threads")
        .with_inter_threads(1)
        .expect("inter threads")
        .commit_from_file(path)
        .expect("load model")
}

/// The probability of class 1 for each row: the last column of the output named `prob`.
fn probs(session: &mut Session, rows: &[f32]) -> Vec<f32> {
    let n = rows.len() / FEATURES;
    let input = TensorRef::from_array_view(([n, FEATURES], rows)).expect("input view");
    let out = session.run(ort::inputs!["X" => input]).expect("run");
    let (_, prob) = out["prob"].try_extract_tensor::<f32>().expect("f32 output");
    let cols = prob.len() / n;
    prob.iter().skip(cols - 1).step_by(cols).copied().collect()
}

fn main() {
    let args = Args::parse();
    let data = TestSet::load(&args.dir, &args.model);
    let path = args.dir.join(format!("{}.onnx", args.model));
    let cpu_only = std::env::var("RT_ORT_DEVICE").as_deref() != Ok("default");
    let name = if cpu_only { "ort" } else { "ort-default" };
    let t = Instant::now();
    let env = ort::init().with_name("rt-ort").build().expect("ort environment");
    let mut one = session(&env, &path, cpu_only);
    let load = t.elapsed();
    let mut many = session(&env, &path, cpu_only);
    measure(name, &args.model, load, &data, &mut |r| probs(&mut one, r)[0], &mut |rows| probs(&mut many, rows));
}
