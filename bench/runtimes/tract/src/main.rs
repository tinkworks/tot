//! Candidate 2: `tract` (pure Rust) running `gen`'s ONNX files. Two plans are built from the file:
//! one optimized for a single row, one for `BATCH` rows, each with a state spawned once and reused.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]

use rt_common::{Args, BATCH, FEATURES, TestSet, measure};
use std::time::Instant;
use tract_onnx::prelude::*;

type State = TypedSimpleState;

fn plan(path: &std::path::Path, rows: usize) -> TractResult<State> {
    tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact([rows, FEATURES]).into())?
        .into_optimized()?
        .into_runnable()?
        .spawn()
}

/// The probability of class 1 for each row: the last column of the output named `prob`.
fn probs(state: &mut State, rows: &[f32]) -> Vec<f32> {
    let n = rows.len() / FEATURES;
    let input = Tensor::from_shape(&[n, FEATURES], rows).expect("input tensor");
    let out = state.run(tvec!(input.into())).expect("run");
    let prob = out.last().expect("an output");
    let view = prob.to_plain_array_view::<f32>().expect("f32 output");
    let cols = view.len() / n;
    view.iter().skip(cols - 1).step_by(cols).copied().collect()
}

fn main() -> TractResult<()> {
    let args = Args::parse();
    let data = TestSet::load(&args.dir, &args.model);
    let path = args.dir.join(format!("{}.onnx", args.model));
    let t = Instant::now();
    let mut one = plan(&path, 1)?;
    let load = t.elapsed();
    let mut many = plan(&path, BATCH)?;
    measure("tract", &args.model, load, &data, &mut |r| probs(&mut one, r)[0], &mut |rows| probs(&mut many, rows));
    Ok(())
}
