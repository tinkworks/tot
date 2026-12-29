//! `tot` — the model eval and regression gate CLI.

mod cmd;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "tot", version, about = "tot: eval and regression gate for small decision models")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Score a dataset with a string model and report precision, recall, curves and cost.
    Eval(cmd::eval::Args),
    /// The eval regression gate: re-evaluate every model with a baseline and fail on a regression.
    Gate(cmd::gate::Args),
    /// Build a dataset of lane outcomes from orchestrate's lane and review records, locally.
    Lanes(cmd::lanes::Args),
    /// Which checks to run for a trust level and a cost budget, with the reason for each.
    Plan(cmd::plan::Args),
    /// Train by recipes on the older examples of a dataset and compare their answers on the newest.
    Holdout(cmd::holdout::Args),
    /// List the runs that `tot train` and `tot eval` recorded, or compare two of them.
    Runs(cmd::runs::Args),
    /// Decide on inputs with a model: one JSON object per line in, one decision per line out.
    Score(cmd::score::Args),
    /// Train a linear or tree model from a dataset, by a recipe, into a model file.
    Train(cmd::train::Args),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Eval(a) => cmd::eval::run(a),
        Command::Gate(a) => cmd::gate::run(a),
        Command::Lanes(a) => cmd::lanes::run(a),
        Command::Plan(a) => cmd::plan::run(a),
        Command::Holdout(a) => cmd::holdout::run(a),
        Command::Runs(a) => cmd::runs::run(a),
        Command::Score(a) => cmd::score::run(a),
        Command::Train(a) => cmd::train::run(a),
    }
}
