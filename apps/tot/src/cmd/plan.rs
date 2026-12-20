//! `tot plan`: which checks to run for a trust level and a cost budget (docs/policy.md).
//!
//! Reads a policy file and prints the plan, one line for each check with its reason. It only
//! advises: it changes no one's level and its exit status does not depend on the plan, so a budget
//! the required checks overrun still exits 0, with the overrun said in the output.

use std::path::PathBuf;

use anyhow::Context as _;
use tot_model::policy::{Policy, TrustLevel};

#[derive(clap::Args)]
pub(crate) struct Args {
    /// The policy file (JSON).
    policy: PathBuf,
    /// The sender's trust level: stranger, vetted, contributor, collaborator, maintainer or owner.
    #[arg(long, value_parser = parse_level)]
    level: TrustLevel,
    /// What the checks may cost in all, in nanoseconds.
    #[arg(long = "budget-ns")]
    budget_ns: u64,
}

fn parse_level(name: &str) -> Result<TrustLevel, String> {
    TrustLevel::parse(name).ok_or_else(|| {
        let names: Vec<&str> = TrustLevel::ALL.iter().map(|l| l.as_str()).collect();
        format!("unknown level {name:?}; one of {}", names.join(", "))
    })
}

pub(crate) fn run(args: Args) -> anyhow::Result<()> {
    let bytes = std::fs::read(&args.policy).with_context(|| format!("reading {}", args.policy.display()))?;
    let policy = Policy::parse(&bytes).with_context(|| format!("policy {}", args.policy.display()))?;
    for line in policy.plan(args.level, args.budget_ns).explain() {
        println!("{line}");
    }
    Ok(())
}
