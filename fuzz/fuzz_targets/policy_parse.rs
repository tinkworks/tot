//! Policy files: no input panics, and a policy that parses plans every level at a tiny and an
//! unbounded budget, never skipping a required check, and writes back to an equal policy.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::policy::{Policy, TrustLevel};

fuzz_target!(|input: &[u8]| {
    if let Ok(policy) = Policy::parse(input) {
        for level in TrustLevel::ALL {
            for budget in [0, u64::MAX] {
                let plan = policy.plan(*level, budget);
                assert_eq!(plan.steps.len(), policy.checks.len());
                for check in &policy.checks {
                    if check.required_through.is_some_and(|r| *level <= r) {
                        assert!(plan.run().contains(&check.name.as_str()));
                    }
                }
            }
        }
        let json = policy.to_json().expect("a policy writes");
        assert_eq!(Policy::parse(json.as_bytes()), Ok(policy));
    }
});
