- Added the TLA+ `ModelSwap` design spec (proposed model load/swap state machine: no half-loaded
  model is ever published or used for a decision) and Lean checks for the two current decision
  invariants (a decision has a non-empty explanation; the verdict is `margin >= threshold`),
  checked with `scripts/verify.sh tla` and `scripts/verify.sh lean`.
