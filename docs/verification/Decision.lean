/-! Decision invariants checked in Lean (#25).

The two properties of tot's current decision path that must never break, stated over a small
model of `tot_model`'s `Decision` (`crates/tot-model/src/decision.rs`):

1. **A decision always has an explanation.** In Rust a `Decision` has private fields and one
   constructor, `Decision::new`, which takes an `Explanation` and refuses an empty one
   (`EvalError::EmptyExplanation`). Here `Decision` has a mandatory `explanation : Explanation`
   field and `Explanation` has a mandatory non-empty `terms` list, so a decision without an
   explanation cannot be built at all.
2. **Thresholds compare as stated.** The verdict is `margin >= threshold` on the raw margin, with
   the margin the explanation's sum in its order (bias first, then each term). The `positive`
   definition is that comparison, and the theorem states both directions.

This file covers the current decision path, not the proposed runtime model swap: that is
`ModelSwap.tla`. `docs/verification.md` says how each is checked and how to run Lean:
`scripts/verify.sh lean` (or `lean docs/verification/Decision.lean`).
-/

namespace TotVerification

/-- A rational number: the decision model's arithmetic abstracted from `f64` for this proof (the
exact bit-level arithmetic is pinned by `tot-model`'s golden and `bit_exact` tests). -/
abbrev Value := Rat

/-- One term the margin was summed from. -/
structure Term where
  feature : Nat
  value : Value
  deriving Repr, DecidableEq

/-- How the margin was reached: a bias and at least one term. The Rust constructors (`Linear`
and `Trees`) both refuse an empty explanation, which this `nonempty` field states in the type. -/
structure Explanation where
  bias : Value
  terms : List Term
  nonempty : terms ≠ []
  deriving Repr

/-- The raw margin: the bias, then each term's value in order (the format's one fixed order). -/
def Explanation.margin (e : Explanation) : Value :=
  e.terms.foldl (fun acc t => acc + t.value) e.bias

/-- A decision always carries its explanation; there is no constructor without one. -/
structure Decision where
  explanation : Explanation
  threshold : Value
  deriving Repr

def Decision.margin (d : Decision) : Value :=
  d.explanation.margin

/-- The verdict compares the raw margin with the threshold: positive when `margin >= threshold`. -/
def Decision.positive (d : Decision) : Bool :=
  decide (d.margin ≥ d.threshold)

/-- Invariant 1: a decision always has a non-empty explanation to show. -/
theorem decision_has_explanation (d : Decision) : d.explanation.terms ≠ [] :=
  d.explanation.nonempty

/-- The margin is exactly the explanation summed in its order. -/
theorem margin_is_explanation_sum (d : Decision) :
    d.margin = d.explanation.margin := rfl

/-- Invariant 2a: a positive verdict means the margin is at or above the threshold. -/
theorem threshold_positive_iff (d : Decision) :
    d.positive = true ↔ d.margin ≥ d.threshold := by
  unfold Decision.positive
  exact decide_eq_true_iff

/-- Invariant 2b: a negative verdict means the margin is below the threshold (no third answer). -/
theorem threshold_negative_iff (d : Decision) :
    d.positive = false ↔ ¬ (d.margin ≥ d.threshold) := by
  unfold Decision.positive
  simp

end TotVerification
