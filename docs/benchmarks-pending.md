# Not yet measured

Claims with no number until a row in [benchmarks.md](benchmarks.md) backs them.

This file holds only independent `- ` bullets: no tables, headings or text whose meaning depends
on order. `.gitattributes` gives it `merge=union`, so two PRs that each add a bullet merge without
a conflict, and union keeps both sides' lines, which is only safe for that shape. When a claim gets
a row, delete its bullet.

The template's own bullets were deleted with its measurement rows.
- The cost of the moderation and trust models (milestones 4 and 5), which `docs/policy.md` needs as each policy check's `cost_ns`: no such model exists yet.
