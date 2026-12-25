#!/usr/bin/env python3
"""Compares secret models on real text they have not seen (docs/recipes/secret.md, "On real text").

    python3 -I tools/datasets/compare_secret_real_text.py TOT SET WORK

TOT is a release build of tot. SET is `secret-real-text`, built by gen_secret_real_text.py. WORK is a
folder outside every repository for the parts and the models, which are made from real text.

The secrets in SET are planted from the same few templates in every repository, so a model that saw a
template finds it anywhere. So each of the eight splits keeps two things from training: the
repositories it is tested on (the largest one, or all others) and one family of planted secrets, the
only secrets it is tested on. The synthetic families with lines like that one's (`KIN`) are left out as
well. The linear model shipped before is the exception: it was trained on all of `secret-vs-not`. The last
table splits by repository alone, to show what the templates give away. Prints rates only, never an
example.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/datasets"))
from gen_secret_train import outside_repositories, rows, synthetic, write  # noqa: E402

LINEAR = ROOT / "apps/tot/tests/models/secret-1.1.0.json"
LARGEST = "tinkworks/spectra"
# Each family of planted secrets, and the synthetic families whose lines look like it.
KIN = {
    "key_literal": ["quoted_token", "api_key_generic", "hex_token"],
    "neutral_literal": ["quoted_token", "hex_token"],
    "password_text": ["password_in_text"],
    "command_line": ["password_on_command_line", "api_key_generic", "command_line_long", "command_line_long_65"],
}
FAMILIES = list(KIN)
RECIPES = {"linear": "secret", "trees": "secret-trees"}
# erk keeps a finding at a score of 0.10 or more: this margin.
ERK_MARGIN = -2.1972245773362196
JOBS = 3


def run(*args):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{args[1]} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def rates(tot, model, dataset):
    """AUC, then the share of secrets found and of others flagged at threshold 0 and at erk's."""
    out = []
    for margin in (0.0, ERK_MARGIN):
        report = run(tot, "eval", model, dataset, "--positive", "secret", "--allow-real", "--format", "json", f"--threshold={margin}")
        every = json.loads(report)["all"]
        counts = every["confusion"]
        out += [counts["true_positives"] / every["positives"], counts["false_positives"] / every["negatives"]]
    return [every["roc"]["auc"], *out]


def split(tot, manifest, real, work, largest, family):
    """The rates of each model on one split; with no `family`, one by repository alone."""
    here = [r for r in real if (r["meta"]["repo"] == LARGEST) == largest and r["meta"]["source"] != family]
    away = [r for r in real if (r["meta"]["repo"] == LARGEST) != largest and (r["label"] == "not_secret" or family in (None, r["meta"]["source"]))]
    work = work / f"{'largest' if largest else 'others'}-{family or 'every'}"
    test = write(manifest, work / "test", away)
    made = synthetic(KIN.get(family, ()))
    found = {"the linear model shipped before": rates(tot, LINEAR, test)}
    for name, train in (("synthetic", made), ("real", here), ("real and synthetic", here + made)):
        data = write(manifest, work / name.replace(" ", "-"), train)
        for kind, recipe in RECIPES.items():
            model = work / f"{name.replace(' ', '-')}-{kind}.json"
            run(tot, "train", ROOT / f"models/recipes/{recipe}.json", data, "--out", model, "--allow-real")
            found[f"{kind}, {name}"] = rates(tot, model, test)
    return found


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    tot, dataset, work = (Path(a).resolve() for a in sys.argv[1:])
    outside_repositories(work)
    manifest = json.loads((dataset / "manifest.json").read_text("utf-8"))
    real = rows(dataset)
    with ThreadPoolExecutor(JOBS) as pool:
        parts = {(big, f): pool.submit(split, tot, manifest, real, work, big, f) for big in (True, False) for f in [*FAMILIES, None]}
        parts = {key: part.result() for key, part in parts.items()}
    both = [parts.pop((big, None)) for big in (True, False)]
    percent = lambda values: " | ".join(f"{100 * v:.1f}%" for v in values)
    print(f"{manifest['name']} {manifest['examples']['id']}: mean of {len(parts)} splits, worst AUC in brackets")
    print("| Model | AUC | Found at 0 | Others flagged at 0 | Found at erk's | Others flagged at erk's |")
    print("| --- | --: | --: | --: | --: | --: |")
    for name in both[0]:
        columns = list(zip(*(p[name] for p in parts.values())))
        mean = [sum(c) / len(c) for c in columns]
        print(f"| {name} | {mean[0]:.3f} ({min(columns[0]):.3f}) | {percent(mean[1:])} |")
    print("\nFound at 0 of the family left out, trained on the largest repository / on the others")
    print("| Model | " + " | ".join(FAMILIES) + " |")
    print("| --- |" + " --: |" * len(FAMILIES))
    for name in both[0]:
        print(f"| {name} | " + " | ".join(" / ".join(f"{100 * parts[big, f][name][1]:.1f}%" for big in (True, False)) for f in FAMILIES) + " |")
    print("\nAUC split by repository alone, trained on the largest / on the others")
    for name in both[0]:
        print(f"{name}: " + " / ".join(f"{p[name][0]:.3f}" for p in both))


if __name__ == "__main__":
    main()
