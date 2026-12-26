#!/usr/bin/env python3
"""Compares secret models on real text they have not seen (docs/recipes/secret.md, "On real text").

    python3 -I tools/datasets/compare_secret_real_text.py TOT SET WORK

TOT is a release build of tot. SET is `secret-real-text`, built by gen_secret_real_text.py. WORK is a
folder outside every repository for the parts and the models, which are made from real text.

The secrets in SET are planted from the same few templates in every repository, so a model that saw a
template finds it anywhere. So each of the 16 splits keeps two things from training: the
repositories it is tested on (one of four parts, no account in two of them) and one family of planted
secrets, the only secrets it is tested on. The families of the synthetic set with lines like that one's (`KIN`) are
left out as well. The linear model shipped before is the exception: it was trained on all of `secret-vs-not`.
"This recipe" is the shipped model's, trained on the same parts, with its made-up examples
(gen_secret_train.py) but for those with such lines.

A line of a certificate looks like a line of a private key, so a model that suppresses the first loses the
second. The second table shows both. The last one splits by repository alone, to show what the templates
give away. Prints rates only, never an example.
"""

import base64
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/datasets"))
import gen_secret_train  # noqa: E402
from gen_secret_train import compact, outside_repositories, rows, write  # noqa: E402

LINEAR = ROOT / "apps/tot/tests/models/secret-1.1.0.json"
SYNTHETIC = ROOT / "datasets/secret-vs-not"
PARTS = 4
# These accounts are one owner's: their repositories stay in one part.
ONE_OWNER = {"auto-mobile-oss", "kaeawc", "tinkworks"}
# Each family of planted secrets, and the `secret-vs-not` families whose lines look like it.
KIN = {
    "key_literal": ["quoted_token", "api_key_generic"],
    "neutral_literal": ["quoted_token"],
    "password_text": ["password_in_text"],
    "command_line": ["password_on_command_line", "api_key_generic"],
}
# The made-up families of the shipped model's training with such lines (gen_secret_train.py).
MADE_UP_KIN = {
    "key_literal": ["hex_token", "password_literal", "long_token", "long_password", "digest_word_token", "joined_password", "word_password", "prefixed_token", "encoded_credentials", "path_token"],
    "neutral_literal": ["hex_token", "password_literal", "long_token", "long_password", "digest_word_token", "joined_password", "word_password", "prefixed_token", "encoded_credentials", "path_token"],
    "password_text": ["long_token", "long_password", "digest_word_token", "joined_password", "word_password", "prefixed_token", "encoded_credentials", "path_token"],
    "command_line": ["command_line_long", "command_line_long_65", "long_token", "long_password", "digest_word_token", "joined_password", "word_password", "prefixed_token", "encoded_credentials", "path_token"],
}
FAMILIES = list(KIN)
RECIPES = {"linear": "secret", "trees": "secret-trees"}
THIS = "secret-real-trees"
# erk keeps a finding at a score of 0.10 or more: this margin.
ERK_MARGIN = -2.1972245773362196
JOBS = 3
# A full line of a PEM block, after a diff's marker or not: a certificate's or a key's.
PEM_LINE = re.compile(r"[+-]?[A-Za-z0-9+/]{64}")
# Made-up lines of a private key's body, each on its own in a diff, as PEM (64), `ssh-keygen` (70) and MIME (76)
# wrap them.
KEY_LINES = [
    {"id": f"key-{mark}{i}", "input": mark + base64.b64encode(hashlib.sha512(b"tot-key-line-%d" % i).digest()).decode()[: (64, 70, 76)[i % 3]]}
    for i in range(501)
    for mark in "+-"
]


def run(*args):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{args[1]} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def synthetic(without=()):
    """The committed set, but for the families `without`, as erk would show it: with no name and no path."""
    out = []
    for r in rows(SYNTHETIC):
        if r["meta"]["source"] in without:
            continue
        meta = {k: v for k, v in r.get("meta", {}).items() if k in ("prefix", "surrounding")}
        out.append({"id": "synthetic-" + r["id"], "input": r["input"], "label": r["label"], **({"meta": meta} if meta else {})})
    return out


def rates(tot, model, dataset):
    """AUC, then the share of secrets found and of others flagged at threshold 0 and at erk's."""
    out = []
    for margin in (0.0, ERK_MARGIN):
        report = run(tot, "eval", model, dataset, "--positive", "secret", "--allow-real", "--format", "json", f"--threshold={margin}")
        every = json.loads(report)["all"]
        counts = every["confusion"]
        out += [counts["true_positives"] / every["positives"], counts["false_positives"] / every["negatives"]]
    return [every["roc"]["auc"], *out]


def kept(tot, model, examples):
    """The share of `examples` that `model` flags at erk's threshold."""
    done = subprocess.run([str(tot), "score", str(model), "--drivers", "0"], input="".join(map(compact, examples)), capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"score failed: {done.stderr.strip()[:300]}")
    scores = [json.loads(line)["score"] for line in done.stdout.splitlines()]
    return sum(s >= ERK_MARGIN for s in scores) / len(examples)


def owner(example):
    account = example["meta"]["repo"].split("/")[0]
    return "one owner" if account in ONE_OWNER else account


def parts_of(real):
    """Each owner's part: the owners with the most harmless strings first, each to the smallest part."""
    sizes = {}
    for r in real:
        sizes[owner(r)] = sizes.get(owner(r), 0) + (r["label"] == "not_secret")
    totals, part = [0] * PARTS, {}
    for name in sorted(sizes, key=lambda o: (-sizes[o], o)):
        part[name] = totals.index(min(totals))
        totals[part[name]] += sizes[name]
    return part


def split(tot, manifest, real, part, work, tested, family):
    """The rates of each model on one split; with no `family`, one by repository alone."""
    here = [r for r in real if part[owner(r)] != tested and r["meta"]["source"] != family]
    away = [r for r in real if part[owner(r)] == tested and (r["label"] == "not_secret" or family in (None, r["meta"]["source"]))]
    work = work / f"{tested}-{family or 'every'}"
    test = write(manifest, work / "test", away)
    made = synthetic(KIN.get(family, ()))
    others = [r for r in away if r["label"] == "not_secret"]
    lines = [r for r in others if PEM_LINE.fullmatch(r["input"])]
    rest = [r for r in others if not PEM_LINE.fullmatch(r["input"])]
    measure = lambda model: [*rates(tot, model, test), *(kept(tot, model, e) for e in (lines, rest, KEY_LINES))]
    found = {"the linear model shipped before": measure(LINEAR)}
    for name, train in (("synthetic", made), ("real", here), ("real and synthetic", here + made)):
        data = write(manifest, work / name.replace(" ", "-"), train)
        for kind, recipe in RECIPES.items():
            model = work / f"{name.replace(' ', '-')}-{kind}.json"
            run(tot, "train", ROOT / f"models/recipes/{recipe}.json", data, "--out", model, "--allow-real")
            found[f"{kind}, {name}"] = measure(model)
    data = write(manifest, work / "this", here + gen_secret_train.synthetic([*KIN.get(family, ()), *MADE_UP_KIN.get(family, ())]))
    model = work / "this.json"
    run(tot, "train", ROOT / f"models/recipes/{THIS}.json", data, "--out", model, "--allow-real")
    found["this recipe"] = measure(model)
    return found


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    tot, dataset, work = (Path(a).resolve() for a in sys.argv[1:])
    outside_repositories(work)
    manifest = json.loads((dataset / "manifest.json").read_text("utf-8"))
    real = rows(dataset)
    part = parts_of(real)
    with ThreadPoolExecutor(JOBS) as pool:
        splits = {(n, f): pool.submit(split, tot, manifest, real, part, work, n, f) for n in range(PARTS) for f in [*FAMILIES, None]}
        splits = {key: done.result() for key, done in splits.items()}
    alone = [splits.pop((n, None)) for n in range(PARTS)]
    mean = lambda values: sum(values) / len(values)
    percent = lambda values: " | ".join(f"{100 * v:.1f}%" for v in values)
    print(f"{manifest['name']} {manifest['examples']['id']}: mean of {len(splits)} splits, worst AUC in brackets")
    print("| Model | AUC | Found at 0 | Others flagged at 0 | Found at erk's | Others flagged at erk's |")
    print("| --- | --: | --: | --: | --: | --: |")
    for name in alone[0]:
        columns = list(zip(*(s[name] for s in splits.values())))
        print(f"| {name} | {mean(columns[0]):.3f} ({min(columns[0]):.3f}) | {percent(map(mean, columns[1:5]))} |")
    print("\nFlagged at erk's threshold")
    print("| Model | Harmless PEM lines | Other harmless strings | Made-up key lines in a diff |")
    print("| --- | --: | --: | --: |")
    for name in alone[0]:
        print(f"| {name} | {percent([mean([s[name][i] for s in splits.values()]) for i in (5, 6, 7)])} |")
    print("\nFound at 0 of the family left out")
    print("| Model | " + " | ".join(FAMILIES) + " |")
    print("| --- |" + " --: |" * len(FAMILIES))
    for name in alone[0]:
        print(f"| {name} | {percent([mean([splits[n, f][name][1] for n in range(PARTS)]) for f in FAMILIES])} |")
    print("\nAUC split by repository alone, for each part tested on")
    for name in alone[0]:
        print(f"{name}: " + " / ".join(f"{s[name][0]:.3f}" for s in alone))


if __name__ == "__main__":
    main()
