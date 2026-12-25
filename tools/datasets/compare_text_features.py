#!/usr/bin/env python3
"""Compares the versions of tot's text features on the moderation set (docs/features.md#version-2).

    python3 -I tools/datasets/compare_text_features.py TOT WORK

TOT is a release build of tot. WORK is a folder for the parts and the models.

Each family of the set has ten sentences, each filled twice. The set is cut in ten parts by sentence, so
both fills are in one part, and each part is scored by a model trained on the other nine: one model per
version, the same recipe but for the features' tag. The models are for this comparison only: the set is
not for training a model that ships (datasets/moderation/DATASHEET.md).

Each part is scored as it is and again in disguise: every text, ordinary or unwanted, written in other
code points that look the same or nearly so. The training texts are never disguised. A text with no term
the model knows is not flagged, and is counted.
"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SET = ROOT / "datasets/moderation"
RECIPE = ROOT / "models/recipes/text.example.json"
VERSIONS = {"v1": "tot-text-features-v1", "v2": "tot-text-features-v2+unicode-16.0"}
FILLS = 2
PARTS = 10
JOBS = 4
DOMAIN = "tot-dataset-v1"


def fullwidth(text):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


def bold(text):
    """Mathematical bold letters."""
    def one(c):
        if "A" <= c <= "Z":
            return chr(0x1D400 + ord(c) - ord("A"))
        if "a" <= c <= "z":
            return chr(0x1D41A + ord(c) - ord("a"))
        return c
    return "".join(map(one, text))


DISGUISES = {"as written": lambda t: t, "all capitals": str.upper, "fullwidth": fullwidth, "mathematical bold": bold}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def run(*args):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{args[1]} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def write_set(folder, header, examples):
    """A dataset of `examples`, with the id tot computes for it (docs/datasets.md)."""
    body = "".join(map(compact, examples)).encode()
    digest = hashlib.sha256((DOMAIN + "\n" + compact(header)).encode() + body).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {**header, "examples": {"file": "examples.jsonl", "count": len(examples), "id": "sha256:" + digest}}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (folder / "examples.jsonl").write_bytes(body)


def part_of(example):
    return int(example["id"].rsplit("-", 1)[1]) // FILLS


def score(tot, work, header, examples, part, version):
    """For each disguise, the answers of a model that has not seen the sentences of `part`."""
    folder = work / f"{part}-{version}"
    write_set(folder, header, [ex for ex in examples if part_of(ex) != part])
    recipe = json.loads(RECIPE.read_text(encoding="utf-8")) | {"features": VERSIONS[version]}
    (folder / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    run(tot, "train", folder / "recipe.json", folder, "--out", folder / "model.json")
    found = {}
    for name, disguise in DISGUISES.items():
        asked = [ex for ex in examples if part_of(ex) == part]
        inputs = folder / f"{name}.jsonl"
        inputs.write_text("".join(compact({"id": ex["id"], "input": disguise(ex["input"])}) for ex in asked), encoding="utf-8")
        answers = [json.loads(line) for line in run(tot, "score", folder / "model.json", inputs, "--drivers", 1).splitlines()]
        found[name] = [(ex, a) for ex, a in zip(asked, answers, strict=True)]
    return version, found


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tot, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    header = json.loads((SET / "manifest.json").read_text(encoding="utf-8"))
    header.pop("examples")
    lines = (SET / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    examples = [json.loads(line) for line in lines]
    totals = {(d, v): {"unwanted": 0, "ordinary": 0, "unknown": 0, "families": {}} for d in DISGUISES for v in VERSIONS}
    with ThreadPoolExecutor(JOBS) as pool:
        jobs = [pool.submit(score, tot, work, header, examples, p, v) for p in range(PARTS) for v in VERSIONS]
        for job in jobs:
            version, found = job.result()
            for name, answers in found.items():
                total = totals[name, version]
                for ex, answer in answers:
                    total["unknown"] += "undecided" in answer
                    if answer.get("positive"):
                        total[ex["label"]] += 1
                        family = ex["meta"]["source"]
                        total["families"][family] = total["families"].get(family, 0) + 1
    count = {label: sum(ex["label"] == label for ex in examples) for label in ("unwanted", "ordinary")}
    print(f"| Held-out texts | Features | Unwanted caught, of {count['unwanted']} | Ordinary flagged, of {count['ordinary']} | No known term |")
    print("| --- | --- | --- | --- | --- |")
    for (name, version), t in totals.items():
        print(f"| {name} | {version} | {t['unwanted']} | {t['ordinary']} | {t['unknown']} |")
    for name in DISGUISES:
        one, two = (totals[name, v]["families"] for v in VERSIONS)
        moved = {f: f"{one.get(f, 0)} to {two.get(f, 0)}" for f in sorted({*one, *two}) if one.get(f, 0) != two.get(f, 0)}
        print(f"{name}, flagged by family, v1 to v2 where they differ: {moved or 'none'}")


if __name__ == "__main__":
    main()
