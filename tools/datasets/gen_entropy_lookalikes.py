#!/usr/bin/env python3
"""Generates the entropy-lookalikes dataset (datasets/entropy-lookalikes, #94/#13).

    python3 -I tools/datasets/gen_entropy_lookalikes.py [OUT]

The dataset holds high-entropy candidate strings of the kind an entropy detector flags: synthetic
secrets that must stay redacted next to harmless look-alikes (cache keys, etags, content hashes,
cursors, public share ids) that it wrongly flags. Each carries the feature context it would have
where a scrubber finds it, so `tot eval --slice source` measures the classifier on each family and
a threshold sweep shows what it keeps and suppresses.

The dataset is deterministic: every value comes from a fixed SHA-512 stream of a fixed seed, and the
canonical form and id follow docs/datasets.md (the same rule as tot_core::dataset::version_id).
Running the script twice writes the same bytes and the same id. It is synthetic: values come from
fixed alphabets with a `zz` marker, hosts use .invalid, and no value comes from a real person,
provider or service.
"""

import argparse
import hashlib
import json
import string
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "datasets/entropy-lookalikes"

SEED = "tot-entropy-lookalikes-v1"
NAME = "entropy-lookalikes"
VERSION = "1.0.0"
DESCRIPTION = (
    "High-entropy candidates an entropy detector flags: synthetic secrets to keep and harmless "
    "look-alikes (cache keys, etags, hashes, cursors, public ids) to suppress, with context."
)
LABELS = ["not_secret", "secret"]
SOURCE = "tot generator tools/datasets/gen_entropy_lookalikes.py (seed tot-entropy-lookalikes-v1; zz markers, .invalid hosts; no real secret)"
LABELED_BY = "generator: secret when the value is a credential to redact, not_secret when it is a public identifier or checksum"
LICENSE = "CC0-1.0"
CREATED = "2026-12-16"
DOMAIN = "tot-dataset-v1"
PER_FAMILY = 10

STD = string.ascii_letters + string.digits + "+/"
URL = string.ascii_letters + string.digits
SYM = string.ascii_letters + string.digits + "!#$%&*+@^~"


def stream(family, index, salt=""):
    return hashlib.sha512(f"{SEED}:{family}:{index}:{salt}".encode()).digest()


def chars(family, index, alphabet, count, salt=""):
    out = []
    n = 0
    while len(out) < count:
        for b in stream(family, index, f"{salt}:{n}"):
            out.append(alphabet[b % len(alphabet)])
            if len(out) == count:
                break
        n += 1
    return "".join(out)


def with_classes(value, groups):
    """The value, with one character of each group that it lacks replaced near its end."""
    out = list(value)
    for i, group in enumerate(groups):
        if not any(c in group for c in out):
            out[len(out) - 1 - i] = group[0]
    return "".join(out)


def opaque(family, index, alphabet, length):
    """A random-looking value of `length` with a `zz` marker and every character class the
    entropy detector's charset asks for (a digit, a lower and an upper case letter)."""
    body = chars(family, index, alphabet, length - 2)
    at = 2 + index % (length - 5)
    value = body[:at] + "zz" + body[at:]
    return with_classes(value, [string.digits, string.ascii_lowercase, string.ascii_uppercase])


def context(family, index, names=(), prefixes=(), paths=(), surroundings=()):
    """Context meta: `source` always, the reserved context keys this example has."""
    values = {"source": family}
    if names:
        values["name"] = names[index % len(names)]
    if prefixes and index % 3 != 2:
        values["prefix"] = prefixes[index % len(prefixes)]
    if paths and index % 4 != 3:
        values["path"] = paths[index % len(paths)]
    if surroundings and index % 3 == 1:
        values["surrounding"] = surroundings[index % len(surroundings)]
    return values


def example(example_id, value, label, meta):
    return {"id": example_id, "input": value, "label": label, "meta": meta}


# Positive families: the value is a credential or secret-like value to redact.


def db_password(index):
    family = "db_password"
    value = opaque(family, index, SYM, 18)
    meta = context(
        family,
        index,
        names=["DB_PASSWORD", "db_password", "DATABASE_PASS"],
        prefixes=['password = "', "DB_PASSWORD=", "postgres_password: "],
        paths=[".env", "deploy/.env.production", "config/database.toml"],
        surroundings=["database password for the app", "# credentials for the primary"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def api_key(index):
    family = "api_key"
    value = opaque(family, index, STD, 36)
    meta = context(
        family,
        index,
        names=["API_KEY", "apiKey", "X-Api-Key", "value"],
        prefixes=['api_key = "', "X-Api-Key: ", "apiKey: "],
        paths=["src/client.rs", "config/service.yaml", ".env"],
        surroundings=["key for the payments API", "service credential"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def session_secret(index):
    family = "session_secret"
    value = opaque(family, index, STD, 32)
    meta = context(
        family,
        index,
        names=["SESSION_SECRET", "session_secret", "session_key", "value"],
        prefixes=["SESSION_SECRET=", 'session_secret = "'],
        paths=["src/auth/session.rs", "config/app.toml", ".env"],
        surroundings=["signs the session cookie", "rotated on deploy"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def encryption_key(index):
    family = "encryption_key"
    value = opaque(family, index, STD, 44)
    meta = context(
        family,
        index,
        names=["ENCRYPTION_KEY", "encryption_key", "MASTER_KEY"],
        prefixes=["ENCRYPTION_KEY=", 'encryption_key = "'],
        paths=["src/crypto/keys.rs", "deploy/.env.production", "config/secrets.yaml"],
        surroundings=["key for the data at rest", "do not log"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def webhook_secret(index):
    family = "webhook_secret"
    value = opaque(family, index, URL, 43)
    meta = context(
        family,
        index,
        names=["WEBHOOK_SECRET", "webhook_secret", "signing_secret"],
        prefixes=["WEBHOOK_SECRET=", 'webhook_secret = "'],
        paths=["src/webhooks/verify.rs", ".env", "config/github.yaml"],
        surroundings=["verifies the webhook signature", "shared with the sender"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def client_secret(index):
    family = "client_secret"
    value = opaque(family, index, URL, 36)
    meta = context(
        family,
        index,
        names=["CLIENT_SECRET", "client_secret", "oauth_secret", "value"],
        prefixes=["CLIENT_SECRET=", 'client_secret: "'],
        paths=["src/oauth.rs", "config/oauth.json", ".env"],
        surroundings=["oauth client credential", "never sent to the browser"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def hmac_key(index):
    family = "hmac_key"
    value = opaque(family, index, STD, 32)
    meta = context(
        family,
        index,
        names=["HMAC_KEY", "hmac_key", "signing_key"],
        prefixes=["HMAC_KEY=", 'hmac_key = "'],
        paths=["src/sign.rs", "config/app.toml"],
        surroundings=["key for the request signature", "rotated with the release"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def bearer_credential(index):
    family = "bearer_credential"
    value = opaque(family, index, STD, 36)
    meta = context(
        family,
        index,
        names=["authorization", "Authorization", "header"],
        prefixes=["Authorization: Bearer ", 'authorization = "Bearer '],
        paths=["src/http/client.rs", "tests/fixtures/request.http"],
        surroundings=["credential for the upstream service", "set by the caller"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def jwt_secret(index):
    family = "jwt_secret"
    value = opaque(family, index, SYM, 20)
    meta = context(
        family,
        index,
        names=["JWT_SECRET", "jwt_secret", "token_key"],
        prefixes=["JWT_SECRET=", 'jwt_secret = "'],
        paths=["src/auth/jwt.rs", ".env"],
        surroundings=["signs the access token", "rotate before the next release"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def signing_key(index):
    family = "signing_key"
    value = opaque(family, index, STD, 44)
    meta = context(
        family,
        index,
        names=["SIGNING_KEY", "signing_key", "release_key", "value"],
        prefixes=["SIGNING_KEY=", 'signing_key = "'],
        paths=["scripts/release/sign.sh", "config/release.toml"],
        surroundings=["signs the release artifacts", "kept in the release environment"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


# Negative families: high-entropy values that are not secrets.


def content_hash(index):
    family = "content_hash"
    value = opaque(family, index, STD, 44)
    meta = context(
        family,
        index,
        names=["content_hash", "sha256_base64", "digest", "checksum"],
        prefixes=['content_hash = "', "digest: "],
        paths=["src/cache.rs", "docs/checksums.txt", "Cargo.lock"],
        surroundings=["checksum of the downloaded archive", "content address of the blob"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def etag(index):
    family = "etag"
    value = opaque(family, index, URL, 27)
    meta = context(
        family,
        index,
        names=["etag", "ETag", "if_none_match", "checksum"],
        prefixes=['ETag: "', "etag = "],
        paths=["src/http/cache.rs", "tests/fixtures/headers.txt"],
        surroundings=["cache validator for the response", "the CDN's entity tag"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def s3_version_id(index):
    family = "s3_version_id"
    value = opaque(family, index, URL, 32)
    meta = context(
        family,
        index,
        names=["versionId", "s3_version", "object_version"],
        prefixes=['versionId = "', "version_id: "],
        paths=["src/storage/s3.rs", "config/bucket.toml"],
        surroundings=["version of the uploaded object", "returned by the storage API"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def build_cache_key(index):
    family = "build_cache_key"
    value = opaque(family, index, URL, 43)
    meta = context(
        family,
        index,
        names=["CACHE_KEY", "build_cache_key", "cacheKey"],
        prefixes=["CACHE_KEY=", 'cache_key = "'],
        paths=[".github/workflows/ci.yml", "scripts/ci/ci-setup.sh"],
        surroundings=["key of the restored build cache", "one per job and commit"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def asset_id(index):
    family = "asset_id"
    value = opaque(family, index, STD, 28)
    meta = context(
        family,
        index,
        names=["asset_id", "blob_id", "content_id"],
        prefixes=['asset_id = "', "id: "],
        paths=["src/assets.rs", "config/assets.json"],
        surroundings=["id of the uploaded asset", "public identifier of the file"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def span_id(index):
    family = "span_id"
    value = opaque(family, index, URL, 24)
    meta = context(
        family,
        index,
        names=["span_id", "trace_id", "parent_id"],
        prefixes=['span_id = "', "trace: "],
        paths=["src/telemetry.rs", "tests/fixtures/traces.json"],
        surroundings=["id of the tracing span", "correlation id in the log"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def share_token(index):
    family = "share_token"
    value = opaque(family, index, URL, 32)
    meta = context(
        family,
        index,
        names=["share_token", "public_token", "invite_id", "token"],
        prefixes=['share_token = "', "token: "],
        paths=["src/share.rs", "docs/api/sharing.md"],
        surroundings=["public id of a shared document", "anyone with the link may read it"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def font_hash(index):
    family = "font_hash"
    value = opaque(family, index, STD, 24)
    meta = context(
        family,
        index,
        names=["font_hash", "subset_id", "woff2_hash"],
        prefixes=['font_hash = "', "subset: "],
        paths=["web/fonts.rs", "assets/fonts/manifest.json"],
        surroundings=["hash of the font subset", "cache key for the woff2"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def page_cursor(index):
    family = "page_cursor"
    value = opaque(family, index, URL, 36)
    meta = context(
        family,
        index,
        names=["cursor", "page_token", "next"],
        prefixes=['cursor = "', "next: "],
        paths=["src/api/paginate.rs", "docs/api/pagination.md"],
        surroundings=["opaque cursor for the next page", "not a secret: it only names a position"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def document_id(index):
    family = "document_id"
    value = opaque(family, index, URL, 28)
    meta = context(
        family,
        index,
        names=["document_id", "doc_id", "object_id"],
        prefixes=['document_id = "', "id: "],
        paths=["src/docs.rs", "config/documents.json"],
        surroundings=["public id of the document", "stable across edits"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


POSITIVES = [
    db_password,
    api_key,
    session_secret,
    encryption_key,
    webhook_secret,
    client_secret,
    hmac_key,
    bearer_credential,
    jwt_secret,
    signing_key,
]

NEGATIVES = [
    content_hash,
    etag,
    s3_version_id,
    build_cache_key,
    asset_id,
    span_id,
    share_token,
    font_hash,
    page_cursor,
    document_id,
]


def canonical_example(ex):
    parts = [("id", ex["id"]), ("input", ex["input"]), ("label", ex["label"])]
    meta = ex.get("meta") or {}
    if meta:
        parts.append(("meta", {k: meta[k] for k in sorted(meta)}))
    return json.dumps(dict(parts), separators=(",", ":"), ensure_ascii=False)


def canonical(examples):
    return "".join(canonical_example(ex) + "\n" for ex in examples).encode()


def header():
    h = {
        "format": 1,
        "name": NAME,
        "version": VERSION,
        "description": DESCRIPTION,
        "labels": LABELS,
        "provenance": {
            "source": SOURCE,
            "synthetic": True,
            "license": LICENSE,
            "labeled_by": LABELED_BY,
            "created": CREATED,
        },
    }
    return (json.dumps(h, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def build():
    examples = []
    for index in range(PER_FAMILY):
        for make in POSITIVES:
            examples.append(make(index))
        for make in NEGATIVES:
            examples.append(make(index))
    return examples


def write(out):
    examples = build()
    body = canonical(examples)
    digest = hashlib.sha256((DOMAIN + "\n").encode() + header() + body).hexdigest()
    dataset_id = "sha256:" + digest
    manifest = {
        "format": 1,
        "name": NAME,
        "version": VERSION,
        "description": DESCRIPTION,
        "labels": LABELS,
        "provenance": {
            "source": SOURCE,
            "synthetic": True,
            "license": LICENSE,
            "labeled_by": LABELED_BY,
            "created": CREATED,
        },
        "examples": {"file": "examples.jsonl", "count": len(examples), "id": dataset_id},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "examples.jsonl").write_bytes(body)
    return dataset_id, len(examples)


def main():
    parser = argparse.ArgumentParser(description="Generate datasets/entropy-lookalikes (#94).")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    dataset_id, count = write(args.out)
    print(f"{args.out}: {count} examples, {dataset_id}")


if __name__ == "__main__":
    main()
