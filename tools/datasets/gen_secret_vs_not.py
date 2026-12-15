#!/usr/bin/env python3
"""Generates the secret-vs-not dataset (datasets/secret-vs-not, issue #9).

    python3 -I tools/datasets/gen_secret_vs_not.py [OUT]

The dataset is deterministic: every value comes from a fixed SHA-512 stream of a fixed seed or
from a template, and the canonical form and id follow docs/datasets.md (the same rule as
tot_core::dataset::version_id). Running the script twice writes the same bytes and the same id.
The dataset is synthetic: every secret-shaped value carries a ZZZZ or example marker, URLs and
hosts use .invalid, and no value comes from a real person or provider.
"""

import argparse
import base64
import hashlib
import json
import string
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "datasets/secret-vs-not"

SEED = "tot-secret-vs-not-v1"
NAME = "secret-vs-not"
VERSION = "1.0.0"
DESCRIPTION = (
    "Synthetic secret-vs-not examples: made-up provider keys, private keys, passwords and their "
    "context, and harmless hashes, ids, blobs and text."
)
LABELS = ["not_secret", "secret"]
SOURCE = "tot generator tools/datasets/gen_secret_vs_not.py (seed tot-secret-vs-not-v1; ZZZZ/example markers, .invalid hosts; no real secret)"
LABELED_BY = "generator: secret when the value is a credential to redact, not_secret otherwise"
LICENSE = "CC0-1.0"
CREATED = "2026-12-15"
DOMAIN = "tot-dataset-v1"
PER_FAMILY = 20

ALNUM = string.ascii_letters + string.digits
UPPER_DIGITS = string.ascii_uppercase + string.digits
BASE64URL = string.ascii_letters + string.digits + "-_"


def stream(family, index, salt=""):
    return hashlib.sha512(f"{SEED}:{family}:{index}:{salt}".encode()).digest()


def pick(family, index, field, options):
    return options[stream(family, index, field)[0] % len(options)]


def chars(family, index, field, alphabet, count):
    out = []
    n = 0
    while len(out) < count:
        for b in stream(family, index, f"{field}:{n}"):
            out.append(alphabet[b % len(alphabet)])
            if len(out) == count:
                break
        n += 1
    return "".join(out)


def b64url(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def context(family, index, names=(), prefixes=(), paths=(), surroundings=()):
    """Context meta: `source` always, the reserved context keys when this example has them."""
    values = {"source": family}
    if names and index % 5 != 4:
        values["name"] = pick(family, index, "name", names)
    if prefixes and index % 3 != 2:
        values["prefix"] = pick(family, index, "prefix", prefixes)
    if paths and index % 4 != 3:
        values["path"] = pick(family, index, "path", paths)
    if surroundings and index % 4 == 1:
        values["surrounding"] = pick(family, index, "surrounding", surroundings)
    return values


def example(example_id, value, label, meta):
    return {"id": example_id, "input": value, "label": label, "meta": meta}


# Positive families: the value is a credential or secret-like value to redact.


def aws_access_key_id(index):
    family = "aws_access_key_id"
    prefix = "ASIA" if index % 4 == 0 else "AKIA"
    # Lower-case marker body: short and not an uppercase key-id pattern, but provider_prefix still matches.
    value = prefix + "example" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["AWS_ACCESS_KEY_ID", "aws_access_key_id", "awsAccessKeyId"],
        prefixes=['aws_access_key_id = "', "AWS_ACCESS_KEY_ID=", "export AWS_ACCESS_KEY_ID="],
        paths=["config/.env", "deploy/.env.production", ".aws/credentials", "infra/terraform.tfvars", "src/config.py"],
        surroundings=["# aws credentials for the deploy role", "cloud access key"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def github_token(index):
    family = "github_token"
    prefix = ["ghp_", "gho_", "ghu_", "ghs_", "github_pat_"][index % 5]
    value = prefix + "example" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["GITHUB_TOKEN", "GH_TOKEN", "github_token"],
        prefixes=["GITHUB_TOKEN=", "GH_TOKEN=", '"githubToken": "'],
        paths=[".env", ".github/workflows/release.yml", "deploy/.env.production", "scripts/ci/publish.sh"],
        surroundings=["# github token for the release bot", "GH_TOKEN is required to publish"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def stripe_key(index):
    family = "stripe_key"
    prefix = ["sk_live_", "sk_test_", "rk_live_", "rk_test_"][index % 4]
    value = prefix + "example" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["STRIPE_SECRET_KEY", "STRIPE_API_KEY", "stripe_webhook_secret", "STRIPE_KEY"],
        prefixes=["STRIPE_SECRET_KEY=", 'stripe_key = "', '"stripeApiKey": "'],
        paths=[".env", "config/stripe.toml", "billing/.env.production", "src/payments.rs"],
        surroundings=["# stripe live secret", "billing configuration"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def slack_token(index):
    family = "slack_token"
    prefix = ["xoxb-", "xoxp-", "xoxa-", "xoxs-", "xoxe-"][index % 5]
    value = prefix + "example-" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["SLACK_BOT_TOKEN", "SLACK_TOKEN", "slack_webhook_token"],
        prefixes=["SLACK_BOT_TOKEN=", '"token": "'],
        paths=[".env", "config/slack.yaml", "deploy/.env.production"],
        surroundings=["# slack bot user token", "post notifications to the channel"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def google_credentials(index):
    family = "google_credentials"
    if index % 2 == 0:
        value = "AIzaexample" + f"{index:02d}"
    else:
        value = "ya29.example" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["GOOGLE_API_KEY", "GOOGLE_OAUTH_TOKEN", "googleCredentials"],
        prefixes=["GOOGLE_API_KEY=", '"accessToken": "'],
        paths=[".env", "config/oauth.json", "deploy/.env.production", "scripts/gcloud.sh"],
        surroundings=["# google api key for maps", "oauth refresh flow"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


OTHER_PROVIDERS = [
    ("pypi-", "PYPI_TOKEN"),
    ("npm_", "NPM_TOKEN"),
    ("hf_", "HF_TOKEN"),
    ("dop_v1_", "DIGITALOCEAN_TOKEN"),
    ("shpat_", "SHOPIFY_ACCESS_TOKEN"),
    ("glpat-", "GITLAB_TOKEN"),
    ("AGE-SECRET-KEY-1", "AGE_SECRET_KEY"),
    ("sk-", "OPENAI_API_KEY"),
]


def other_provider_key(index):
    family = "other_provider_keys"
    prefix, name = OTHER_PROVIDERS[index % len(OTHER_PROVIDERS)]
    # sk- is shaped: mixed case, at least one digit, no hyphen runs, 32+ bytes of base64url.
    # ALNUM has no hyphens; the index digits guarantee a digit, and ZZZZ/example the two cases.
    if prefix == "sk-":
        alphabet = ALNUM
        value = prefix + "ZZZZexample" + chars(family, index, "body", alphabet, 22) + f"{index:02d}"
    else:
        value = prefix + "example" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=[name, name.lower()],
        prefixes=[f"{name}=", f'{name.lower()} = "'][: 1 + index % 2],
        paths=[".env", "deploy/.env.production", "config/secrets.toml", "ci/.env.ci"],
        surroundings=["# package registry token", "publish credentials"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def private_key_pem(index):
    family = "private_key_pem"
    kind = ["PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY"][index % 4]
    raw = (f"tot synthetic example key {index:02d} ZZZZ ".encode()) * 4
    encoded = base64.b64encode(raw).decode()
    lines = [encoded[at : at + 64] for at in range(0, len(encoded), 64)]
    value = f"-----BEGIN {kind}-----\n" + "\n".join(lines) + f"\n-----END {kind}-----"
    meta = context(
        family,
        index,
        names=["server.pem", "private_key", "id_rsa", "tls.key"],
        prefixes=['PRIVATE_KEY="'],
        paths=["keys/server.pem", "deploy/id_rsa", "certs/tls.key", "config/service-account.pem"],
        surroundings=["# service private key", "keep this secret key out of logs"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def jwt_token(index):
    family = "jwt_token"
    header = b64url(json.dumps({"alg": "none"}, separators=(",", ":")).encode())
    payload = b64url(json.dumps({"sub": f"example-user-{index:02d}", "scope": "demo"}, separators=(",", ":")).encode())
    signature = b64url(f"ZZZZexample-{index:02d}-signature".encode())
    value = f"{header}.{payload}.{signature}"
    meta = context(
        family,
        index,
        names=["authorization", "AUTHORIZATION", "jwt_token"],
        prefixes=["Authorization: Bearer ", "Bearer "],
        paths=["src/client.ts", "requests.http", ".env", "config/api.yaml"],
        surroundings=["fetch(url, { headers })", "API request example"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def password_value(index):
    family = "password_value"
    values = [
        "hunter2-example",
        f"correct-horse-example-{index:02d}",
        f"Tr0ub4dor&3-example-{index:02d}",
        f"ZZZZ-example-password-{index:02d}",
    ]
    value = values[index % 4]
    meta = context(
        family,
        index,
        names=["password", "db_password", "DB_PASS", "root_password", "PASSWORD"],
        prefixes=["password: ", 'db_password = "', '"password": "', "DB_PASS="],
        paths=["config/app.yaml", ".env", "docker-compose.yml", "src/config.py"],
        surroundings=["# database credentials", "the password is rotated monthly"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def connection_string(index):
    family = "connection_string"
    scheme, name, host, port = [
        ("postgres", "DATABASE_URL", "db.example.invalid", "5432"),
        ("redis", "REDIS_URL", "cache.example.invalid", "6379"),
        ("mysql", "MYSQL_DSN", "db.example.invalid", "3306"),
        ("amqp", "AMQP_URL", "queue.example.invalid", "5672"),
    ][index % 4]
    value = f"{scheme}://app:ZZZZexample{index:02d}@{host}:{port}/prod"
    meta = context(
        family,
        index,
        names=[name],
        prefixes=[f"{name}=", f'"{name}": "'],
        paths=[".env", "config/settings.yaml", "deploy/.env.production"],
        surroundings=["# backing service connection", "database url for the worker"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def api_key_generic(index):
    family = "api_key_generic"
    value = "q" + chars(family, index, "body", ALNUM, 23) + "ZZZZexample" + f"{index:02d}"
    meta = context(
        family,
        index,
        names=["api_key", "API_TOKEN", "client_secret", "service_key", "webhook_secret", "X_API_KEY"],
        prefixes=['api_key = "', '"secret": "', "X-Api-Key: "],
        paths=[".env", "config/service.toml", "src/client.rs", "deploy/.env.production"],
        surroundings=["# api credentials", "service configuration"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def basic_auth(index):
    family = "basic_auth"
    value = base64.b64encode(f"example-user:ZZZZexample{index:02d}".encode()).decode()
    meta = context(
        family,
        index,
        names=["authorization", "AUTHORIZATION", "basic_auth"],
        prefixes=["Authorization: Basic "],
        paths=["requests.http", "src/client.ts", ".env"],
        surroundings=["# basic auth header", "call the status endpoint"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


POSITIVES = [
    aws_access_key_id,
    github_token,
    stripe_key,
    slack_token,
    google_credentials,
    other_provider_key,
    private_key_pem,
    jwt_token,
    password_value,
    connection_string,
    api_key_generic,
    basic_auth,
]


# Negative families: high-entropy or plausible-looking values that are not secrets.


def sha256_digest(index):
    family = "sha256_digest"
    value = hashlib.sha256(f"tot-example-digest-{index}".encode()).hexdigest()
    meta = context(
        family,
        index,
        names=["sha256", "checksum", "digest", "contentHash", "etag"],
        prefixes=["sha256: "],
        paths=["Cargo.lock", "package-lock.json", "go.sum", "src/hash.rs", "docs/checksums.txt"],
        surroundings=["checksum of the release archive", "expected digest for the download"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def md5_sha1(index):
    family = "md5_sha1"
    if index % 2 == 0:
        value = hashlib.md5(f"tot-example-md5-{index}".encode()).hexdigest()
        names = ["md5", "checksum"]
    else:
        value = hashlib.sha1(f"tot-example-sha1-{index}".encode()).hexdigest()
        names = ["sha1", "commit", "git_sha"]
    meta = context(
        family,
        index,
        names=names,
        paths=["Cargo.lock", "src/main.rs", "go.sum", "docs/checksums.txt"],
        surroundings=["commit for the last release", "file checksum"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def uuid(index):
    family = "uuid"
    hx = hashlib.sha256(f"tot-example-uuid-{index}".encode()).hexdigest()
    value = f"{hx[0:8]}-{hx[8:12]}-4{hx[13:16]}-a{hx[17:20]}-{hx[20:32]}"
    meta = context(
        family,
        index,
        names=["requestId", "request_id", "trace_id", "id", "guid", "session_id"],
        prefixes=['"id": "'],
        paths=["src/server.rs", "tests/fixtures/requests.json", "docs/examples.md"],
        surroundings=["request id in the access log", "correlation identifier"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def base64_image(index):
    family = "base64_image"
    raw = b"\x89PNG\r\n\x1a\n" + (f"tot example image {index:02d} ZZZZ ".encode() * 2) + stream(family, index, "bytes")[:24]
    value = base64.b64encode(raw).decode()
    meta = context(
        family,
        index,
        names=["image_data", "avatar", "content", "blob", "payload"],
        prefixes=["data:image/png;base64,"],
        paths=["assets/logo.png", "web/src/avatar.ts", "docs/image.md"],
        surroundings=["inline image for the readme", "avatar thumbnail"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def random_token_not_secret(index):
    family = "random_token_not_secret"
    # 28 characters: below the 40-character shapes scanners take for AWS secret access keys.
    value = "q" + chars(family, index, "body", BASE64URL, 27)
    meta = context(
        family,
        index,
        names=["nonce", "cache_key", "correlation_id", "etag", "revision", "cursor"],
        paths=["src/cache.rs", "src/db/migrations.rs", "tests/fixtures/a.json"],
        surroundings=["cache key for the page", "opaque identifier from the API"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def plain_text(index):
    family = "plain_text"
    value = [
        "the quick brown fox jumps over the lazy dog",
        "lunch at noon?",
        "hello world",
        "please review the pull request when you have time",
        f"This is a synthetic example sentence number {index:02d} for the dataset.",
        "remember to water the plants",
        "the build passed on linux and macos",
    ][index % 7]
    meta = context(
        family,
        index,
        names=["message", "description", "body", "comment", "title"],
        paths=["README.md", "docs/guide.md", "tests/fixtures/text.txt"],
        surroundings=["the password is rotated elsewhere", "ordinary prose from a pull request"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def code_identifier(index):
    family = "code_identifier"
    value = [
        f"camelCaseIdentifierNumber{index:02d}",
        f"snake_case_value_{index:02d}",
        f"handle_request_{index:02d}",
        f"v1.{index}.0",
        "Option<Vec<String>>",
        f"manifest_{index:02d}.json",
    ][index % 6]
    meta = context(
        family,
        index,
        names=["name", "identifier", "symbol", "function", "version"],
        paths=["src/lib.rs", "crates/tot-core/src/lib.rs", "src/app.ts"],
        surroundings=["a function name in the module", "constant assignment"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def url_or_email(index):
    family = "url_or_email"
    value = [
        f"https://example.invalid/path/{index:02d}?page=2",
        f"https://docs.example.invalid/guide/{index:02d}",
        f"user{index:02d}@example.invalid",
        "https://github.com/tinkworks/tot",
    ][index % 4]
    meta = context(
        family,
        index,
        names=["url", "endpoint", "homepage", "email"],
        paths=["README.md", "docs/guide.md", "config/settings.yaml"],
        surroundings=["link to the documentation", "contact address for the team"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def slug_sk(index):
    family = "slug_sk"
    value = [
        f"sk-scikit-learn-2024-{index:02d}-01-release-notes",
        f"sk-ml-pipeline-2024-{index:02d}-01-announcement",
        f"sk-learn-{index:02d}-docs",
        f"sk-kubernetes-operator-2024-{index:02d}-draft",
    ][index % 4]
    meta = context(
        family,
        index,
        names=["package", "dependency", "title"],
        paths=["README.md", "CHANGELOG.md", "package.json"],
        surroundings=["release notes for the package", "dependency name in the lockfile"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def public_key_pem(index):
    family = "public_key_pem"
    raw = (f"tot example public key {index:02d} ZZZZ ".encode()) * 3
    encoded = base64.b64encode(raw).decode()
    lines = [encoded[at : at + 64] for at in range(0, len(encoded), 64)]
    value = "-----BEGIN PUBLIC KEY-----\n" + "\n".join(lines) + "\n-----END PUBLIC KEY-----"
    meta = context(
        family,
        index,
        names=["public_key", "server.pem", "certificate"],
        paths=["certs/server.pub.pem", "keys/public.pem", "docs/keys.md"],
        surroundings=["public key for signature verification", "certificate bundled with the client"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def hex_color_and_numbers(index):
    family = "hex_color_and_numbers"
    value = [
        "#1a2b3c",
        f"123{index:03d}",
        "3.14159265358979",
        f"v2.{index}.4",
        f"{index * 10 + 5}%",
        f"0x{index:04x}",
    ][index % 6]
    meta = context(
        family,
        index,
        names=["color", "port", "timeout_ms", "version", "count"],
        paths=["styles/app.css", "config/app.toml", "src/main.rs"],
        surroundings=["color token from the theme", "default timeout setting"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def test_fixture_text(index):
    family = "test_fixture_text"
    value = [
        f"placeholder value {index:02d}",
        f"example fixture text {index:02d}",
        "not a real key",
        f"dummy entry number {index:02d}",
    ][index % 4]
    meta = context(
        family,
        index,
        names=["example", "placeholder", "fixture_value"],
        paths=["tests/fixtures/keys.txt", "examples/config.toml", "src/test/java/FooTest.java"],
        surroundings=["fixture used by the test suite", "sample data for the docs"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


NEGATIVES = [
    sha256_digest,
    md5_sha1,
    uuid,
    base64_image,
    random_token_not_secret,
    plain_text,
    code_identifier,
    url_or_email,
    slug_sk,
    public_key_pem,
    hex_color_and_numbers,
    test_fixture_text,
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
    parser = argparse.ArgumentParser(description="Generate datasets/secret-vs-not (issue #9).")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    dataset_id, count = write(args.out)
    print(f"{args.out}: {count} examples, {dataset_id}")


if __name__ == "__main__":
    main()
