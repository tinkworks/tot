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
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "datasets/secret-vs-not"

DEFAULT_SEED = "tot-secret-vs-not-v1"
SEED = DEFAULT_SEED
NAME = "secret-vs-not"
VERSION = "1.1.0"
DESCRIPTION = (
    "Synthetic secret-vs-not examples: made-up provider keys, private keys, passwords and their "
    "context, and harmless hashes, ids, blobs and text, short and up to 4 KiB long."
)
LABELS = ["not_secret", "secret"]
SOURCE_TEMPLATE = "tot generator tools/datasets/gen_secret_vs_not.py (seed {seed}; ZZZZ/example markers, .invalid hosts; no real secret)"
LABELED_BY = "generator: secret when the value is a credential to redact, not_secret otherwise"
LICENSE = "CC0-1.0"
CREATED = "2026-12-20"
DOMAIN = "tot-dataset-v1"
PER_FAMILY = 20

ALNUM = string.ascii_letters + string.digits
UPPER_DIGITS = string.ascii_uppercase + string.digits
BASE64URL = string.ascii_letters + string.digits + "-_"
BASE64 = string.ascii_letters + string.digits + "+/"
# The length buckets of the `length` meta key (bytes of the value), so `tot eval --slice length`
# reports recall by length (#108). Zero-padded so the slices sort in length order.
LENGTH_BUCKETS = [(64, "0000-0063"), (256, "0064-0255"), (1024, "0256-1023"), (4097, "1024-4096")]
LONGEST_BUCKET = "4097+"


def stream(family, index, salt=""):
    return hashlib.sha512(f"{SEED}:{family}:{index}:{salt}".encode()).digest()


def number(family, index, field, below):
    """A number in 0..below from the family's stream."""
    return int.from_bytes(stream(family, index, field)[:8], "big") % below


def raw_bytes(family, index, field, count):
    """`count` pseudo-random bytes from the family's stream: generated, never a real key."""
    out = b""
    n = 0
    while len(out) < count:
        out += stream(family, index, f"{field}:{n}")
        n += 1
    return out[:count]


def long_length(family, index, least=256, most=4096):
    """A length spread over least..most across a family's 20 examples, with jitter."""
    step = (most - least) // PER_FAMILY
    return min(most, least + index * step + number(family, index, "length", step))


def length_bucket(value):
    size = len(value.encode())
    for below, name in LENGTH_BUCKETS:
        if size < below:
            return name
    return LONGEST_BUCKET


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


def tag(family, index, count=4):
    """`count` lower-case letters from the family's stream: what makes a templated value differ
    between seeds, so a held-out set shares no value with the training set."""
    return chars(family, index, "tag", string.ascii_lowercase, count)


def seeded(text, index):
    """A string to hash for a digest-shaped value: says `tot-example`, and names the seed."""
    return f"tot-example-{text}-{SEED}-{index}".encode()


def b64url(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def context(family, index, names=(), prefixes=(), paths=(), surroundings=(), always_path=False):
    """Context meta: `source` always, the reserved context keys when this example has them."""
    values = {"source": family}
    if names and index % 5 != 4:
        values["name"] = pick(family, index, "name", names)
    if prefixes and index % 3 != 2:
        values["prefix"] = pick(family, index, "prefix", prefixes)
    if paths and (always_path or index % 4 != 3):
        values["path"] = pick(family, index, "path", paths)
    if surroundings and index % 4 == 1:
        values["surrounding"] = pick(family, index, "surrounding", surroundings)
    return values


def example(example_id, value, label, meta):
    return {"id": example_id, "input": value, "label": label, "meta": {**meta, "length": length_bucket(value)}}


# Positive families: the value is a credential or secret-like value to redact.


def aws_access_key_id(index):
    family = "aws_access_key_id"
    prefix = "ASIA" if index % 4 == 0 else "AKIA"
    # Lower-case marker body: short and not an uppercase key-id pattern, but provider_prefix still matches.
    value = prefix + "example" + tag(family, index) + f"{index:02d}"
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
    value = prefix + "example" + tag(family, index) + f"{index:02d}"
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
    value = prefix + "example" + tag(family, index) + f"{index:02d}"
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
    value = prefix + "example-" + tag(family, index) + f"{index:02d}"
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
        value = "AIzaexample" + tag(family, index) + f"{index:02d}"
    else:
        value = "ya29.example" + tag(family, index) + f"{index:02d}"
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
        value = prefix + "example" + tag(family, index) + f"{index:02d}"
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
    raw = (f"tot synthetic example key {tag(family, index)} {index:02d} ZZZZ ".encode()) * 4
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
    word = tag(family, index)
    payload = b64url(json.dumps({"sub": f"example-user-{word}-{index:02d}", "scope": "demo"}, separators=(",", ":")).encode())
    signature = b64url(f"ZZZZexample-{word}-{index:02d}-signature".encode())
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
    word = tag(family, index)
    values = [
        f"hunter2-example-{word}",
        f"correct-horse-{word}-example-{index:02d}",
        f"Tr0ub4dor&3-{word}-example-{index:02d}",
        f"ZZZZ-example-password-{word}{index:02d}",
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
    value = f"{scheme}://app:ZZZZexample{tag(family, index)}{index:02d}@{host}:{port}/prod"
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
    value = base64.b64encode(f"example-user-{tag(family, index)}:ZZZZexample{index:02d}".encode()).decode()
    meta = context(
        family,
        index,
        names=["authorization", "AUTHORIZATION", "basic_auth"],
        prefixes=["Authorization: Basic "],
        paths=["requests.http", "src/client.ts", ".env"],
        surroundings=["# basic auth header", "call the status endpoint"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


# Long secrets (#108): 256 bytes to 4 KiB, as long OAuth tokens, JWTs with many claims, cloud
# session tokens and signed cookies are. Every body is drawn from the family's SHA-512 stream
# (pseudo-random, never a real credential) and starts with a ZZZZexample marker.


def long_random_token(index):
    family = "long_random_token"
    length = long_length(family, index)
    value = "ZZZZexample" + chars(family, index, "body", BASE64URL, length - len("ZZZZexample"))
    meta = context(
        family,
        index,
        names=["token", "access_token", "refresh_token", "auth_token", "client_secret", "SESSION_SECRET"],
        prefixes=['token = "', '"access_token": "', "Authorization: Bearer ", "REFRESH_TOKEN="],
        paths=[".env", "config/oauth.json", "deploy/.env.production", "src/client.ts"],
        surroundings=["# oauth tokens for the sync job", "refresh the access token before it expires"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def long_jwt(index):
    family = "long_jwt"
    length = long_length(family, index, least=512)
    header = b64url(json.dumps({"alg": "none", "typ": "JWT"}, separators=(",", ":")).encode())
    signature = b64url(b"ZZZZexample" + raw_bytes(family, index, "signature", 21 + number(family, index, "sig", 236)))
    claims = {
        "sub": f"example-user-{tag(family, index)}-{index:02d}",
        "iss": "https://auth.example.invalid",
        "aud": "example",
        "scope": "demo read write",
        "roles": ["example-reader", "example-writer"],
        "ctx": "",
    }
    skeleton = len(json.dumps(claims, separators=(",", ":")).encode())
    room = (length - len(header) - len(signature) - 2) * 3 // 4 - skeleton
    claims["ctx"] = chars(family, index, "ctx", ALNUM, max(room, 8))
    payload = b64url(json.dumps(claims, separators=(",", ":")).encode())
    value = f"{header}.{payload}.{signature}"
    meta = context(
        family,
        index,
        names=["authorization", "id_token", "access_token", "jwt"],
        prefixes=["Authorization: Bearer ", "Bearer ", '"id_token": "'],
        paths=["src/client.ts", "requests.http", ".env", "config/api.yaml"],
        surroundings=["fetch(url, { headers })", "API request with the session token"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def long_key_body(index):
    family = "long_key_body"
    length = long_length(family, index, least=320) // 4 * 4
    body = "ZZZZexample" + chars(family, index, "body", BASE64, length - len("ZZZZexample") - index % 3)
    value = body + "=" * (index % 3)
    meta = context(
        family,
        index,
        names=["aws_session_token", "AWS_SESSION_TOKEN", "session_token", "signing_key", "encryption_key"],
        prefixes=["aws_session_token = ", "AWS_SESSION_TOKEN=", '"SessionToken": "'],
        paths=[".aws/credentials", ".env", "config/secrets.toml", "deploy/.env.production"],
        surroundings=["# temporary credentials from the role", "session credentials for the uploader"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def long_session_cookie(index):
    family = "long_session_cookie"
    length = long_length(family, index, least=320)
    mac = hashlib.sha256(seeded("cookie-mac", index)).hexdigest()
    body = "ZZZZexample" + chars(family, index, "body", BASE64URL, length - len("ZZZZexample") - 2 - len(mac))
    value = f"{body}--{mac}"
    meta = context(
        family,
        index,
        names=["auth_cookie", "session_token", "SESSION_SECRET", "cookie_secret"],
        prefixes=["Cookie: _app_session=", "Set-Cookie: session=", 'session_token = "'],
        paths=["requests.http", "src/client.ts", ".env", "scripts/smoke.sh"],
        surroundings=["# signed session cookie for the admin user", "replay the logged-in request"],
    )
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


# Short random tokens in a quoted literal with no word for what they are (#111): a scrubber that
# finds `const BODY: &str = "..."` cannot tell a key from an opaque value, so these are labeled
# secret, and the classifier keeps them as main's model did. Bodies are random from the family's
# stream: alphanumeric, lower-case hex or base64url, 16 to 64 bytes, never 40 bytes of mixed-case
# alphanumerics (a scanner shape), with no provider prefix and no marker in the value, as
# `random_token_not_secret`'s bodies have none.


def quoted_token(index):
    family = "quoted_token"
    hexadecimal = index % 4 == 2
    alphabet = [ALNUM, ALNUM, string.digits + "abcdef", BASE64URL][index % 4]
    length = 16 + number(family, index, "length", 49)
    if length == 40 and not hexadecimal:
        length = 41
    value = chars(family, index, "body", alphabet, length)
    meta = context(
        family,
        index,
        paths=["src/lib.rs", "tests/fixtures/requests.json", "src/client.ts", "crates/app/src/scrub.rs"],
        surroundings=["assert_eq!(scrub(&input), expected);", "a value the test feeds the parser"],
    )
    # Always a prefix: with no context at all a random value is a nonce as often as a key. Hex
    # only after a secret word: quoted hex with no word for it is usually a digest or DER bytes.
    if hexadecimal:
        prefixes = ['    let token = "', '  secret: "', 'const SIGNING_KEY: &str = "']
    else:
        prefixes = ['    const BODY: &str = "', '  "value": "', "const FIXTURE = '", '        .body("', 'let input = format!("{}", "']
    meta["prefix"] = pick(family, index, "prefix", prefixes)
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


# Passwords where people paste them (#111): in a sentence or a chat line, and on a command line,
# with no secret word in the line for most. Until these, no password secret sat in prose or after
# a command, while plain-text and code not-secrets did, and the model suppressed about half of the
# symbol passwords erk sees in transcripts and shell history. Values are random from the family's
# stream (12 to 24 bytes of letters, digits and two or more of `!#$%&*?@^~`, as erk's examples), a
# fifth random alphanumeric, with no marker: a password has no shape a scanner keys on.

PASSWORD_SYMBOLS = "!#$%&*?@^~"
URL_SYMBOLS = "!$%&*^~-_."


def password(family, index, field="password", symbols=PASSWORD_SYMBOLS, least=12, most=24, hexadecimal=False):
    """A random password from the family's stream: `least` to `most` bytes with a digit, a lower
    and an upper case letter and two or more of `symbols`, or (every fifth) alphanumeric only, or
    (with `hexadecimal`, every fifth from the fourth) 32 to 40 hex digits, as `openssl rand -hex`."""
    if hexadecimal and index % 5 == 3:
        return chars(family, index, f"{field}:hex", "0123456789abcdef", 32 + number(family, index, f"{field}:hexlength", 9))
    length = least + number(family, index, f"{field}:length", most - least + 1)
    alphanumeric = index % 5 == 4
    alphabet = ALNUM if alphanumeric else ALNUM + symbols
    n = 0
    while True:
        value = chars(family, index, f"{field}:{n}", alphabet, length)
        kinds = all(any(test(c) for c in value) for test in (str.isdigit, str.islower, str.isupper))
        if kinds and (alphanumeric or sum(c in symbols for c in value) >= 2):
            return value
        n += 1


def password_in_text(index):
    family = "password_in_text"
    meta = context(
        family,
        index,
        paths=["notes/staging.md", "transcript.log", "docs/onboarding.md"],
        surroundings=["here are the creds for the staging box", "ping me if it doesn't work", "the vpn one changed again"],
    )
    if index % 2 == 0:
        meta.pop("path", None)  # erk passes no path
    meta["prefix"] = pick(
        family,
        index,
        "prefix",
        ["pw ", "log in with ", "it's ", "the password is ", "Use `", "new one: ", "root / ", "try ", "> "],
    )
    return example(f"s-{family}-{index:02d}", password(family, index), "secret", meta)


def password_on_command_line(index):
    family = "password_on_command_line"
    value = password(family, index, hexadecimal=True)
    prefix = pick(
        family,
        index,
        "prefix",
        ["mysql -u root -p", "sshpass -p ", "curl -u admin:", "deploy login --password ", "redis-cli -a ", "docker login -u ci -p ", "PGPASSWORD=", "$ psql -W "],
    )
    if prefix == "mysql -u root -p":
        # erk reads `-p<password>` as one word.
        prefix, value = "mysql -u root ", "-p" + value
    meta = context(
        family,
        index,
        paths=["scripts/restore.sh", ".bash_history", "Makefile", "transcript.log"],
        surroundings=["run this on the db host", "then restart the worker"],
    )
    meta["prefix"] = prefix
    return example(f"s-{family}-{index:02d}", value, "secret", meta)


def password_in_url(index):
    """A password in a connection string: alone after `scheme://user:` as erk's entropy detector
    reads it, or (every third) the whole URL with its host."""
    family = "password_in_url"
    scheme, name, host = [
        ("postgres", "DATABASE_URL", "db.example.invalid:5432/prod"),
        ("mysql", "MYSQL_DSN", "db.example.invalid:3306/app"),
        ("redis", "REDIS_URL", "cache.example.invalid:6379/0"),
        ("amqp", "AMQP_URL", "queue.example.invalid:5672/"),
        ("mongodb+srv", "MONGO_URI", "cluster0.example.invalid/app"),
    ][index % 5]
    secret = password(family, index, symbols=URL_SYMBOLS)
    user = pick(family, index, "user", ["app", "root", "admin", "svc_" + tag(family, index)])
    if index % 3 == 2:
        value = f"{scheme}://{user}:{secret}@{host}"
        prefix = pick(family, index, "prefix", [f"{name}=", f'"{name.lower()}": "', "url = "])
    else:
        value = secret
        prefix = pick(family, index, "prefix", [f"{scheme}://{user}:", f"{name}={scheme}://{user}:", f"  url: {scheme}://{user}:"])
    meta = context(
        family,
        index,
        paths=[".env", "config/settings.yaml", "docker-compose.yml"],
        surroundings=["# backing service connection", "connect to the worker queue"],
    )
    meta["prefix"] = prefix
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
    long_random_token,
    long_jwt,
    long_key_body,
    long_session_cookie,
    quoted_token,
    password_in_text,
    password_on_command_line,
    password_in_url,
]


# Negative families: high-entropy or plausible-looking values that are not secrets.


def sha256_digest(index):
    family = "sha256_digest"
    value = hashlib.sha256(seeded("digest", index)).hexdigest()
    if index % 4 == 3:
        value = value.upper()
    meta = context(
        family,
        index,
        names=["sha256", "checksum", "digest", "contentHash", "etag"],
        prefixes=["sha256: ", '  "der": "', 'const DIGEST: &str = "', '  "stdout": "'],
        paths=["Cargo.lock", "package-lock.json", "go.sum", "src/hash.rs", "docs/checksums.txt"],
        surroundings=["checksum of the release archive", "expected digest for the download"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def md5_sha1(index):
    family = "md5_sha1"
    if index % 2 == 0:
        value = hashlib.md5(seeded("md5", index)).hexdigest()
        names = ["md5", "checksum"]
    else:
        value = hashlib.sha1(seeded("sha1", index)).hexdigest()
        names = ["sha1", "commit", "git_sha"]
    if index % 4 == 3:
        value = value.upper()
    meta = context(
        family,
        index,
        names=names,
        prefixes=['  "hash": "', 'const COMMIT: &str = "', '"'],
        paths=["Cargo.lock", "src/main.rs", "go.sum", "docs/checksums.txt"],
        surroundings=["commit for the last release", "file checksum"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def uuid(index):
    family = "uuid"
    hx = hashlib.sha256(seeded("uuid", index)).hexdigest()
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
    raw = b"\x89PNG\r\n\x1a\n" + (f"tot example image {tag(family, index)} {index:02d} ZZZZ ".encode() * 2) + stream(family, index, "bytes")[:24]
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
    subject = pick(family, index, "subject", ["the build", "the quick brown fox", "lunch", "the release", "my review", "the plant", "this sentence"])
    verb = pick(family, index, "verb", ["passed", "jumps", "is at", "moves to", "waits for", "needs", "comes after"])
    rest = pick(family, index, "rest", ["linux and macos", "the lazy dog", "noon", "the pull request", "some water", "the dataset", "the meeting"])
    word = tag(family, index, 5)
    value = [
        f"{subject} {verb} {rest} with {word}",
        f"{subject} {verb} {rest}, {word}?",
        f"hello {word} world",
        f"please review {rest} for {word} when you have time",
        f"This is a synthetic example sentence about {rest} and {word} for the dataset.",
        f"remember to {word} the plants",
        f"{subject} {verb} {rest} on {word}",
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
    word = tag(family, index, 5)
    value = [
        f"camelCaseIdentifier{word.capitalize()}{index:02d}",
        f"snake_case_{word}_{index:02d}",
        f"handle_{word}_{index:02d}",
        f"v{number(family, index, 'major', 10)}.{number(family, index, 'minor', 100)}.{number(family, index, 'patch', 100)}",
        f"Option<Vec<{word.capitalize()}>>",
        f"manifest_{word}_{index:02d}.json",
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
    word = tag(family, index, 5)
    value = [
        f"https://example.invalid/{word}/{index:02d}?page=2",
        f"https://docs.example.invalid/guide/{word}-{index:02d}",
        f"{word}{index:02d}@example.invalid",
        f"https://github.com/tinkworks/tot/issues/{1 + number(family, index, 'issue', 100_000)}",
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
    word = tag(family, index, 5)
    value = [
        f"sk-scikit-learn-2024-{index:02d}-{word}-release-notes",
        f"sk-ml-pipeline-2024-{index:02d}-{word}-announcement",
        f"sk-learn-{word}-{index:02d}-docs",
        f"sk-kubernetes-operator-{word}-2024-{index:02d}-draft",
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
    raw = (f"tot example public key {tag(family, index)} {index:02d} ZZZZ ".encode()) * 3
    encoded = base64.b64encode(raw).decode()
    lines = [encoded[at : at + 64] for at in range(0, len(encoded), 64)]
    value = "-----BEGIN PUBLIC KEY-----\n" + "\n".join(lines) + "\n-----END PUBLIC KEY-----"
    names = ["public_key", "server.pem", "certificate"]
    if index % 2 == 1:
        # One 64-byte body line of a certificate, as a scanner reading a diff line by line sees it:
        # standard base64 of stream bytes, with no name.
        value = base64.b64encode(raw_bytes(family, index, "der", 48)).decode()
        names = []
    meta = context(
        family,
        index,
        names=names,
        paths=["certs/server.pub.pem", "keys/public.pem", "docs/keys.md"],
        surroundings=["public key for signature verification", "certificate bundled with the client"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def hex_color_and_numbers(index):
    family = "hex_color_and_numbers"
    n = number(family, index, "n", 1_000_000)
    value = [
        f"#{n:06x}",
        f"{n % 100_000}",
        f"{n % 10}.{number(family, index, 'fraction', 10**14):014d}",
        f"v{n % 10}.{n // 10 % 100}.{n // 1000 % 100}",
        f"{n % 1000}.{n // 1000 % 100:02d}%",
        f"0x{n % 4096:06x}",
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
    word = tag(family, index, 5)
    value = [
        f"placeholder value {word} {index:02d}",
        f"example fixture text {word} {index:02d}",
        f"not a real key ({word})",
        f"dummy entry {word} number {index:02d}",
    ][index % 4]
    meta = context(
        family,
        index,
        names=["example", "placeholder", "fixture_value"],
        paths=["tests/fixtures/keys.txt", "examples/config.toml", "src/test/java/FooTest.java"],
        surroundings=["fixture used by the test suite", "sample data for the docs"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


# Long values that are not secrets (#108): lockfile and SRI hashes, base64 data, UUID lists and
# minified data URIs. Hashes are digests of `tot-example-…` strings; blobs are bytes from the
# family's stream behind a file format's magic number.


def lockfile_hash(index):
    family = "lockfile_hash"
    digest = hashlib.sha512(seeded("lockfile", index)).digest()
    kind = index % 4
    if kind == 0:
        value = "sha512-" + base64.b64encode(digest).decode()
    elif kind == 1:
        value = "10c0/" + digest.hex()
    else:
        count = 4 + number(family, index, "count", 46)
        hashes = [hashlib.sha256(seeded(f"lockfile-{n}", index)).hexdigest() for n in range(count)]
        value = (",".join if kind == 2 else " ".join)(("sha256:" if kind == 2 else "--hash=sha256:") + h for h in hashes)
    meta = context(
        family,
        index,
        names=["integrity", "checksum", "hashes", "files", "content-hash"],
        prefixes=['"integrity": "', "checksum: ", "hashes = "],
        paths=["package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Pipfile.lock", "requirements.txt"],
        surroundings=["resolved dependency from the registry", "pinned hashes for the wheel files"],
        always_path=True,
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def sri_hash(index):
    family = "sri_hash"
    digests = [
        "sha256-" + base64.b64encode(hashlib.sha256(seeded("sri", index)).digest()).decode(),
        "sha384-" + base64.b64encode(hashlib.sha384(seeded("sri", index)).digest()).decode(),
        "sha512-" + base64.b64encode(hashlib.sha512(seeded("sri", index)).digest()).decode(),
    ]
    value = " ".join(digests) if index % 4 == 3 else digests[index % 3]
    meta = context(
        family,
        index,
        names=["integrity"],
        prefixes=['<script src="https://cdn.example.invalid/lib.js" integrity="', 'integrity="', '<link rel="stylesheet" integrity="'],
        paths=["index.html", "docs/_layouts/default.html", "web/public/index.html"],
        surroundings=['crossorigin="anonymous"', "subresource integrity for the CDN script"],
        always_path=True,
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


MAGIC = [b"\x1f\x8b\x08\x00", b"\x00asm\x01\x00\x00\x00", b"wOF2\x00\x01\x00\x00", b"\x89PNG\r\n\x1a\n"]


def long_base64_data(index):
    family = "long_base64_data"
    length = long_length(family, index, least=320)
    raw = MAGIC[index % len(MAGIC)] + raw_bytes(family, index, "bytes", length * 3 // 4)
    value = base64.b64encode(raw).decode()[:length]
    value = value[: len(value) // 4 * 4]
    meta = context(
        family,
        index,
        names=["data", "content", "payload", "font", "wasm", "snapshot", "blob"],
        prefixes=['"data": "', "content = ", 'const WASM = "', "FONT_DATA=", "blob: "],
        paths=["assets/fonts.json", "web/src/wasm.ts", "tests/fixtures/snapshot.json", "src/assets.rs", "docs/image.md"],
        surroundings=["embedded font so the page renders offline", "gzipped snapshot of the fixture"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def uuid_list(index):
    family = "uuid_list"
    count = 8 + number(family, index, "count", 100)
    ids = []
    for n in range(count):
        hx = hashlib.sha256(seeded(f"uuid-list-{n}", index)).hexdigest()
        ids.append(f"{hx[0:8]}-{hx[8:12]}-4{hx[13:16]}-a{hx[17:20]}-{hx[20:32]}")
    value = [",", ", ", " ", ";"][index % 4].join(ids)
    meta = context(
        family,
        index,
        names=["ids", "user_ids", "request_ids", "allowlist", "members"],
        prefixes=['"ids": "', 'ids = "', "ALLOWED_IDS="],
        paths=["config/allowlist.toml", "tests/fixtures/users.json", "src/seed.rs", "docs/accounts.md"],
        surroundings=["accounts allowed into the beta", "request ids from the access log"],
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def data_uri(index):
    family = "data_uri"
    length = long_length(family, index, least=320)
    kind = index % 4
    if kind == 3:
        # A minified, URL-encoded SVG: a path of random coordinates.
        head = "data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%3E%3Cpath%20d='M"
        coords = []
        n = 0
        while len(head) + len(",".join(coords)) + 16 < length:
            b = stream(family, index, f"coord:{n}")
            coords.append(f"{b[0] % 24}.{b[1] % 100}%20{b[2] % 24}.{b[3] % 100}")
            n += 1
        value = head + "L".join(coords) + "'/%3E%3C/svg%3E"
    else:
        mime = ["image/png", "font/woff2", "application/wasm"][kind]
        raw = MAGIC[[3, 2, 1][kind]] + raw_bytes(family, index, "bytes", length * 3 // 4)
        value = f"data:{mime};base64," + base64.b64encode(raw).decode()
    meta = context(
        family,
        index,
        names=["src", "background", "url", "icon", "font"],
        prefixes=["background-image: url(", "src: url(", '<img src="', '"icon": "'],
        paths=["styles/app.min.css", "web/dist/app.min.js", "assets/icons.json", "docs/index.html"],
        surroundings=["inlined by the bundler", "icon sprite for the toolbar"],
        always_path=True,
    )
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def quoted_hex_data(index):
    """Bytes written out in a quoted literal with no word for a secret (#111): DER or a hex dump
    in a test fixture (hex of 16 to 256 stream bytes), text as upper-case hex, or one 64-byte
    base64 line of a certificate body with no prefix, as a scanner reading a diff sees it."""
    family = "quoted_hex_data"
    if index % 4 == 3:
        value = base64.b64encode(raw_bytes(family, index, "der", 48)).decode()
        prefixes = []
    else:
        value = raw_bytes(family, index, "bytes", 16 + number(family, index, "length", 241)).hex()
        if index % 4 == 1:
            # Text written out as upper-case hex, as a tool's recorded output can be.
            text = f"com.example.{tag(family, index, 6)}.desktop|kTCCService{tag(family, index, 5).capitalize()}"
            value = text.encode().hex().upper()
        prefixes = ['  "der": "', '  "stdout": "', '    b: "', 'const BYTES: &str = "', "        hex!(\""]
    meta = context(
        family,
        index,
        prefixes=prefixes,
        paths=["tests/fixtures/cert.json", "contract/cases/inspect/calls.json", "crates/x509/src/tests.rs", "certs/ca.pem"],
        surroundings=["DER of the test certificate", "recorded output of the command"],
    )
    if prefixes:
        meta["prefix"] = pick(family, index, "prefix", prefixes)
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


def symbolic_constant(index):
    """Values with symbols in code that are no secret (#111), so the password families do not make
    every symbol a secret's: a 64-bit hex constant as a hash or RNG mixes it (`0x9E37…_u64`), and a
    password hash in PHC form (`$argon2id$v=19$m=…$salt$hash`) or the part of it after the
    parameters' last comma, as a scanner cuts it, with the salt and hash from the family's stream."""
    family = "symbolic_constant"
    if index % 2 == 0:
        digits = chars(family, index, "hex", "0123456789ABCDEF", 16)
        if index % 4 == 2:
            digits = "_".join(digits[at : at + 4] for at in range(0, 16, 4))
        value = "0x" + digits + pick(family, index, "suffix", ["_u64", "u64", "", "_u64"])
        prefixes = [".wrapping_mul(", "const MIX: u64 = ", "z ^= z >> 31; z = z * ", "    seed ^ "]
    else:
        salt = b64url(raw_bytes(family, index, "salt", 8 + number(family, index, "saltlen", 9))).replace("-", "+").replace("_", "/")
        digest = b64url(raw_bytes(family, index, "hash", 32)).replace("-", "+").replace("_", "/")
        m, t = pick(family, index, "m", ["64", "19456", "65536"]), pick(family, index, "t", ["1", "2", "3"])
        if index % 4 == 1:
            value = f"p=1${salt}${digest}"
            prefixes = [f'"$argon2id$v=19$m={m},t={t},', f'    const HASH: &str = "$argon2id$v=19$m={m},t={t},']
        else:
            value = f"$argon2id$v=19$m={m},t={t},p=1${salt}${digest}"
            prefixes = ['    let stored = "', '  "password_hash": "', "hash = "]
    meta = context(
        family,
        index,
        paths=["src/rng.rs", "crates/accounts/src/password.rs", "tests/fixtures/users.json"],
        surroundings=["splitmix64 finalizer", "stored hash of the test password"],
    )
    meta["prefix"] = pick(family, index, "prefix", prefixes)
    return example(f"n-{family}-{index:02d}", value, "not_secret", meta)


WORDS = [
    "hello", "world", "reset", "staging", "the", "build", "google", "sso", "fine", "later", "deploy",
    "admin", "review", "please", "thanks", "release", "notes", "merge", "main", "branch", "friday",
    "tomorrow", "lunch", "docs", "ready", "again", "forgot", "manager", "vault", "rotate",
]


def words_in_text(index):
    """Ordinary words and short phrases in the lines the password families use (#111): after
    `pw `, `log in with `, on a command line or in a quoted literal, so a prose or command-line
    prefix alone does not make a value a secret, as `message = "hello world"` is not."""
    family = "words_in_text"
    count = 1 + number(family, index, "count", 3)
    picked = [pick(family, index, f"word:{n}", WORDS) for n in range(count)]
    joiner = pick(family, index, "joiner", [" ", " ", "-", "_", ""])
    value = joiner.join(picked)
    if index % 4 == 1:
        value = value.capitalize()
    if index % 5 == 2:
        value += pick(family, index, "end", ["!", "?", ".", "2", "s"])
    meta = context(
        family,
        index,
        paths=["notes/staging.md", "transcript.log", "src/messages.rs"],
        surroundings=["ping me if it doesn't work", "ordinary prose from a pull request"],
    )
    meta["prefix"] = pick(
        family,
        index,
        "prefix",
        ["pw ", "log in with ", "it's ", "Use `", "try ", "> ", "deploy login --user ", 'message = "', '  "title": "', "    check(\""],
    )
    if index % 2 == 0:
        meta.pop("path", None)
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
    lockfile_hash,
    sri_hash,
    long_base64_data,
    uuid_list,
    data_uri,
    quoted_hex_data,
    symbolic_constant,
    words_in_text,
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
            "source": SOURCE_TEMPLATE.format(seed=SEED),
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
            "source": SOURCE_TEMPLATE.format(seed=SEED),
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


def edit_distance_at_most(a, b, limit):
    """True when `a` and `b` are at most `limit` single-character edits apart (banded Levenshtein)."""
    if abs(len(a) - len(b)) > limit:
        return False
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [limit + 1] * len(b)
        for j in range(max(1, i - limit), min(len(b), i + limit) + 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != b[j - 1]))
        if min(current) > limit:
            return False
        previous = current
    return previous[len(b)] <= limit


def digits_as_zero(value):
    return "".join("0" if c.isdigit() else c for c in value)


def held_out_check(examples):
    """A held-out set shares no value with the training set (the default seed): fails on any exact
    overlap, and reports near-duplicates per family on stderr: a training value equal once every
    digit is 0, or (values under 64 bytes) one or two edits away."""
    global SEED
    seed, SEED = SEED, DEFAULT_SEED
    try:
        training = build()
    finally:
        SEED = seed
    train_values = {ex["input"] for ex in training}
    exact = [ex["id"] for ex in examples if ex["input"] in train_values]
    if exact:
        raise SystemExit(f"--seed {seed}: {len(exact)} values equal a training value: {', '.join(exact[:10])}")
    shapes = {digits_as_zero(v) for v in train_values}
    short = [v for v in train_values if len(v.encode()) < 64]
    near = {}
    for ex in examples:
        value = ex["input"]
        close = digits_as_zero(value) in shapes or (
            len(value.encode()) < 64 and any(edit_distance_at_most(value, t, 2) for t in short)
        )
        if close:
            family = ex["meta"]["source"]
            near[family] = near.get(family, 0) + 1
    total = sum(near.values())
    detail = ", ".join(f"{family} {n}" for family, n in sorted(near.items())) or "none"
    print(f"held out against {DEFAULT_SEED}: 0 exact overlaps; {total} near-duplicates ({detail})", file=sys.stderr)
    same = template_neighbors(examples, training)
    detail = ", ".join(f"{family} {n}" for family, n in sorted(same.items())) or "none"
    print(f"  {sum(same.values())} of {len(examples)} have a same-template neighbor ({detail})", file=sys.stderr)


def template_neighbors(examples, training, at_least=0.85, head=256):
    """Per family, how many held-out values have a training value of the same family with a
    difflib ratio of `at_least` or more over their first `head` bytes: the same template with
    other tagged letters or digits (`hunter2-example-abcd` against `hunter2-example-wxyz`), which
    the edit-distance check above lets through."""
    import difflib

    by_family = {}
    for ex in training:
        by_family.setdefault(ex["meta"]["source"], []).append(ex["input"][:head])
    same = {}
    for ex in examples:
        family, value = ex["meta"]["source"], ex["input"][:head]
        matcher = difflib.SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(value)
        for other in by_family.get(family, []):
            matcher.set_seq1(other)
            if matcher.real_quick_ratio() >= at_least and matcher.quick_ratio() >= at_least and matcher.ratio() >= at_least:
                same[family] = same.get(family, 0) + 1
                break
    return same


def main():
    global SEED
    parser = argparse.ArgumentParser(description="Generate datasets/secret-vs-not (issue #9).")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--seed", default=SEED, help="another seed writes a held-out set of the same families, with no value in common")
    args = parser.parse_args()
    SEED = args.seed
    if SEED != DEFAULT_SEED:
        held_out_check(build())
    dataset_id, count = write(args.out)
    print(f"{args.out}: {count} examples, {dataset_id}")


if __name__ == "__main__":
    main()
