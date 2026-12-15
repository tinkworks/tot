# tot

This or that: small, fast decision models in Rust that classify, score and detect. No LLMs.

## Status

The eval harness (`tot eval`, `tot gate`), the dataset format, the string features and the first
model and dataset (`models/secret.json`, `datasets/secret-vs-not`) work. The repository is the
[rust-build](https://github.com/tinkworks/rust-build) template, renamed and cut down; its template
parts are still to be cut ([#27](https://github.com/tinkworks/tot/issues/27)). The plan is in the
milestones and issues of this repository.

## What it is

tot is a runtime and an eval harness for small decision models. A model takes an input and answers
a question with a label or a score: is this a secret, is this spam, is this request low quality.
It runs on the CPU in Rust, with no Python at runtime.

Every decision can be explained: the features it saw, the score, and the threshold it was compared
to. tot never generates text and never acts. It does not call or contain an LLM.

tot is the home of small decision models. Per the owner's decision in
[#33](https://github.com/tinkworks/tot/issues/33), tot owns the secret-vs-not dataset and the small
decision models trained on it: it ships each as a model file with its recipe (data, features,
training settings) and its eval report. The first is the secret-or-not classifier, trained on
tot's own dataset of fake secrets. Models for other uses are not covered by that decision.

erk uses the secret classifier: it loads the model file through tot's library and runs it, and does
not retrain it. erk keeps its own end-to-end evals. Who sets thresholds is open
([#13](https://github.com/tinkworks/tot/issues/13)).

## Where it sits

tot is one of the tinkworks projects around [mek](https://github.com/tinkworks/mek).

- **erk** (secrets scrubber) loads tot's secret classifier to tell a secret from a harmless
  string.
- **mek** (source host and issue tracker) uses tot to moderate requests and issues from strangers,
  to score trust, and to spot spam and low-quality AI-written content.
- **waaagh** (agent operator) may use it too.

## Policy

The code and the training method are open. For the hosted mek, the anti-abuse weights and
thresholds stay private and are released after a delay. Off-the-shelf models come first, until
tot's own are ready.

## Template parts

The template's server, database, jobs and client crates are still here and may go. `apps/tot` is
the CLI and `fuzz/` holds the fuzz targets. See `AGENTS.md` for the map. Until the parts are cut,
the CLI and the server still have the template's commands and routes, and a test keeps these
tables in step with the code. Apart from `tot eval` and `tot gate`, none of it is tot's own.

### Commands

`tot --help` lists them; `tot <command> --help` gives the flags.

| Command | |
| --- | --- |
| `tot serve` | the API server (`--database-url`, `--valkey-url`, `--migrate`, `--jobs`) |
| `tot get`, `tot ws`, `tot loadgen` | HTTP/1.1 + HTTP/2 client, WebSocket client, load generator |
| `tot call`, `tot mcp` | the capability table from the command line, or as an MCP server over stdio |
| `tot eval <model> <dataset> --positive <label>` | score a dataset with a string model and report precision, recall, ROC and PR curves, calibration and cost, per `--slice`; `--save` keeps the report next to the model, `--accept` records it as the baseline ([docs/evals.md](docs/evals.md)) |
| `tot gate [dir]` | the eval regression gate: re-evaluate every model with a baseline and fail when a metric is worse than its baseline by more than its tolerance, or the threshold or dataset changed without a new baseline ([docs/evals.md](docs/evals.md#the-regression-gate)) |
| `tot token`, `tot cert`, `tot env` | HS256 tokens, self-signed certificates, `.env` presets |
| `tot migrate status\|up\|up-one\|down\|force\|list` | schema migrations (`--fake` needs no database) |
| `tot jobs ping\|counts\|work` | enqueue, count and run background jobs |
| `tot admin users\|health\|traffic\|status` | inspect a running server over its API (`--url`, `--json`) |
| `tot devup up\|down\|ps\|logs\|restart\|env` | the local stack in [docker-compose.yml](docker-compose.yml): Postgres 17, Valkey 8, an OTel collector and the API |
| `tot scaffold crate\|command\|handler <name>` | generate a new crate, subcommand or handler (`--dry-run`; never overwrites) |
| `tot inspect --scenario steady\|bursty\|noisy` | the event bus under load, as a streaming report |

### API

| Route | |
| --- | --- |
| `GET /healthz` | liveness (store ping cached 5 s), `cache-control: no-store` |
| `GET /readyz` | readiness: all probes; 503 once shutdown starts so load balancers drain |
| `GET /api/info` | negotiated HTTP version, peer address, uptime |
| `GET /api/users?pageSize=&cursor=` | cursor-paginated, cached 30 s (`x-cache: hit|miss`) |
| `POST /api/users` | `{"name": ...}`; invalidates the cache |
| `POST /api/token`, `GET /api/me` | issue / verify HS256 bearer tokens |
| `GET /api/admin/traffic` | per-route counts and latency, keyed by matched route |
| `GET /api/admin/healthchecks` | probe results with latency |
| `GET /api/methods` | the capability table: each method's name, safety class and params |
| `POST /api/call/{name}` | call a table method with a JSON params object (`Content-Type: application/json`) |
| `/ws` | WebSocket echo (HTTP/1.1 upgrade or HTTP/2 extended CONNECT) |
| `GET /metrics` | Prometheus text: request counts and latency per route (and job counters with `--jobs`) |

## Develop

```bash
cargo c && cargo lint && cargo t
```

[docs/benchmarks.md](docs/benchmarks.md) holds tot's measurements: the runtime comparison ([R1](docs/benchmarks.md#runtimes-for-small-decision-models)) and the first shipped model ([S1](docs/benchmarks.md#the-secret-classifier), [S2](docs/benchmarks.md#the-secret-classifier)).

## License

Licensed under the [Functional Source License, Version 1.1, ALv2 Future License](LICENSE-FSL.md)
(FSL-1.1-ALv2): the source is available, you may use it for anything except a competing service, and
each version becomes Apache-2.0 two years after its release. Unless you explicitly state otherwise,
any contribution intentionally submitted for inclusion in this project by you is licensed the same
way.
