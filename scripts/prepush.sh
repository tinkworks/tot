#!/usr/bin/env bash
# The pre-push gate: CI's own commands, fastest first, only the ones your change can affect,
# stopping at the first failure. Usage: scripts/prepush.sh [--quick] [--all] [--plan] [--attest]
#   --quick  fmt, host clippy and tests only (still change-aware)
#   --all    every step, whatever changed (what `make ci` runs)
#   --plan   print the steps it would run, run nothing
#   --attest check HEAD in a clean worktree of the commit, sign the result into refs/attest/<sha>
#            (key: $TOT_ATTEST_KEY; docs/attest.md); --publish REMOTE also pushes that ref on a pass
# Changed files: everything since the merge-base with $PREPUSH_BASE (default origin/main), plus
# uncommitted and untracked files. Prose no test reads runs nothing. Each step prints a whole
# "start" line before it runs (a hung step is named) and its wall time after; a failure prints the
# step's output and a one-line `rerun:` command. Installed as the pre-push hook by
# scripts/install-hooks.sh; skip it once with `git push --no-verify`.
# Left to CI: coverage, Postgres/Valkey integration, per-feature builds, clippy for macOS, semver,
# the formal checks (scripts/verify.sh) and the jobs of the other workflows.
# Clippy for Windows (`cross`) runs when a changed Rust file has code for some platforms only, and is
# skipped, saying so, when its target isn't installed: the gate never installs it. It looks only for a
# `cfg` in the changed files: a `mod` gated in another file or a manifest's `[target.…]` is left to CI.
# Portable to macOS's bash 3.2: no associative arrays, no mapfile.
set -euo pipefail

# This file's directory, also when prepush.test.sh sources it.
PREPUSH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Steps in run order: cheapest first, so the common failure (formatting) costs seconds.
ALL_STEPS="fmt
script-tests unsafe repo-rules lock-rules lint-scripts deny shear clippy clippy-all-features cross doc
test
"
QUICK_STEPS="fmt
clippy test"
# Checks of CI's `static` job that run only there, each with the reason. Every other check of that
# job is a step above (static_checks), and scripts/prepush.test.sh compares the two lists with the
# workflow, so a check added to one side alone fails it.
# shellcheck disable=SC2034 # read by prepush.test.sh
CI_ONLY_STATIC="tla" # needs Java and a pinned tla2tools.jar; only when a spec changed (scripts/verify.sh)
# The target of the `cross` step, one of the two that CI's `cross` job lints.
CROSS_TARGET=x86_64-pc-windows-msvc
# The words of a step list, without template strip markers.
steps_of() { printf '%s\n' "$1" | sed 's/#.*//' | xargs; }
ALL_STEPS="$(steps_of "$ALL_STEPS")"
QUICK_STEPS="$(steps_of "$QUICK_STEPS")"

# The command for a step: CI's. (CI also runs the tests under leak-check.sh with a fixed PBT_SEED.)
step_cmd() {
  case "$1" in
    fmt) echo "cargo fmt --all --check" ;;
    script-tests) echo "bash scripts/prepush.test.sh" ;;
    # --all only: its findings depend on the installed tools' versions (pins: ci/tools.txt).
    lint-scripts) echo "scripts/lint.sh" ;;
    unsafe) echo "scripts/check-unsafe.sh" ;;
    repo-rules) echo "scripts/ci/repo-rules.sh ${PREPUSH_BASE:-origin/main}" ;;
    lock-rules) echo "scripts/ci/lock-rules.sh ${PREPUSH_BASE:-origin/main}" ;;
    deny) echo "cargo deny --locked check" ;;
    shear) echo "cargo shear" ;;
    clippy) echo "cargo clippy --locked --all-targets --profile ci -- -D warnings" ;;
    clippy-all-features) echo "cargo clippy --locked --all-targets --all-features --profile ci -- -D warnings" ;;
    cross) echo "scripts/cross-clippy.sh $CROSS_TARGET --locked --all-features --profile ci" ;;
    doc) echo "RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --no-deps --all-features --profile ci" ;;
    test)
      if command -v cargo-nextest >/dev/null 2>&1; then
        echo "cargo nextest run --locked --cargo-profile ci --profile ci"
      else
        echo "cargo test --locked --profile ci"
      fi ;;
    *) echo "unknown step: $1" >&2; return 2 ;;
  esac
}

# The names the `static` job gives the checks a step runs, or `-` for a step of another job.
static_checks() {
  case "$1" in
    fmt | unsafe | repo-rules | lock-rules | deny | shear) echo "$1" ;;
    lint-scripts) echo "actionlint shellcheck typos zizmor links scripts" ;;
    *) echo "-" ;;
  esac
}

# Why a step can't run here (a missing optional tool), or nothing when it can.
step_missing() {
  case "$1" in
    deny) command -v cargo-deny >/dev/null 2>&1 || echo "cargo-deny not installed: make tools" ;;
    unsafe)
      if ! python3 -c 'import tomllib' 2>/dev/null; then
        echo "needs python 3.11 or newer on PATH"
      else
        # CI still checks it. Any other failure is the step's own to report.
        "$PREPUSH_DIR/ci/pinned-binary.sh" tinkworks/repo-rules 2>&1 | grep 'no prebuilt binary' || true
      fi ;;
    # CI still checks them. Any other failure is the step's own to report. (The repositories are
    # spelled out: scripts/template/init.py keeps only those it knows.)
    repo-rules) "$PREPUSH_DIR/ci/pinned-binary.sh" tinkworks/repo-rules 2>&1 | grep 'no prebuilt binary' || true ;;
    lock-rules) "$PREPUSH_DIR/ci/pinned-binary.sh" tinkworks/lock-rules 2>&1 | grep 'no prebuilt binary' || true ;;
    cross)
      # cross-clippy.sh installs a missing target, so it runs only when the target is there.
      local targets
      if ! targets="$(rustup target list --installed 2>/dev/null)"; then
        echo "can't list the installed targets with rustup; CI's cross job lints for Windows"
      elif ! grep -qxF "$CROSS_TARGET" <<<"$targets"; then
        echo "not linted for Windows here, CI's cross job does it; to lint here: rustup target add $CROSS_TARGET"
      fi ;;
    shear) command -v cargo-shear >/dev/null 2>&1 || echo "cargo-shear not installed: cargo binstall cargo-shear" ;;
  esac
  return 0
}

# Files that differ from the base: committed since the merge-base, uncommitted, untracked.
# PREPUSH_CHANGED (newline-separated paths, may be empty) replaces the git query, for tests.
changed_files() {
  if [[ -n "${PREPUSH_CHANGED+x}" ]]; then
    printf '%s\n' "$PREPUSH_CHANGED"
    return 0
  fi
  local base mb
  base="${PREPUSH_BASE:-origin/main}"
  if ! mb="$(git merge-base HEAD "$base" 2>/dev/null)"; then
    echo "prepush: no merge-base with $base; checking everything" >&2
    echo "*"
    return 0
  fi
  {
    # A rename at its old path too, and names unquoted.
    git -c core.quotePath=false diff --name-only --no-renames "$mb" HEAD
    git -c core.quotePath=false diff --name-only --no-renames HEAD
    git -c core.quotePath=false ls-files --others --exclude-standard
  } | sort -u
}

# Whether CI's `rust` check runs for the paths on stdin: `rust=true` or `rust=false`, or nothing when
# ci-verdict can't tell (a file without a rule, an odd name, no binary for this machine). The
# pinned binary is the one the CI action uses (ci/tools.txt). PREPUSH_CI_VERDICT replaces it, for
# tests.
ci_verdict_rust() {
  local bin="${PREPUSH_CI_VERDICT:-}"
  if [[ -z "$bin" ]]; then
    bin="$("$PREPUSH_DIR/ci/pinned-binary.sh" tinkworks/ci-verdict)" || return 0
  fi
  local out err
  err="$(mktemp)"
  # The reason goes to stderr: shown only when there is no answer, such as a file without a rule.
  out="$("$bin" plan --paths - --check rust 2>"$err")" || sed 's/^/prepush: /' "$err" >&2
  rm -f "$err"
  echo "$out"
}

# Whether a changed Rust file (paths on stdin) has code for some platforms only: `cfg` with `unix`,
# `windows` or a `target_` key, or `cfg_select!`. The whole file counts, not only the changed lines:
# code that isn't gated can use a helper that is. A file that can't be read counts; a deleted one
# doesn't.
platform_code() {
  local path rc
  while IFS= read -r path; do
    [[ "$path" == *.rs && -f "$path" ]] || continue
    [[ -r "$path" ]] || return 0
    rc=0
    # As one line, so that a `cfg` spread over several is seen.
    LC_ALL=C tr '\n' ' ' <"$path" |
      LC_ALL=C grep -E 'cfg_select!|cfg(_attr)?!?[[:space:]]*\([^];{}]*(unix|windows|target_)' >/dev/null || rc=$?
    [[ "$rc" == 1 ]] || return 0
  done
  return 1
}

# The steps to run, one per line, for MODE (normal|quick|all) and the changed paths on stdin. CI's
# `rust` check, from ci-verdict.toml, decides the tests; the narrower local steps below follow the
# same paths (a source edit can drop a dependency's last use, a manifest edit changes the lock).
plan_steps() {
  local mode="$1" path paths any=0 rust=0 unsafe=0 deny=0 self=0 test=0 all=0 cross=0 steps step
  paths="$(cat)"
  # Tests read files outside the crates too (README.md, AGENTS.md, scripts/): run them for
  # every change CI runs them for (ci-verdict.toml). In doubt they run.
  if [[ -n "${paths//$'\n'/}" && "$(printf '%s\n' "$paths" | ci_verdict_rust)" != rust=false ]]; then test=1; fi
  while IFS= read -r path; do
    [[ -n "$path" ]] && any=1
    case "$path" in
      "") ;;
      # No merge-base: changed_files says "*".
      "*") all=1 ;;
      Cargo.toml | Cargo.lock) rust=1; deny=1 ;;
      crates/*/Cargo.toml | apps/*/Cargo.toml) rust=1; deny=1 ;;
      crates/* | apps/*) rust=1 ;;
      deny.toml) deny=1 ;;
      rust-toolchain.toml | rustfmt.toml | clippy.toml | .cargo/* | .config/nextest.toml) rust=1 ;;
      repo-rules.toml | scripts/check-unsafe.sh) unsafe=1 ;;
      scripts/prepush.sh | scripts/prepush.test.sh | scripts/install-hooks.sh | .githooks/*) self=1 ;;
      scripts/* | docs/* | .github/workflows/*) ;;
      *.rs) rust=1 ;;
    esac
  done <<<"$paths"
  [[ "$mode" == all ]] && all=1
  if [[ "$rust" == 1 ]] && platform_code <<<"$paths"; then cross=1; fi
  steps="$ALL_STEPS"
  [[ "$mode" == quick ]] && steps="$QUICK_STEPS"
  for step in $steps; do
    if [[ "$all" == 1 ]]; then echo "$step"; continue; fi
    case "$step" in
      test) [[ "$rust" == 1 || "$test" == 1 ]] && echo "$step" ;;
      fmt | clippy | clippy-all-features | doc) [[ "$rust" == 1 ]] && echo "$step" ;;
      cross) [[ "$cross" == 1 ]] && echo "$step" ;;
      script-tests) [[ "$self" == 1 ]] && echo "$step" ;;
      unsafe) [[ "$rust" == 1 || "$unsafe" == 1 ]] && echo "$step" ;;
      deny) [[ "$deny" == 1 ]] && echo "$step" ;;
      # Any file may be under a rule of repo-rules.toml; CI runs it on every change.
      repo-rules) [[ "$any" == 1 ]] && echo "$step" ;;
      # Cargo.lock, and the other lock files it checks against that one.
      lock-rules) [[ "$deny" == 1 ]] && echo "$step" ;;
      # A source edit can drop a dependency's last use.
      shear) [[ "$rust" == 1 || "$deny" == 1 ]] && echo "$step" ;;
    esac
  done
  return 0
}

now_ms() {
  if [[ -n "${EPOCHREALTIME:-}" ]]; then
    local us="${EPOCHREALTIME/[.,]/}"
    echo $((10#$us / 1000))
  else
    echo $(($(date +%s) * 1000))
  fi
}

# 1234 -> 1.2s; 125000 -> 2m05s.
fmt_ms() {
  local ms="$1"
  if ((ms >= 60000)); then
    printf '%dm%02ds' $((ms / 60000)) $((ms % 60000 / 1000))
  else
    printf '%d.%ds' $((ms / 1000)) $((ms % 1000 / 100))
  fi
}

# The line after a step: "prepush: clippy ok 12.3s".
timing_line() {
  echo "prepush: $1 $2 $(fmt_ms "$3")"
}

# "ms step" lines on stdin -> "prepush: slowest: test 41.2s, clippy 12.0s, fmt 0.4s" (top 3).
slowest_summary() {
  local out="" ms step
  while read -r ms step; do
    [[ -z "$step" ]] && continue
    out="${out:+$out, }$step $(fmt_ms "$ms")"
  done < <(sort -rn | head -n 3)
  [[ -n "$out" ]] && echo "prepush: slowest: $out"
  return 0
}

# Run one step with its output captured; on failure print the output and how to rerun it.
run_step() {
  local step="$1" cmd start rc=0 log elapsed
  cmd="$(step_cmd "$step")"
  echo "prepush: $step ... start"
  log="$(mktemp)"
  start="$(now_ms)"
  bash -c "$cmd" >"$log" 2>&1 || rc=$?
  elapsed=$(($(now_ms) - start))
  if [[ "$rc" == 0 ]]; then
    timing_line "$step" ok "$elapsed"
  else
    cat "$log"
    timing_line "$step" FAILED "$elapsed"
    echo "rerun: $cmd"
  fi
  rm -f "$log"
  TIMINGS="${TIMINGS}${elapsed} ${step}"$'\n'
  return "$rc"
}

# Run the planned steps in order, stopping at the first failure.
run_plan() {
  local plan="$1" step why rc=0 start
  TIMINGS=""
  if [[ -z "$plan" ]]; then
    echo "prepush: nothing to check (no file this gate covers changed)"
    return 0
  fi
  start="$(now_ms)"
  for step in $plan; do
    why="$(step_missing "$step")"
    if [[ -n "$why" ]]; then
      echo "prepush: $step skipped ($why)"
      continue
    fi
    run_step "$step" || { rc=$?; break; }
  done
  printf '%s' "$TIMINGS" | slowest_summary
  if [[ "$rc" == 0 ]]; then
    timing_line all ok $(($(now_ms) - start))
  fi
  return "$rc"
}

# The steps that ran, from run_plan's TIMINGS ("ms step" lines), comma-separated in run order.
ran_steps() {
  local ms step out=""
  while read -r ms step; do
    [[ -n "$step" ]] && out="${out:+$out,}$step"
  done <<<"$TIMINGS"
  echo "$out"
}

# The signer: prints the attestation for commit $1, checks $2, result $3. Run in the worktree.
attest_sign() {
  cargo run --locked -q -p tot-attest --profile ci -- sign --key-file "$ATTEST_KEY" --commit "$1" --checks "$2" --result "$3"
}

# Stores attestation text $2 for commit $1 as refs/attest/<commit>: a parentless commit whose tree
# holds one file, `attestation`. Read one back: git show refs/attest/<commit>:attestation
store_attestation() {
  local sha="$1" blob tree commit
  blob="$(printf '%s\n' "$2" | git hash-object -w --stdin)"
  tree="$(printf '100644 blob %s\tattestation\n' "$blob" | git mktree)"
  commit="$(GIT_AUTHOR_NAME=tot-attest GIT_AUTHOR_EMAIL=tot-attest@localhost GIT_COMMITTER_NAME=tot-attest \
    GIT_COMMITTER_EMAIL=tot-attest@localhost git commit-tree --no-gpg-sign "$tree" -m "tot-attest $sha")"
  git update-ref "refs/attest/$sha" "$commit"
}

# --attest: run the plan for HEAD in a clean worktree of it (kept under the git dir, so its own
# target/ stays warm between pushes, and nothing uncommitted or ignored in your checkout is read),
# then sign (tree key, the steps that ran, tools hash, result). Returns the gate's status.
attest_head() {
  local mode="$1" remote="$2" sha wt plan rc=0 checks result att
  ATTEST_KEY="${TOT_ATTEST_KEY:-$HOME/.config/tot-attest/key.pk8}"
  if [[ ! -f "$ATTEST_KEY" ]]; then
    echo "prepush: --attest needs a signing key at $ATTEST_KEY (TOT_ATTEST_KEY): see docs/attest.md" >&2
    return 2
  fi
  sha="$(git rev-parse HEAD)"
  wt="$(git rev-parse --path-format=absolute --git-common-dir)/tot-attest/worktree"
  if [[ -e "$wt/.git" ]]; then
    git -C "$wt" checkout -q --force --detach "$sha"
    git -C "$wt" clean -q -f -d -x -e /target
  else
    git worktree add -q --detach "$wt" "$sha"
  fi
  echo "prepush: attesting $sha in $wt"
  cd "$wt"
  plan="$(changed_files | plan_steps "$mode")"
  run_plan "$plan" || rc=$?
  checks="$(ran_steps)"
  if [[ -z "$checks" ]]; then
    echo "prepush: no check ran: nothing to attest"
    return "$rc"
  fi
  result=pass
  [[ "$rc" == 0 ]] || result=fail
  att="$(attest_sign "$sha" "$checks" "$result")" || { echo "prepush: signing failed" >&2; return 2; }
  store_attestation "$sha" "$att"
  echo "prepush: attested $result ($checks): refs/attest/$sha"
  if [[ -n "$remote" && "$rc" == 0 ]]; then
    git push -q --no-verify "$remote" "refs/attest/$sha:refs/attest/$sha"
    echo "prepush: published refs/attest/$sha to $remote"
  fi
  return "$rc"
}

main() {
  local mode=normal plan_only=0 attest=0 remote="" arg plan
  while (($# > 0)); do
    arg="$1"
    shift
    case "$arg" in
      --quick | --all)
        [[ "$mode" == normal ]] || { echo "prepush: --quick and --all exclude each other" >&2; return 2; }
        mode="${arg#--}" ;;
      --plan) plan_only=1 ;;
      --attest) attest=1 ;;
      --publish)
        (($# > 0)) || { echo "prepush: --publish needs a remote" >&2; return 2; }
        remote="$1"
        shift ;;
      -h | --help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; return 0 ;;
      *) echo "prepush: unknown argument: $arg (try --help)" >&2; return 2 ;;
    esac
  done
  cd "$(git rev-parse --show-toplevel)"
  # A push from a linked worktree runs this hook with GIT_DIR set. Left in place, the tests' `git
  # init`, `commit` and `tag` in scratch directories would write to this repository instead.
  # shellcheck disable=SC2046 # a list of variable names
  unset $(git rev-parse --local-env-vars)
  if [[ -n "$remote" && "$attest" == 0 ]]; then
    echo "prepush: --publish goes with --attest" >&2
    return 2
  fi
  if [[ "$attest" == 1 && "$plan_only" == 0 ]]; then
    attest_head "$mode" "$remote"
    return
  fi
  plan="$(changed_files | plan_steps "$mode")"
  if [[ "$plan_only" == 1 ]]; then
    [[ -n "$plan" ]] && echo "$plan"
    return 0
  fi
  run_plan "$plan"
}

# Sourced by scripts/prepush.test.sh for its functions; run directly, it checks.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
