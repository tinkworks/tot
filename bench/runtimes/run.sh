#!/usr/bin/env bash
# Builds the prototypes (release, as root's `dist` profile), trains the toy models, then runs every
# runtime on every model ROUNDS times, interleaved, under /usr/bin/time -l (macOS) for peak memory.
# Writes OUT/results.jsonl, one line per run, and prints the summary rows (summarize.py).
#
#   bench/runtimes/run.sh [ROUNDS=5] [OUT=bench/runtimes/target/bench-out]
set -euo pipefail
cd "$(dirname "$0")"
rounds=${1:-5}
out=${2:-target/bench-out}
cargo build --release --locked
mkdir -p "$out"
./target/release/rt-gen "$out/models" | tee "$out/gen.txt"
results="$out/results.jsonl"
: > "$results"
for round in $(seq 1 "$rounds"); do
    for model in linear gbdt mlp; do
        # ort-default: the ort binary with ort's default device policy (CoreML on macOS).
        for runtime in own tract ort ort-default; do
            bin="target/release/rt-${runtime%-default}"
            device=cpu
            [ "$runtime" = ort-default ] && device=default
            # 1-minute load average, before the run: the machine may be shared.
            load=$(uptime | sed -E 's/.*load averages?: ([0-9.]+).*/\1/')
            RT_ORT_DEVICE=$device /usr/bin/time -l -o "$out/time.txt" "$bin" "$model" "$out/models" > "$out/line.json"
            rss=$(awk '/maximum resident set size/ {print $1}' "$out/time.txt")
            peak=$(awk '/peak memory footprint/ {print $1}' "$out/time.txt")
            size=$(stat -f %z "$bin")
            sed -E "s/}\$/,\"round\":$round,\"load1\":$load,\"max_rss\":$rss,\"peak_footprint\":$peak,\"bin_bytes\":$size}/" "$out/line.json" >> "$results"
            tail -1 "$results"
        done
    done
done
python3 summarize.py "$results"
