#!/usr/bin/env bash
# Run a command while holding the shared CPU lock (see ~/Development/BENCH_COORDINATION.md).
# Waits (retrying every 60 s) until the lock is free, always releases it on exit.
LOCK="$HOME/Development/.cpu-bench.lock"
until mkdir "$LOCK" 2>/dev/null; do
  echo "$(date) waiting for $LOCK (held by: $(cat "$LOCK/owner" 2>/dev/null))"; sleep 60
done
echo "llm-gateway-bench: $* ($(date))" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT INT TERM
"$@"
