# Replay evaluation

Tools for comparing fused-score calibrations against real agent queries, without
touching production while a comparison runs.

## Procedure

1. Extract labels from telemetry. Only agent traffic (`caller_kind = 'external'`)
   produces labels; background-agent searches and reads are excluded:

   ```
   uv run python -m benchmarks.replay_eval.cli
   ```

2. Pin a corpus snapshot so every variant is compared against identical data:

   ```
   ./scripts/replay-snapshot.sh
   ```

   Reading a memory raises its `access_score`, which feeds the ranking. The
   snapshot therefore zeroes `access_score` in the snapshot copy only, so every
   variant starts from the same scores. Never run against the source store.

3. Run the comparison:

   ```
   uv run python -m benchmarks.replay_eval.run \
     --dsn postgresql://replay:replay@127.0.0.1:5455/mcp_memory \
     --seed 0
   ```

   Every label in `artifacts/labels.jsonl` is replayed once per variant against
   the production-composed search path. Pass `--output` to change where the JSON
   report lands (default `artifacts/comparison.json`).

4. Read the report. Each entry under `"variants"` is a `VariantMetrics` mapping
   (mean reciprocal rank, hit@k, unretrieved rate). A challenger's
   `"delta_vs_baseline"` is a `PairedDelta` mapping: check `significant` before
   trusting `delta`, since an interval that spans zero is not evidence either
   way. A significant gain on a control invalidates the run.
