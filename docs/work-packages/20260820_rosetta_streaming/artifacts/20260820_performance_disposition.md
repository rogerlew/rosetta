# Streaming Performance Disposition

## Apples-to-Apples Measurement

The following cold-process measurements use the same bundled DuckDB database,
the same one-sample `predict_kwargs` workload, and separate processes for each
mode. This is representative of a WEPPcloud soil-horizon prediction, though it
is not a complete disturbed9002_wbt end-to-end run.

    Rosetta3 streaming: max RSS 83,408 KB; elapsed 0.60 s
    Rosetta3 resident:  max RSS 86,400 KB; elapsed 0.42 s
    Rosetta2 streaming: max RSS 82,280 KB; elapsed 0.57 s
    Rosetta2 resident:  max RSS 86,016 KB; elapsed 0.42 s

The opt-in Rosetta benchmark also passed with streaming prediction means of
`0.256130 s` for Rosetta3 and `0.259666 s` for Rosetta2 over three runs.

## Disposition

This package accepts the measured tradeoff. The requested default is a bounded
memory lifetime for workers that commonly instantiate Rosetta once or a few
times; the cold-process measurements reduce peak RSS by approximately 3–4 MiB
per model at the cost of approximately 0.15–0.18 seconds for one prediction.
No latency service-level objective was supplied for this library, and the
existing WEPPcloud soil tests pass without call-site changes.

Follow-up optimization is required if a representative disturbed9002_wbt
workload demonstrates that the added per-prediction latency is operationally
unacceptable. Candidate work includes reducing ANN parse overhead or evaluating
a bounded on-disk model representation; neither is introduced here.
