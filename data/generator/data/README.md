# Newly generated dataset output — not bundled

After implementing the generator, create a **new run directory** for every fresh experiment. Keep all sampled designs, simulation artifacts and derived labels together; never append to a different run.

```text
data/
└── generated/<RUN_ID>/
    ├── design_samples.jsonl
    ├── samples/<sample_id>/<attempt_id>/{dc,ac,...}
    ├── normalized/samples.jsonl
    ├── validated/samples.jsonl
    ├── ml/classifier.jsonl
    ├── ml/regressor.jsonl            (10 inputs per compensation variant)
    ├── compensation/{variants,normalized,validated}.jsonl
    ├── run_manifest.json
    └── summary.json
```

There are **zero real simulation records** shipped in this template. JSON fixtures under `examples/` and `validator/examples/` are purely illustrative and must never be included in dataset exports. All real data should be derived from your own new ngspice runs.
