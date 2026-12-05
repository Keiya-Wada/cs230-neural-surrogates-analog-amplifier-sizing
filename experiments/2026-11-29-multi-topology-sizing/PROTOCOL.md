# Multi-topology surrogate: pre-registered protocol (2026-11-29)

Status: **written before any new data or model results exist.** Do not edit sections 2–5 after the first data file is created. Record any deviation in §6 with its date and reason.

Extends the exploratory 16-topology pilot (`experiments/2026-11-27-topology-stock-pilot`). The pilot used one stock sizing per topology (168 points). There, topology-count features helped gain and PM but hurt UGBW and power, and a training-median predictor was competitive. This study asks one question. **Given a circuit's topology and device sizing as input, can a model predict gain, UGBW, PM and power for a topology it never saw in training, and do better than baselines that ignore topology?**

## 1. Fixed setup (inherited from the pilot)
- AnalogGym-Opt `10093e3496ef2c7d06494d91d131b0cc5de6c25b`, its bundled SKY130 TT model, and ngspice. Record the exact version; the pilot used 44.2.
- 1.8 V supply, 0.45 V VCM, 25 °C, the stock DC/AC fixture, and 40 points per decade from 0.1 Hz to 1 GHz.
- Reportability rule as in `run_topology_sweep.py`: UGBW and PM are kept only for one downward unity crossing. Missing metrics are not imputed.
- Repeat every flagged point at 80 points per decade before modeling, as in the pilot.

## 2. Data
- All 16 `amp_*` topologies.
- Per topology: 64 sizings, each sampled log-uniform from 0.5× to 2× the stock value, independently for every variable in the topology's `_vars.spice` except `I_Ib`. Seed = 20261129 + topology index. The stock sizing is added as sizing 0.
- Loads 10, 30 and 100 pF at 1.0× bias. That gives 16 × 65 × 3 = 3,120 simulations.
- Failed or non-reportable points are kept in the raw table and counted in every report.

## 3. Inputs and models (fixed list; nothing is added after results are seen)
Common inputs: log10 load, and log10 bias current.

| ID | Model | Topology input |
|---|---|---|
| M0 | Training median | none |
| M1 | Ridge on conditions | none |
| M2 | Ridge on conditions + the 8 pilot count features | counts |
| M3 | MLP on conditions + counts + sizing summary (per device type: count, mean/min/max log W, log L, log W/L; log total capacitance and resistance) | counts + sizing |
| M4 | Graph neural network on the netlist: devices and nets are nodes, and terminal role is an edge type. Device nodes carry type, log W, log L, multiplier and value. Pooled graph embedding + conditions | full graph + sizing |

Targets: gain (dB), log10 UGBW (Hz), PM (°), and log10 power (µW), with a separate head or fit per target.

Hyperparameter grid, chosen only by the inner folds (§4):
- Ridge: alpha ∈ {0.1, 1, 10, 100}.
- MLP: width ∈ {64, 128}, depth ∈ {2, 3}, weight decay ∈ {1e-4, 1e-3}.
- GNN: layers ∈ {2, 3}, hidden ∈ {64, 128}, weight decay ∈ {1e-4, 1e-3}.
- Neural models: Adam, 300 epochs max, early stopping on the inner validation folds, 3 seeds averaged.

## 4. Evaluation
- **Unseen topology (the headline result):** nested leave-one-topology-out. The outer loop holds out each of the 16 topologies once. Inside the remaining 15, a 5-fold grouped-by-topology inner CV selects hyperparameters. The scaler and model are fit on outer-train only. The held-out topology is never used to select anything.
- **Seen topology, unseen sizing (context only):** within each topology, hold out sizings 49–64 and train on the rest of all topologies.
- **Metric:** MAE per topology, then the macro mean over the 16 topologies. Also report the median topology, the worst topology, and a 95% bootstrap CI over topologies (10,000 resamples).
- **Paired comparison:** per-topology MAE difference against M0 and M1, with a Wilcoxon signed-rank test over the 16 topologies.
- **Success, stated in advance:** a topology-input model (M2–M4) "helps" on a metric if its macro MAE is lower than both M0 and M1, the bootstrap CI of the paired difference excludes 0, and Wilcoxon p < 0.05. Every model and metric is reported whether or not it meets this.

## 5. Budget and stopping
- At most the grid in §3. One pass. No new model families, features or data after outer-fold results are seen. Any follow-up is labeled post hoc in a separate table.
- Stop at the team's freeze. Proposed for Mon Nov 30 6 p.m. PT; not yet agreed.

## 6. Deviations
Each deviation below was recorded before the full sweep ran and before any model was fit.

- **D1 (2026-11-29, before data): sampling is clipped and snapped to the upstream ranges.** Each sampled value is clipped to the per-device `range` in `circuit_configs/<topology>.yaml` and snapped to its `step` (W and L 0.1 µm; M integer). Reason: values outside those ranges are not valid designs in the benchmark.
- **D2 (2026-11-29, after a 2-sizing smoke test and before the full sweep): regression uses only functional amplifiers.** A point is *functional* when the DC output is within ±100 mV of the 0.45 V common mode and the low-frequency gain is at least 20 dB. Reason: some random sizings rail the output (for example −165 dB gain, 1.8 V output), and those values are not amplifier performance. The functional fraction per topology is reported for every point. Predicting functionality is a separate classification diagnostic with the same nested leave-one-topology-out split: M0 is the majority class, M1/M2 are logistic regressions, and M3 and M4 use the same networks with a BCE head.
- **D4 (2026-11-29, before any fit): implementation choices the protocol left open.** Decided while writing `evaluate.py`:
  - In the M3 summary, "W" is total width w×m.
  - M3 and M4 are each one network with four regression heads. The loss is MSE on standardized targets, masked where UGBW/PM are missing.
  - Ridge alpha is chosen per target. Neural hyperparameters are chosen by mean standardized inner MAE over the four targets.
  - The final refit trains for the median best inner epoch (minimum 20).
  - Classification M0 predicts the training base rate rather than a hard majority class, so log loss stays finite. Classification metric: per-topology log loss, macro-averaged, plus accuracy at 0.5.
  - Inputs and targets are standardized on the fitting set only. Optimizer: AdamW, learning rate 1e-3, batch 128, patience 30.
- **D5 (2026-11-29, before any fit; compute): one seed during inner selection.** Inner selection trains one seed per configuration. The final refit averages the three seeds the protocol requires. Reason: 3 seeds × 8 configs × 5 inner folds × 16 outer folds would not finish before the proposed freeze.
- **P1 (2026-11-30 UTC, POST HOC, defined after the M0–M3 unseen-topology results were seen): few-shot adaptation curve.** For each held-out topology t and k ∈ {0, 1, 2, 4, 8, 16}, add the first k random sizings of t (ids 1..k, all three loads) to the outer-train rows. Test on sizings 49–64 of t. That test set is the same for every k and never overlaps the added rows. Models:
  - `pooled_M3`: the M3 network, using that fold's already-selected hyperparameters and epochs (no new selection), 3 seeds.
  - `pooled_M1`: conditions ridge with that fold's selected alpha.
  - `local_ridge`: ridge with alpha 10 on conditions + sizing summary, fit only on t's k sizings. It is the no-transfer reference, and needs k ≥ 2.

  Metric: macro MAE over the 16 topologies. This is exploratory and is reported separately from §4, so it cannot change the pre-registered conclusion.
- **D3 (2026-11-29): simulator built from source.** ngspice 44.2 was built from source, because the Homebrew install was not writable. Build flags: no X, no readline, `-Wno-invalid-specialization`. The tarball MD5 `2f22f83c759afb5c8526fc029fdf891a` matches the SourceForge listing. Rerunning the 168-point pilot reproduces `raw-grid-40.csv` within 1e-6 relative error for every metric, with identical crossing-status counts.
