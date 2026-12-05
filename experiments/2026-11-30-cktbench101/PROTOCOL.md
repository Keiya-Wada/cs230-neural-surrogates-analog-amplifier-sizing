# Many-topology check on Ckt-Bench-101: pre-registered protocol (2026-11-30)

Status: **written after inspecting the data format and label distributions, and before fitting any model.** Do not edit sections 1–5 after the first model result exists. Record deviations in §6 with date and reason.

This is a separate track from the [16-topology SKY130 study](../2026-11-29-multi-topology-sizing/PROTOCOL.md). That study found that topology- and sizing-aware models did not beat topology-blind baselines on held-out topologies, with only 15 training topologies per fold. This study asks: **with thousands of distinct topologies, do topology-aware models predict held-out topologies better than baselines, and how does held-out error change with the number of training topologies?** Its results are not merged with the SKY130 data and say nothing about SKY130 transistor circuits.

## 1. Data (fixed, third party)
- **Source:** Ckt-Bench-101 from the Open Circuit Benchmark (Dong et al., *CktGNN*, ICLR 2023), repository `zehao-dong/CktGNN` at commit `416cd035f79dd8cfcb60ac0a4792b43255adf0b7`, MIT license.
- **Content:** 10,000 op-amp circuits built from behavioral blocks (transconductance stages, resistors, capacitors). The labels were simulated by the authors with Cadence Spectre; we cannot re-simulate them.
- **File checksums (SHA-256):**
  - `ckt_bench_101.pkl`: `5ece25a6…`
  - `perform101.csv`: `3aacb328…`
- **Loading:**
  - The pickle is loaded with a restricted unpickler (`safe_load.py`). It maps the only referenced global, `igraph.Graph`, to a stub and refuses everything else.
  - Row *i* of `perform101.csv` labels item *i* of the upstream train list (*i* < 9000) or test list (*i* − 9000). This mapping is taken from upstream `sgp_regression.py`.
  - The upstream train/test split is not used, because it is not grouped by topology.
- **Topology:** the subgraph-level DAG structure, meaning node types plus directed edges, with device values ignored. Circuits are grouped by a 4-round Weisfeiler–Lehman hash of that DAG. The hash finds 4,541 topologies, each with 2–18 circuits. (WL can merge rare non-isomorphic graphs; that only makes held-out splits stricter.)
- **Targets:** in the benchmark's published units, without conversion.
  - `gain`.
  - `pm`.
  - `log10(bw)`. The 769 circuits with `bw` at the 1e-5 floor are treated as missing for bandwidth only, and their count is reported.
  - FoM is a fixed linear combination of the others and is not modelled.

## 2. Inputs and models (fixed list)
All models use the device-level graph: nodes are devices typed 0–9, each carries one value, and edges are directed. "Value" means log1p of the device value.

| ID | Model | Topology input | Sizing input |
|---|---|---|---|
| M0 | Training median | none | none |
| M1 | Ridge on pooled value statistics (mean, min, max, std over all non-port devices) | none | pooled values |
| M2 | Ridge on device-type counts plus node and edge counts | counts | none |
| M3 | MLP on M2 counts plus per-device-type value mean/min/max | counts | per-type values |
| M4 | GNN on the device graph. Node type one-hot plus value; separate weights for forward and backward edges; mean+max readout | full graph | per-device values |

Hyperparameter grid:
- **Ridge:** alpha ∈ {0.1, 1, 10, 100}, chosen per target.
- **MLP:** width ∈ {64, 128}, depth ∈ {2, 3}, weight decay ∈ {1e-4, 1e-3}.
- **GNN:** layers ∈ {2, 3}, hidden ∈ {64, 128}, weight decay ∈ {1e-4, 1e-3}.
- **Training:** neural models use AdamW with learning rate 1e-3, batch 256, at most 200 epochs, early-stopping patience 20, and masked MSE on standardized targets with one head per target.
- **Selection:** on one inner validation split, holding out 20% of the outer-train topologies, with one seed. Selection uses mean standardized MAE.
- **Final refit:** all outer-train data, 3 seeds averaged, trained for the selected configuration's best epoch (minimum 20).
- **Scaling:** scalers are fit on training rows only.

## 3. Evaluation
- **Unseen topology (headline):** 5-fold GroupKFold by topology hash with a fixed seed. Every topology is tested exactly once, by a model that never saw it.
- **Metric:** MAE per test topology over its circuits, then the mean over all test topologies. Also report the 95% bootstrap CI over topologies (10,000 resamples).
- **Paired comparison:** per-topology MAE difference of M2–M4 against M0 and against M1, with a bootstrap CI and a Wilcoxon signed-rank test over topologies.
- **Success, stated in advance:** a model helps on a target if its mean is below both M0 and M1, both paired CIs exclude 0, and both Wilcoxon p < 0.05.
- **Learning curve (pre-registered, secondary):**
  - For each outer fold, train on N ∈ {15, 60, 240, 960, all} randomly drawn outer-train topologies (all their circuits), with 3 draws for N < all.
  - Fit M0, M1, M3 and M4. M3 and M4 reuse that fold's full-data selected hyperparameters (no reselection).
  - Test on the fold's full test set.
  - Report the mean MAE over folds and draws against N. N = 15 matches the training-topology count per fold in the SKY130 study.
- **Seen topology (context):** for each topology, hold out its last circuit and train on everything else.

## 4. Budget and stopping
One pass over §2–§3. No new models, features or targets after results are seen; any follow-up is labelled post hoc.

## 5. What this can and cannot show
- **Can show:** whether, on one simulated behavioral-level benchmark, held-out-topology error falls as training topologies grow from 15 to thousands, and whether graph or count inputs beat topology-blind baselines at that scale.
- **Cannot show:** anything about SKY130 transistor circuits, hardware, or PVT conditions. Labels are the benchmark authors' simulations, in their normalized units.

## 6. Deviations
- **D1 (2026-11-30, before any fit): device values are grid indices.** Device values in the graph are integers 1–101 indexing a value grid, not physical values; ports carry a constant 102. "Value" therefore means index/101 rather than log1p(value). Device types present are 0–5 plus ports 8 (input) and 9 (output).
- **D2 (2026-11-30, before any fit): learning-curve training length.** "Reuse the fold's selected hyperparameters" is taken to include training length measured in optimizer steps. Each learning-curve fit runs the same number of AdamW steps as that fold's full-data refit: selected epochs × full-data batches per epoch. A fit on N = 15 topologies is therefore not stopped after a handful of steps. M1 reuses the fold's selected ridge alpha per target.

