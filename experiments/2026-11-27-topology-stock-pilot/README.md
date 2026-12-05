# CS230 multi-topology pilot
Exploratory circuit-input evaluation, separate from the existing fixed-topology NMCNR classifier/regressor and draft PR #7 results. This is not a signoff, a broad circuit specification pass, or evidence that the NMCNR model generalizes. The source circuit licenses and PDK terms apply; this bundle contains our harness and result tables, not upstream circuit files, model cards, or private project assets.

## Simulator run
- Upstream: AnalogGym-Opt, commit `10093e3496ef2c7d06494d91d131b0cc5de6c25b`, see https://github.com/Computing-Intelligent-Decision-Team/AnalogGym-Opt .
- Simulator: ngspice 44.2; PDK: upstream bundled SKY130 model at TT. Each case uses a fresh scratch deck.
- The stock amplifier DC/AC fixture and nominal sizing are preserved. Only load and bias change. Fixed 1.8 V, 0.45 V input common-mode, 25 °C. Sweep 10, 30, 100 pF plus native load (deduplicated), with 0.75×, 1× and 1.25× nominal bias. The 0.45 V fixture differs from the prior CS230 0.30 V recipe.
- Read nominal DC output and supply current from the stock DC test instance. Supply power is minus 1.8 V times the measured current; it is this fixture's supply measurement, not necessarily whole-system power. The open-loop estimate is the sign-corrected small-signal output for a 1 V negative-input stimulus with DC feedback preserved through the stock fixture. Sweep 0.1 Hz to 1 GHz at 40 points per decade. Record gain at the first point. Report UGBW and phase margin only for one downward unity crossing with expected low-frequency polarity; use interpolation on log frequency and unwrapped phase. A missing metric is not zero. Solver success does not establish device-region validity or performance/specification pass. No extra design or PDK parameters were tuned.
- `results.csv` is one row per independent operating point/load. `input-manifest.csv` pins the stock bench and sizing-variable files by SHA-256.

## Exploratory cross-topology model
- Common 10/30/100 pF rows only; train on every topology except one and test on the excluded topology. Grouping and fitting the scaler on the train fold prevent the held-out circuit's data from leaking into training.
- Compare the training median, fixed ridge with load and absolute bias, and the same ridge with eight static primitive/connectivity-count features computed from the amplifier subcircuit. No per-fold hyperparameter tuning; ridge penalty is 10 after training-fold standardization. Device entries are counted, not total transistor fingers or circuit stage types. UGBW and supply power use log10 units. UGBW and PM are compared only on rows with a valid single crossing, not imputed on excluded rows.
- Error is mean absolute error within a topology, then averaged equally across test topologies. This is a small exploratory dataset (one shipped sizing per topology, bias and load sweeps only); AnalogGym amplifier families overlap, and this does not test absence of schematic-family overlap. These are simulator measurements and a separate diagnostic model, not training data or results for the original CS230 MLP.

## Reproduce
```sh
git clone https://github.com/Computing-Intelligent-Decision-Team/AnalogGym-Opt.git upstream
git -C upstream checkout 10093e3496ef2c7d06494d91d131b0cc5de6c25b
python run_topology_sweep.py --upstream upstream --ngspice "$(command -v ngspice)" --out new-run
python topology_holdout.py --upstream upstream --results new-run/results.csv --out new-results
python make_figures.py new-run/results.csv figures
```
Requires Python 3.10+ and ngspice; NumPy/scikit-learn for the holdout and Matplotlib for figures. The report PDF and editable LaTeX draft are for team review, not submission.

## Observed results
- 16 amplifier topologies, 168 unique primary DC/AC points, 168 solver completions with finite traces. 155 had reportable UGBW and PM. Twelve had multiple unity crossings; one AZ point had an unwrapped PM outside the reporting range. All 13 determinations persisted when separately re-run at 80 points/decade. The raw angle remains in the audit, and is excluded from modeling with the other suspect measurements.
- The independent stock smoke suite checked 42 shipped testbenches across 25 circuit instances (16 amplifiers, one LDO, two voltage references, six temperature sensors). 41 exited successfully at the 35-second cap. The AZC transient timed out at 35 seconds, then finished when rechecked with a 120-second cap. This is a process/fixture exercise, not validation of all stock measurements.
- Held-out topology MAE, conditions-only ridge → topology-count ridge: gain 17.90 → 13.46 dB; PM 16.53 → 14.41 degrees; UGBW log10-Hz 0.359 → 0.498; power log10-µW 0.211 → 0.305. Missing metrics excluded consistently for all models. All 16 groups contributed; points 144 for gain/power and 131 for UGBW/PM. No model selection on test or comparison with the existing NMCNR MLP.

## Repeat the high-density checks
```sh
python run_topology_sweep.py --upstream upstream --ngspice "$(command -v ngspice)" --out dense-run --points-per-decade 80 --repeat-flagged new-run/results.csv
python finalize_audit.py new-run/results.csv dense-run/results.csv results-audited.csv
```
`dense-check.csv` contains the 13 repeats; `raw-grid-40.csv` records raw primary outputs before flagging; `results.csv` is the guarded table used for the report.
