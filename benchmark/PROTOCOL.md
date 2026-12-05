# Benchmarking and Evaluation of a Neural Network-Based Inverse Gradient System for Analog Circuit Design

**Status (2026-12-02 UTC):** proposal, revised with the project's decisions of 2026-12-02.
- **Execution v1:** Experiments I and II are pre-registered in §10, with the choices made for the open items of §9. Experiment III is not run.
- **Results:** Experiment I task T1 and Experiment II are complete ([results](results/2026-12-02-exp1-exp2-v1/README.md)). T2, T3 and T5 were interrupted.
- **Proposed items:** items marked *proposed* were not decided (§9); v1 uses them as §10 lists.
- **Experiment II, for now:** the UGBW–Power frontier only (2026-12-02; [§4.2](#42-methodology)).
- **How to use this folder:** [README](README.md).

## 1. Background and Motivation

We have developed a neural network-based analog circuit design system that combines feasibility classification, performance prediction, and inverse gradient optimization.

Unlike conventional simulation-driven optimization, our system learns a differentiable representation of circuit performance from pre-generated SPICE simulation data. Given target specifications, it directly optimizes circuit parameters through backpropagation without requiring SPICE simulations at every optimization step.

Now that the inverse gradient system is functional, the next stage is to evaluate its practical effectiveness, simulation efficiency, and ability to discover superior circuit designs across multiple engineering trade-offs, including gain, bandwidth, power consumption, and device area.

We propose three complementary experiments:

- Comparison with Bayesian Optimization.
- Pareto frontier improvement over the original dataset.
- Comparison with LLM-driven circuit design.

## 2. Research Objectives

The proposed experiments aim to answer three research questions:

**RQ1 — Optimization Efficiency**

Can our inverse gradient system achieve the same circuit specifications with fewer online SPICE simulations than Bayesian Optimization? After how many design requests is the offline simulation cost of its training data paid back (§3.3)?

**RQ2 — Design Discovery**

Can the learned neural network discover circuit designs that outperform the original dataset and extend its empirical Pareto frontiers across gain, bandwidth, power, and area?

*For now (2026-12-02):* the UGBW–Power frontier only ([§4.2](#42-methodology)).

**RQ3 — Knowledge-Driven Design**

Can our data-driven inverse gradient system achieve higher simulation sample efficiency than an LLM agent equipped with analog circuit design knowledge and SPICE simulation tools?

## 3. Experiment I: Comparison with Bayesian Optimization

### 3.1 Motivation

Bayesian Optimization (BO) is an established approach to analog circuit sizing. It constructs a probabilistic surrogate model from previously evaluated designs and uses an acquisition function to select promising candidates for subsequent simulations.

While BO continuously interacts with SPICE during optimization, our system performs optimization primarily within a pre-trained differentiable neural network.

This experiment investigates the difference in simulation sample efficiency between these two optimization approaches.

### 3.2 Methodology

**Baseline: Bayesian Optimization + SPICE**

Implement a constrained Bayesian Optimization framework using BoTorch and GPyTorch. Two variants will be run (2026-12-02):

- **Dataset-initialized BO (main baseline):**
  - The surrogate models start from the stored train + val simulations that the network was trained and selected on, so both methods have the same historical data.
  - An exact Gaussian Process on all 14,391 acceptable variants, plus the rejected ones for the constraint models, may be too costly. A subset or a sparse GP is acceptable if the choice is recorded.
- **Cold-start BO:** no stored data, as a conventional optimization baseline.

The optimization process will:

1. Generate an initial set of circuit parameters.
2. Evaluate the designs using ngspice.
3. Construct Gaussian Process surrogate models.
4. Select new candidates using a constraint-aware acquisition function.
5. Evaluate the candidates with SPICE and update the surrogate models.
6. Repeat until the target specifications are satisfied or the simulation budget is exhausted.

**Proposed Method: Neural Network + Inverse Gradient**

The existing system will:

1. Receive the same target specifications.
2. Optimize circuit parameters through the pre-trained neural network.
3. Incorporate analytical area objectives and constraints where applicable.
4. Generate and rank candidate designs.
5. Verify the candidates using ngspice.
6. Continue candidate generation and verification if necessary, with the models fixed (below).

**The models stay fixed (2026-12-02).** The OP classifier, the AC classifier and the regressor are frozen for the whole benchmark. Online simulation results are never used to retrain or fine-tune them.

- *Proposed rule for step 6:*
  - Verify the ranked candidates one at a time, and stop at the first pass.
  - When a round's candidates are used up, run the optimizer again with new seeds, excluding the designs already simulated.
  - Repeat until success or until the budget is spent.
- *Proposed, for T1:* the system ranks its candidates with a feasibility objective instead of minimum power. With minimum power, its delivered power cannot be compared with methods that stop at the first passing design ([exam record](sources/agent-exam-dev30-iso.md), "The power numbers are not comparable").

Both methods will operate within the same circuit topology, parameter bounds, operating conditions, area estimation model, and performance constraints.

### 3.3 Evaluation

The primary metric is the number of simulation runs (§6.5) required to obtain the first fully verified design satisfying all target specifications.

Secondary metrics include:

- Success rate under a fixed simulation budget.
- Best achievable objective value under a fixed simulation budget.
- Final circuit performance and estimated device area.
- Wall-clock optimization time.
- Computational cost.
- Offline data generation and training cost.

**Amortized cost (2026-12-02).**
- **Offline runs:** the frozen regressor was trained on a pool of 12,800 designs. Over all its splits that pool took 12,800 DC runs and 34,586 AC runs, 47,386 runs in total, not counting earlier or exploratory runs.
- **Reported:** the cumulative cost, offline plus online, against the number of requests served.
- **Example (Python), with the system at 2 runs per request:**

  | BO runs per request | System's total is lower after |
  | ---: | ---: |
  | 300 | 159 requests |
  | 100 | 484 requests |
  | 30 | 1,692 requests |

**Why the simulation count matters here.**
- **Cost on this testbench:** one ngspice run takes about 1 s (582 s of process time for 600 runs; [inverse-design evidence](../code/inverse_design/README.md#evidence-2026-11-30)). The offline dataset is therefore about 13 CPU-hours (Python).
- **Why counts are still the primary metric:** they carry over to settings where one simulation costs far more, such as PVT corners, transient analysis or post-layout runs.
- **Also reported:** wall-clock time.

**Reference points, not optimizers.**
- *Dataset lookup:* every request records its lookup hardness ε (§6.3). A request with ε ≤ 0 is solved by retrieving a stored design and confirming it with one DC and one AC run.
- *Random search is not run* (2026-12-02). The system outperforms it by a wide margin: on the development requests, random search's expected cost was a median of 43 runs, against 2 for the system ([exam record](sources/agent-exam-dev30-iso.md)).

### 3.4 Hypothesis

The inverse gradient system is expected to require fewer online SPICE evaluations because most optimization iterations occur within the neural network rather than the simulator.

## 4. Experiment II: Pareto Frontier Improvement — Neural Network vs. Original Dataset

### 4.1 Motivation

An important question is whether the neural network simply reproduces existing designs or learns a sufficiently useful representation of circuit behavior to discover superior designs.

Analog circuit design involves multiple competing objectives. Increasing transistor dimensions may improve certain electrical characteristics while increasing device area and parasitic capacitance. Increasing bias current may improve bandwidth while increasing power consumption.

Instead of evaluating the system only through prediction accuracy, we will investigate whether inverse gradient optimization can improve the empirical Pareto frontiers established by the original simulation dataset.

### 4.2 Methodology

First, identify feasible circuit designs in the original dataset using consistent operating-point, measurement, stability, and performance constraints.

*Proposed:* the original dataset is the 14,391 acceptable train + val variants inside the design box: regression-eligible and accepted by AC rule rev1. These are the data the models were fit and selected on. The test split is not read ([analysis](analysis/2026-12-02-request-hardness/README.md)).

Calculate the estimated device area for each design using a consistent analytical area model (§6.4).

Construct empirical Pareto frontiers for selected performance trade-offs:

| Pareto Frontier | Objective 1 | Objective 2 | Status |
|---|---|---|---|
| Bandwidth–Power | Maximize UGBW | Minimize power | **In scope** |
| Gain–Power | Maximize DC gain | Minimize power | Deferred |
| Bandwidth–Area | Maximize UGBW | Minimize area | Deferred |
| Power–Area | Minimize power | Minimize area | Deferred |

**Scope for now (2026-12-02):** "UGBW-Power is the most interesting one. Please skip the rest for now."
- Experiment II covers the Bandwidth–Power (UGBW–Power) frontier only.
- The other three frontiers are deferred, not discarded.
- How the UGBW–Power front is generated is not decided yet (§9).

For each frontier, the remaining performance metrics will be constrained to acceptable ranges. Phase margin will be treated as a stability constraint rather than an independent maximization objective.

**Power and Ibias.**
- In the stored data, power is a linear function of Ibias (37.07 µW/µA, R² 0.99999), with a floor of 55.80 µW at the 1.5 µA bound ([analysis](analysis/2026-12-02-request-hardness/README.md)).
- So the power axis of the UGBW–Power frontier is in effect an Ibias axis.
- For Power–Area (deferred), both objectives are analytic functions of the inputs; the network would supply only the electrical constraints.

Next, apply inverse gradient optimization across a range of objective weights and performance constraints to generate new candidate designs.

Both weighted-objective optimization and constraint-based objective sweeps may be used to explore different regions of the Pareto frontier.

All generated candidates will be independently evaluated using ngspice. Only SPICE-verified designs satisfying the applicable constraints will be included in the resulting Pareto frontier.

The original dataset will remain fixed throughout the experiment. Generated designs must represent new parameter combinations within the permitted design space.

**Trade-offs, not knobs at a bound (2026-12-02).**
- **Principle:** a test whose answer is to push an input to its bound involves no trade-off and should be avoided.
- **Recorded:** for every reported frontier design, which inputs sit at a bound.
- **Reference:** 92% of the SPICE-passing designs of the system's frontier run have at least one input at a bound, 62% at the Ibias floor under a min-power objective. That compares with 19.5% of all stored acceptable variants and 35.6% of the stored front (same source).

### 4.3 Evaluation

Compare the original dataset frontier against the combined frontier of the original dataset and newly generated designs.

Evaluation metrics include:

- Improvement in Pareto hypervolume using consistent objective scaling and fixed reference points.
- Number of unique generated designs that extend the original Pareto frontier.
- Maximum achievable gain or bandwidth under fixed power and area constraints.
- Minimum achievable power or area under fixed electrical performance constraints.
- Percentage improvement over the best dataset design for selected objectives.
- SPICE verification success rate.
- Number of additional SPICE evaluations required to obtain frontier improvements.
- Share of frontier designs with an input at a bound, per input.

For example, we will investigate whether the system can generate a circuit with lower power consumption and smaller estimated device area than existing dataset designs while maintaining equivalent gain, bandwidth, and stability requirements.

### 4.4 Hypothesis

The neural network learns a continuous approximation of the circuit performance landscape, enabling inverse gradient optimization to discover high-performance designs that are absent from the original discrete dataset.

Successful frontier improvement would demonstrate the practical value of learned circuit modeling beyond dataset retrieval, without necessarily implying global optimality.

## 5. Experiment III: Comparison with LLM-Driven Circuit Design

### 5.1 Motivation

Traditional analog circuit design relies on engineering knowledge, analytical reasoning, and iterative SPICE simulations.

Conducting extensive human-based design experiments is time-consuming and difficult to reproduce. We therefore propose a knowledge-guided LLM agent that emulates the iterative workflow of an analog circuit designer.

This experiment compares knowledge-driven design with learned differentiable optimization.

### 5.2 LLM Agent Architecture

The LLM agent will be provided with:

**Circuit information**

- Circuit schematic and netlist.
- Transistor functions and circuit topology.
- Design parameter definitions and bounds.
- Target specifications and operating conditions.
- Analytical device area estimation model.

**Analog circuit design skills**

- MOSFET sizing and biasing.
- gm/ID methodology.
- Small-signal analysis.
- Gain and bandwidth optimization.
- Pole-zero analysis.
- Frequency compensation and stability analysis.
- Power optimization.
- Device area optimization and performance trade-offs.

**SPICE simulation tools**

- Modify circuit parameters.
- Run DC operating-point simulations.
- Run AC simulations.
- Retrieve transistor operating-point information.
- Evaluate gain, bandwidth, phase margin, and power.
- Perform targeted parameter sweeps.
- Access previous simulation results.

An analytical area calculation tool will also be provided without requiring additional SPICE simulations.

### 5.3 Design Workflow

The LLM agent will iteratively:

1. Analyze the circuit topology and target specifications.
2. Propose an initial design or parameter modification.
3. Execute SPICE simulations.
4. Analyze the simulation results and estimated device area.
5. Identify performance bottlenecks and engineering trade-offs.
6. Apply circuit design knowledge to propose further modifications.
7. Repeat until the specifications are satisfied or the simulation budget is exhausted.

The agent will not have access to our trained neural network, inverse gradient optimizer, or other automatic global optimization algorithms.

**No memory between runs (2026-12-02).** The agent must not reuse circuits it designed earlier. Each request, and each repeat of a request, starts from a fresh agent:
- it sees only its own ticket and its own work folder;
- it has no access to other tickets, earlier transcripts, the datasets, the models or other project files;
- its harness loads no project instruction or memory files, such as CLAUDE.md, AGENTS.md or an auto-memory index, that could carry earlier designs.

Transcripts are audited for breaches.
- **Already in place:** the isolated exam `dev30-iso` of `circuit_design_workflow` enforces the first two rules by rule and audit.
- **Still to check:** its record does not say what the harness loaded into each agent's context. This must be checked before the exam is reused ([exam record](sources/agent-exam-dev30-iso.md)).

The LLM model version, circuit skills, tool configuration, and interaction history will be recorded to support reproducibility.

### 5.4 Evaluation

The primary comparison metric is simulation sample efficiency.

Additional evaluation metrics include:

- Success rate under a fixed simulation budget.
- Number of design iterations.
- Best achievable objective value under a fixed simulation budget.
- Final circuit performance and estimated device area.
- Wall-clock design time.
- LLM token consumption and API cost.

**Budget from a token estimate (2026-12-02).**
- **Pilot first:** before the LLM budget is fixed, a pilot on a few hard requests measures tokens and cost per simulation run.
- **Likely limits:** the 100- and 300-run checkpoints; 1,000 runs only if the pilot cost allows.
- **Reference from `dev30-iso`:** a median of 53.6k tokens per request (1.67 M for all 30) at a median of 4 runs. The two hardest requests took 83k and 103k tokens ([exam record](sources/agent-exam-dev30-iso.md)).
- **Authorization:** API spending, and sending the circuit to an external service, need explicit authorization.

The LLM agent is treated as a knowledge-driven computational design baseline rather than a validated substitute for a human expert.

### 5.5 Hypothesis

Although an LLM agent can leverage circuit knowledge and interpret simulation feedback, it may require more SPICE evaluations to optimize continuous numerical parameters than a neural network-based inverse gradient system.

## 6. Unified Experimental Framework

All three experiments will use the existing amplifier topology, SKY130 device models, ngspice simulation environment, and consistent design validation policies.

The final design parameter space will match the current inverse gradient system.

**Scope.**
- **System:** the [`code/inverse_design`](../code/inverse_design/README.md) chain of frozen models: OP classifier, then AC classifier rev1, then regressor model B.
  - It is not the earlier six-input Practical V1 model (not included), whose domain is a fixed 3 µA bias at 27 °C and 0.4 V common mode.
- **Circuit and conditions:** AnalogGym `Leung_NMCNR_Pin_3`, SKY130 tt, 25 °C, VDD 1.8 V, VCM 0.30 V and CL 10 pF. The AC sweep runs from 0.1 Hz to 1 GHz at 40 points per decade.
- **Design space:** the ten inputs in the effective box of [`design_test_v1.json`](../code/inverse_design/configs/design_test_v1.json), on the generator's grids:
  - W 0.42–8 µm and L 0.18–8 µm;
  - Ibias 1.5–6 µA;
  - C0 2.5–10 pF and C1 1.5–6 pF;
  - R0 1–46.711 kΩ.
- **Acceptance:** the [design test's checks](../code/inverse_design/README.md#how-the-design-test-works), in this order:
  1. a usable simulation result;
  2. OP policy 2.2.0;
  3. exactly one 0 dB crossing;
  4. trusted measurements;
  5. AC rule rev1;
  6. the request's specifications.

### 6.1 Design Objectives and Constraints

The framework will consider five primary circuit characteristics, plus the gain margin as a constraint:

| Characteristic | Preferred Direction | Role |
|---|---|---|
| DC gain | Higher | Objective or constraint |
| Unity-gain bandwidth | Higher | Objective or constraint |
| Power consumption | Lower | Constraint; frontier objective in Experiment II |
| Estimated device area | Lower | Objective or constraint |
| Phase margin | Sufficient for stability | Constraint |
| Gain margin | At least 12 dB (AC rule rev1) | Constraint |

Operating-point validity, measurement validity, and the applicable stability criteria will be mandatory for every design task.

### 6.2 Design Tasks

Four design scenarios will be established before benchmarking. T4 was discarded on 2026-12-02.

| Task | Design Scenario | Primary Objective |
|---|---|---|
| T1 | General-purpose amplifier | Satisfy all specifications |
| T2 | High-gain amplifier | Maximize DC gain |
| T3 | High-speed amplifier | Maximize UGBW |
| ~~T4~~ | ~~Low-power amplifier~~ | Discarded (2026-12-02): power is a linear function of Ibias, so minimizing it pushes Ibias to its bound (§4.2) |
| T5 | Compact amplifier | Minimize estimated device area |

**T1 — General-Purpose Design**

T1 is formulated as a feasibility problem rather than a weighted multi-objective optimization problem.

The objective is to find any circuit satisfying all predefined specifications using as few SPICE evaluations as possible.

The specifications will include:

- Minimum DC gain.
- Minimum unity-gain bandwidth.
- Minimum phase margin.
- Maximum power consumption.
- Maximum estimated device area.
- Valid operating-point and stability conditions.

No additional performance improvement is required after all specifications are satisfied.

**T2, T3 and T5 — Objective-Oriented Design**

Each task prioritizes one engineering objective while maintaining acceptable values for all remaining characteristics.

For sample efficiency evaluation, each objective will be associated with a predefined target threshold. For example, the high-gain task will terminate successfully when a specified gain target is achieved while satisfying all other constraints.

For optimization quality evaluation, each method may additionally continue searching until the fixed simulation budget is exhausted.

This allows both sample efficiency and ultimate optimization performance to be compared.

*Proposed:* each objective task takes its constraints and its target threshold from a T1 request of §6.3. The objective's own specification becomes the target, and the other specifications stay as constraints.

### 6.3 Task Difficulty and Request Sets

Target specifications will be calibrated using the existing training and development dataset rather than arbitrarily chosen.

**Why the first draft's levels are dropped.** The first draft graded difficulty by the fraction of the dataset that meets all specifications: Easy 10–20%, Medium 1–5% and Hard 0.1–0.5%.
- Every such request is met by stored designs, so a plain lookup solves it. Even 0.1% of the 11,898 acceptable train variants is about 12 designs.
- Difficulty is therefore measured by how far a request lies beyond the stored data.

**Lookup hardness ε.**
- **Definition:** the smallest common relative relaxation of linear gain, UGBW, power and area at which a stored acceptable variant meets the request. PM is a hard constraint at min(PM, 75°).
- **Reading:** ε ≤ 0 means a lookup solves the request ([definition and results](analysis/2026-12-02-request-hardness/README.md)).

**Existing request sets:**

| Set | File | Built from | ε vs train (median) | Solved by train-only lookup | System result |
|---|---|---|---|---|---|
| development | [`development.json`](../code/inverse_design/specs/development.json) | relaxed validation designs | −46.1% | 30 of 30 | 30 of 30 solved; the first candidate passed for 29 ([design test](../code/inverse_design/README.md#evidence-2026-11-30)) |
| frontier | [`frontier.json`](requests/frontier.json) | the best validation designs, with no slack | +1.4% | 9 of 30 | 30 of 30 solved; 278 of 290 candidates passed ([frontier run](sources/exp2-frontier-v1-area5000-ns256.md)) |

- **Role:** both stay development sets, for tuning and checks; neither is a benchmark set.
- **Area:** the frontier run used the `circuit_design_workflow` code with a 5,000 µm² area budget (fixed devices included). The cs230 port has no area model yet (§6.4).

**Hard request set (proposed, not agreed).** This makes precise the idea of spec-improved versions of the hardest stored designs:

1. **Anchors:** the 267 variants on the 5-objective front of the stored train + val data (gain, UGBW, min(PM, 75°), power, area).
2. **Joint tightening:** for a tier target ε\*, improve all of an anchor's specifications together:
   - gain + 20 log10(1 + ε\*) dB;
   - UGBW × (1 + ε\*);
   - power ÷ (1 + ε\*);
   - area ÷ (1 + ε\*);
   - PM stays at the anchor's min(PM, 75°).

   Tightening one axis alone would let a method win by turning one knob.
3. **Power floor:** no request asks for less than 56.0 µW, because 55.80 µW at Ibias = 1.5 µA is the minimum inside the box. Where this clips a power target, ε is recomputed.
4. **Trade-off screen (requirement):** every specification must be active. Dropping any one specification must lower the request's ε by at least 5 percentage points; otherwise the request is dropped.
5. **Tiers:**
   - **Sizes:** measured ε of 10%, 20%, 30% and 40%, with ten requests per tier spread over the front. If fewer than ten pass a tier, the shortfall is reported.
   - **Spacing:** no two requests within 0.5 dB, 5%, 2°, 5% and 5% of each other.
   - **Why this range:** SPICE-verified designs from the system's frontier run reach ε of about 45% (p90), so solutions are known to exist in it. Those designs are not used to place requests.
6. **Freeze:**
   - The generating script, the request file and its SHA-256 are committed before any method runs on it.
   - The hard set is never used for tuning: BO settings and LLM prompts are tuned on the development set only.
   - The test split is not read.
7. **Feasibility:** not guaranteed for ε > 0. Results are reported per tier, and a request that no method solves is reported as unresolved.
8. **Format:** the four existing specification fields, plus `max_area_um2`, the request's measured ε and its anchor id.

The final tier values will be selected using pilot experiments to ensure that the tasks are physically meaningful and sufficiently challenging.

All target specifications will be frozen before formal benchmarking.

### 6.4 Analytical Area Estimation

Unlike electrical performance metrics, device area can be calculated directly from circuit design parameters.

**Area proxy (2026-12-02: capacitors included, fixed devices excluded).** This is the `circuit_design_workflow` area model (`circuit_design/area_model.py`, with its coefficients in `configs/specs/design_constraints.json`), without its 256 fixed W = L = 1 µm transistors (409.6 µm²):

A [µm²] = 8 W1(L1 + 0.6) + 4 W2(L2 + 0.6) + 4 W3(L3 + 0.6) + 500 (C0 + C1) + 0.001587 R0

- **Units:** W and L in µm, C in pF, R in Ω.
- **Transistors:**
  - The counts 8, 4 and 4 are the parallel devices that each pair of sizes sets: xm8 and xm9 with m = 4 each, xm10 with m = 4, and xm23 with m = 4.
  - 0.6 µm is that model's per-device overhead.
- **Passives:**
  - Capacitors: single-layer MIM at 2 fF/µm², which is 500 µm² per pF.
  - R0: P+ poly at 300 Ω/sq and 0.69 µm width.
  - These coefficients come from that model, which cites the [SKY130 device details](https://skywater-pdk.readthedocs.io/en/main/rules/device-details.html). They were not re-checked here.
- **Ranges in the box (Python):**
  - transistors at most 1,100.8 µm²;
  - capacitors 2,000–8,000 µm²;
  - R0 at most 74 µm².
- **Share:** in the stored data, the capacitors are a median 93.5% of each variant's area ([analysis](analysis/2026-12-02-request-hardness/README.md)).
- **Not counted:** the 10 pF load is external.
- **Open:** the R0 term is kept from that model; it was not decided (§9).

The resulting area model can be incorporated directly into inverse gradient optimization as a differentiable analytical objective or constraint, without requiring additional neural network training. The cs230 port of the system does not include it yet ([inverse-design README](../code/inverse_design/README.md#limitations)); porting it is a prerequisite for running this benchmark.

The same area model will be used by Bayesian Optimization, the LLM agent, and the original dataset analysis.

Unless actual physical layouts are generated, the reported area metric will be explicitly described as estimated device area or an area proxy rather than verified silicon layout area.

### 6.5 Simulation Sample Efficiency

For Experiments I and III, the primary metric will be:

**SPICE Evaluations to Success = Number of simulation runs required to reach a verified target design.**

**What counts (2026-12-02): one evaluation is one simulation run, and every point counts.**
- **Runs:** each ngspice run is one evaluation. A DC run and an AC run count one each, so a new sizing costs 2.
- **Sweeps:** a parameter sweep counts one evaluation per swept point. The frequency points of one AC analysis belong to one run.
- **DC reuse:** a change of C0, C1 or R0 alone reuses the DC run of the same sizing and bias. This holds for every method, as in the design test and in `dev30-iso` ([design test](../code/inverse_design/README.md#how-the-design-test-works), [exam record](sources/agent-exam-dev30-iso.md)).
- **Cache (*proposed*):** an exact repeat served from a cache runs no simulation and costs nothing, as in `dev30-iso`.
- **The system's verification:** the system is charged for every candidate it simulates.
  - The primary metric uses sequential verification in rank order.
  - Verifying all ten candidates at once is reported separately. On the development requests the two policies give a median of 2 and 20 runs (same exam record).

A lower required simulation count indicates greater sample efficiency.

The relative improvement of our system will be calculated as:

**Sample Efficiency Improvement = Baseline simulation count / Proposed system simulation count**

This ratio will only be reported when both methods successfully complete the corresponding task and the denominator is nonzero. Because it conditions on success, it is always shown next to the success-rate curves, with the number of requests it covers.

All attempted design evaluations will be counted, including invalid designs, failed simulations, initialization samples, parameter sweeps, and final verification.

DC and AC simulation counts will also be recorded separately to account for differences in simulation workflows.

For unsuccessful runs, the exhausted simulation budget and failure status will be explicitly recorded.

The main comparison will use success-rate curves as a function of cumulative SPICE evaluations, ensuring that unsuccessful runs are not excluded from the evaluation.

Offline dataset generation and model training costs will be reported separately from online optimization costs.

### 6.6 Experimental Fairness

- Identical circuit topology and parameter bounds.
- Identical target specifications and objective definitions.
- Identical SPICE environment and validation criteria.
- Identical analytical area estimation models.
- Identical online simulation budgets.
- Multiple independent runs for each optimization method.
- Separate reporting of offline and online computational costs.
- Explicit disclosure of each method's access to historical simulation data.
- Explicit reporting of failed optimization runs.
- Final electrical performance determined exclusively through SPICE verification.
- Frozen models for the inverse-design system; no retraining on online results.
- No memory between LLM-agent runs (§5.3).
- Tuning on the development set only; the hard request set is frozen before any method runs on it.

The initial experimental budget is proposed to be up to 1,000 simulation runs per task, with intermediate comparisons at 100 and 300 runs. A smaller pilot experiment will determine the appropriate final budget. The LLM agent's budget is set from the token pilot (§5.4).

## 7. Expected Results and Deliverables

The proposed evaluation will produce:

1. Simulation sample efficiency comparisons between Bayesian Optimization, LLM-driven design, and inverse gradient optimization.
2. Success-rate curves as a function of simulation runs across design tasks and lookup-hardness tiers.
3. Pareto frontier comparisons between the original dataset and newly generated circuit designs.
4. Analysis of the bandwidth–power trade-off. The gain–power, bandwidth–area and power–area trade-offs are deferred (§4.2).
5. Detailed comparisons of final SPICE-verified electrical performance and estimated device area.
6. Analysis of offline training costs and amortized design efficiency across multiple design tasks.

Together, these experiments will determine whether a differentiable, feasibility-aware neural network can reduce the cost of analog circuit design while discovering high-performance solutions beyond the original simulation dataset.

## 8. Evidence Already Available

These results come from development use. They are not benchmark results.

- **LLM agents vs the system, development requests** (`dev30-iso`, 2026-11-30):
  - Both solved 30 of 30.
  - Runs to the first passing design: a median of 4 for the agents, and 2 for the system with sequential verification (20 when all ten candidates are verified).
  - The agents used a median of 53.6k tokens per request ([exam record](sources/agent-exam-dev30-iso.md)).
  - A lookup solves these requests (§6.3), so the comparison says little about design ability.
- **The system on the frontier requests** (2026-11-30):
  - 30 of 30 solved, and 278 of 290 candidates passed ngspice ([frontier run](sources/exp2-frontier-v1-area5000-ns256.md)).
  - 277 of the 278 passes lie beyond every stored train + val variant, at a median ε of 32.3% ([analysis](analysis/2026-12-02-request-hardness/README.md)).
  - This is early evidence for RQ2; those requests were not frozen for a benchmark.
- **The dataset:** power is a linear function of Ibias (§4.2), and capacitors make up most of the area (§6.4).

## 9. Open Decisions

1. The hard request construction of §6.3: the tiers, the 5-point screen, the spacing rule and ten requests per tier.
2. The system's online loop and its T1 ranking objective (§3.2).
3. Whether exact repeats served from a cache are free (§6.5).
4. Whether R0 counts in the area (§6.4).
5. ~~Whether to keep the Power–Area frontier~~: deferred, with every frontier except UGBW–Power (2026-12-02; §4.2).
6. Whether the test split may be read, for example to include its designs in the reference frontier of Experiment II. It has not been read so far.
7. Porting the area model into `code/inverse_design` before any run (§6.4).
8. The number of independent runs per method and task, and how confidence intervals are computed.
9. Authorization for the BO simulation runs and for LLM API spending.
10. How the UGBW–Power front is generated (§4.2): the sweep, the limits on gain, PM and area, the number of candidates verified, the simulation budget and the hypervolume reference point.

## 10. Execution v1 (2026-12-02)

Experiments I and II were approved to run on 2026-12-02. For this execution the items of §9 are settled as below. These choices were committed before any method ran on the hard request set.

| §9 item | v1 choice | Where |
| --- | --- | --- |
| 1. Hard request construction | As §6.3. 23 requests passed the trade-off screen (4, 6, 5 and 8 per tier), from 10 anchor variants; the shortfall is reported and the rule was not relaxed | [`requests/hard_v1.json`](requests/hard_v1.json) |
| 2. Online loop and T1 ranking | As proposed in §3.2: rounds of 10 candidates verified one at a time, new seeds per round; T1 ranks by the classifiers' confidence (objective `feasible`) | [`exp1/README.md`](exp1/README.md) |
| 3. Free cache repeats | Yes, within a run | [`harness/sim_server.py`](harness/sim_server.py) |
| 4. R0 in the area | Kept (at most 74 µm²) | §6.4 |
| 5. Power–Area frontier | Deferred | §4.2 |
| 6. Test split | Not read | – |
| 7. Area model in `code/inverse_design` | Ported: `common.area_um2`, an exact `max_area_um2` limit and the objectives `max_gain` and `min_area`. Without an area limit, `propose` on the 30 development requests is bit-identical to the 2026-11-30 run (all 300 candidates) | [inverse-design README](../code/inverse_design/README.md) |
| 8. Runs and confidence intervals | T1: 3 repeats per method; T2, T3, T5 and Experiment II: 1 and 3 repeats as planned; bootstrap over requests | [`exp1/README.md`](exp1/README.md), [`exp2/README.md`](exp2/README.md) |
| 9. Authorization | The BO simulations, by "Proceed". No LLM spending: Experiment III is not run | – |
| 10. UGBW–Power front | A sweep of 8 power caps under fixed gain, PM and area limits, with a matched-budget multi-objective BO control | [`exp2/README.md`](exp2/README.md) |

**Budgets:**
- T1: 300 runs, with the 100- and 300-run checkpoints of §6.6; the 1,000-run budget is not used.
- T2, T3 and T5: 100 runs.
- **Pilot:** BO settings were chosen on the development and frontier sets only (§6.6), as [`exp1/README.md`](exp1/README.md) records.

**Amendment (2026-12-02, after the v1 results):** the system retries with new starting points, up to five times.
- **Experiment I:** a system run ends after six rounds in a row without a new candidate, not three. The six T1 reruns found nothing new, so T1 is unchanged; the pre-registered v1 result stays as published ([Experiment I](exp1/README.md#amendment-retries-with-new-starting-points-2026-12-02)).
- **Experiment II:** the sweep retries a cap that has no passing design. No v1 cap needed it ([Experiment II](exp2/README.md#amendment-retries-with-new-starting-points-2026-12-02)).

**Second amendment (2026-12-03, post hoc):** when the calibrated margins give the system no candidate, it tries again with zero margins.
- **Rule:** after six rounds in a row with no new candidate, the margins drop to zero and the run gets up to six more rounds. Nothing else changes.
- **Scope:** the six T1 jobs the system still declined (`hard-t40-05`, `hard-t40-07`; [Experiment I](exp1/README.md#amendment-zero-margin-fallback-2026-12-03)). The four requests that cannot be met, T2, T3, T5 and Experiment II are not affected.
- **Status:** this departs from §6.6's rule that the hard set is not used for tuning. The pre-registered v1 result stays primary; the fallback's result is reported beside it, labelled post hoc. BO gets no matching change.
- **Outcome:** one of the six jobs is now solved, at 2 runs. With the fallback the system solves 52 of 57 T1 pairs, against 51 pre-registered ([results](results/2026-12-03-exp1-t1-margin0/README.md)).
