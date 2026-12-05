"""Inverse circuit design with the frozen OP classifier -> AC classifier -> regressor chain.

  common     units, design identity, generator grid snapping, specifications and safety margins
  models     forward inference: hash-checked ensembles, exact training preprocessing, strict serial gating
  optimizer  gradient-based inverse design: multi-start Adam on the ten inputs, frozen weights
  verify     ngspice verification with the cs230 generator: the AC label rev1 and the first-failure checklist

`models` and `optimizer` need torch (the repository .venv); `verify` needs the generator and validator
(data/generator/.venv). Ported from the circuit_design_workflow repository (see README.md).
"""
