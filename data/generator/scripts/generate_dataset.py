#!/usr/bin/env python3
"""Generate a fresh AnalogGym/ngspice dataset run: python scripts/generate_dataset.py --config ..."""
import argparse
import json
import sys

import yaml

from analoggym_generator.config_loader import ConfigError
from analoggym_generator.pipeline import PreflightError, generate_dataset


def main() -> int:
    p = argparse.ArgumentParser(description="Generate a new Leung_NMCNR_Pin_3 dataset run with ngspice")
    p.add_argument("--config", required=True, help="Generator YAML configuration")
    p.add_argument("--n-samples", type=int, help="Override sampling.n_samples (e.g. a 10-design pilot)")
    p.add_argument("--workers", type=int, help="Parallel ngspice processes (default: simulation.workers or CPUs-1)")
    p.add_argument("--preflight-only", action="store_true", help="Run the preflight checks and stop")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a config value (YAML-parsed), e.g. --set compensation.max_op_valid_designs=30")
    args = p.parse_args()
    overrides = {"sampling.n_samples": args.n_samples} if args.n_samples else {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            p.error(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key.strip()] = yaml.safe_load(value)
    try:
        result = generate_dataset(args.config, overrides=overrides, workers=args.workers,
                                  preflight_only=args.preflight_only)
    except (ConfigError, PreflightError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.preflight_only:
        pre = result["preflight"]
        print(json.dumps({k: pre[k] for k in ("passed", "warnings", "ngspice_version", "analoggym_commit",
                                               "ac_sign_calibrated")}, indent=2))
        return 0
    s = result["summary"]
    print(json.dumps({k: s[k] for k in ("total_designs", "dc_converged", "dc_failed_or_unknown", "op_valid",
                                         "op_invalid", "op_unknown", "classifier_rows", "regressor_rows",
                                         "multiple_unity_crossings", "wall_time_s")}, indent=2))
    if "compensation" in s:
        print(json.dumps({"compensation": s["compensation"]}, indent=2))
    print(f"run directory: {result['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
