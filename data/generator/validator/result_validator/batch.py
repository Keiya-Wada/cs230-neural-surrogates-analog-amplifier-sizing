"""Streaming JSONL batch validator; one configuration/netlist check per batch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from .validator import ResultValidator, load_config, validate_netlist


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate JSONL normalized ngspice samples")
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True, help="One normalized sample JSON per line")
    ap.add_argument("--output", required=True, help="One validation JSON per line")
    ap.add_argument("--netlist", help="Optional exact local AnalogGym netlist preflight")
    args = ap.parse_args()
    config = load_config(args.config)
    netlist_info = validate_netlist(args.netlist, config) if args.netlist else None
    validator = ResultValidator(config)
    n = 0
    counts = {"valid": 0, "invalid": 0, "unknown": 0, "regression_eligible": 0, "dc_nonconverged": 0, "dc_unknown": 0}
    with Path(args.input).open(encoding="utf-8") as src, Path(args.output).open("w", encoding="utf-8") as dst:
        for lineno, line in enumerate(src, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                result = validator.validate(record)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Input line {lineno} cannot be validated: {exc}") from exc
            if netlist_info:
                result["provenance"] = {**result["provenance"], "validated_netlist": netlist_info}
            dst.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
            n += 1
            k = "unknown" if result["op_valid_v2"] is None else "valid" if result["op_valid_v2"] else "invalid"
            counts[k] += 1
            counts["regression_eligible"] += int(result["regression_eligible"])
            dc_status = result["dc_convergence"]["status"]
            if dc_status == "not_converged":
                counts["dc_nonconverged"] += 1
            elif dc_status == "unknown":
                counts["dc_unknown"] += 1
    print(f"Processed {n} samples: {counts}")


if __name__ == "__main__":
    main()
