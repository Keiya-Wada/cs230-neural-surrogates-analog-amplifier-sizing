"""CLI: python -m result_validator --config ... --input ... --output ..."""
import argparse
import json
from pathlib import Path
from .validator import ResultValidator, load_config, validate_netlist


def main():
    parser = argparse.ArgumentParser(description="Validate normalized AnalogGym/ngspice results")
    parser.add_argument("--config", required=True, help="Versioned YAML policy file")
    parser.add_argument("--input", required=True, help="Normalized sample JSON")
    parser.add_argument("--output", required=True, help="Validated sample JSON")
    parser.add_argument("--netlist", help="Optional local AnalogGym SPICE netlist preflight")
    args = parser.parse_args()
    config = load_config(args.config)
    netlist_info = validate_netlist(args.netlist, config) if args.netlist else None
    sample = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = ResultValidator(config).validate(sample)
    if netlist_info is not None:
        result["provenance"] = {**result["provenance"], "validated_netlist": netlist_info}
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['sample_id']}: OP={result['op_valid_v2']}, AC={result['stability_status']}, "
          f"eligible={result['regression_eligible']}")


if __name__ == "__main__":
    main()
