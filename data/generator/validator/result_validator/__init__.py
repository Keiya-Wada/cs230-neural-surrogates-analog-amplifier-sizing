"""Circuit-specific, versioned result validation for AnalogGym/ngspice."""
from .validator import (GAIN_PEAKING_THRESHOLD_DB, NEAR_MULTIPLE_CROSSING_MARGIN_DB, TURNING_POINT_TOLERANCE_DB,
                        ResultValidator, gain_peaking, load_config, near_multiple_crossing, validate_netlist)

__all__ = ["GAIN_PEAKING_THRESHOLD_DB", "NEAR_MULTIPLE_CROSSING_MARGIN_DB", "TURNING_POINT_TOLERANCE_DB",
           "ResultValidator", "gain_peaking", "load_config", "near_multiple_crossing", "validate_netlist"]
