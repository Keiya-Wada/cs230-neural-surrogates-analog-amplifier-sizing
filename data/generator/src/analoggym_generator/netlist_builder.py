"""Render isolated DC and AC ngspice jobs for one sampled design.

Netlists are self-contained apart from absolute includes of the pinned amplifier and
PDK corner library, so identical config + design gives identical bytes in every run.
"""
from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import spice
from .config_loader import INPUT_NAMES

DC_NETLIST, AC_NETLIST = "tb_dc_op.cir", "tb_ac.cir"
DC_NODES_FILE, AC_FILE = "dc_nodes.txt", "ac.txt"
DEVICE_PARAMS = ["vth", "vdsat", "id", "gm", "gds", "vds", "vgs", "vbs", "w", "l", "m"]
DEVICES_PER_FILE = 4
DC_INSTANCE = "xop5"
# Top-level nets of the xop5 instance line in tb_dc_op.cir.tmpl, in subckt port order.
DC_INSTANCE_NETS = ["vss", "vdddc", "vout6", "opin", "vout6"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def spice_path(p: str | Path) -> str:
    """Path string ngspice accepts on every OS (absolute, forward slashes, drive letter kept)."""
    return Path(p).resolve().as_posix()


@dataclass(frozen=True)
class CircuitContext:
    netlist_path: Path
    netlist_sha256: str
    subckt: spice.Subckt
    defaults: dict[str, str]          # design variables used by the netlist, AnalogGym defaults
    design_variables_sha256: str
    model_lib: Path

    @property
    def port_map(self) -> dict[str, str]:
        """Subckt port -> top-level net of xop5 in the DC job."""
        return dict(zip(self.subckt.ports, DC_INSTANCE_NETS))

    def probe(self, device: str, param: str) -> str:
        return f"@m.{DC_INSTANCE}.{device}.m{self.subckt.mosfets[device].model}[{param}]"

    def bias_source(self, param: str) -> str:
        """Name of the current source whose value is `param` (e.g. 'i0')."""
        for name, toks in self.subckt.elements.items():
            if name.startswith("i") and re.search(rf"\b{re.escape(param)}\b", " ".join(toks[3:])):
                return name
        raise ValueError(f"no current source uses {param}")


@functools.lru_cache(maxsize=8)
def _load_context(netlist: str, design_variables: str, model_lib: str) -> CircuitContext:
    text = spice.read_text(Path(netlist))
    sub = spice.parse_subckt(text)
    dv = spice.parse_params(spice.read_text(Path(design_variables)))
    # Keep only design variables the amplifier netlist actually references.
    used = {k: v for k, v in dv.items() if re.search(rf"\b{re.escape(k)}\b", text)}
    return CircuitContext(Path(netlist), sha256_bytes(text.encode("utf-8")), sub, used,
                          sha256_file(design_variables), Path(model_lib))


def circuit_context(cfg: dict) -> CircuitContext:
    p = cfg["_meta"]["paths"]
    return _load_context(p["circuit_netlist"], p["design_variables"], p["pdk_model_lib"])


def parameter_values(design: dict, cfg: dict, ctx: CircuitContext,
                     extra: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """(all parameter values, the overrides) as SPICE strings.

    W/L stay in um: the SKY130 ngspice library sets `.option scale=1.0u`.
    Ibias is converted from uA to A. `extra` holds compensation overrides (C0/C1/R0).
    """
    variables = cfg["sampling"]["variables"]
    overrides: dict[str, str] = {}
    for name in INPUT_NAMES:
        param = variables[name]["spice_parameter"]
        if param not in ctx.defaults:
            raise KeyError(f"{name}: {param} is not a design variable used by {ctx.subckt.name}")
        x = float(design["inputs"][name])
        overrides[param] = f"{x * 1e-6:.9g}" if name == "Ibias_uA" else f"{x:.9g}"
    for param, value in (extra or {}).items():
        if param not in ctx.defaults or param in overrides:
            raise KeyError(f"compensation override {param} is not a free design variable of {ctx.subckt.name}")
        overrides[param] = value
    return {**ctx.defaults, **overrides}, overrides


def _render(template: Path, values: dict[str, str]) -> str:
    text = template.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    leftover = re.findall(r"\{\{\w+\}\}", text)
    if leftover:
        raise ValueError(f"{template.name}: unfilled placeholders {leftover}")
    return text


def _common(cfg: dict) -> dict[str, str]:
    cc = cfg["circuit_conditions"]
    return {"VDD": f"{float(cc['vdd_v']):.9g}", "VCM": f"{float(cc['vcm_v']):.9g}",
            "CLOAD": f"{float(cc['cload_f']):.9g}", "TEMP": f"{float(cc['temperature_c']):.9g}"}


def _includes(ctx: CircuitContext, params: dict[str, str]) -> str:
    lines = [f'.include "{spice_path(ctx.netlist_path)}"', "* design variables (AnalogGym defaults + 7 sampled overrides)"]
    lines += [f".param {k}={v}" for k, v in params.items()]
    lines += [".param mc_mm_switch=0", ".param mc_pr_switch=0", f'.include "{spice_path(ctx.model_lib)}"']
    return "\n".join(lines)


def dc_wrdata_lines(ctx: CircuitContext, bias_param: str) -> tuple[str, list[str]]:
    """wrdata commands of the DC job and the list of files they write."""
    nodes = ["v(tprobe)", "i(vvdddc)", f"@i.{DC_INSTANCE}.{ctx.bias_source(bias_param)}[current]"]
    nodes += [f"v({n})" for n in dict.fromkeys(DC_INSTANCE_NETS)]
    nodes += [f"v({DC_INSTANCE}.{n})" for n in ctx.subckt.internal_nets]
    lines, files = [f"wrdata {DC_NODES_FILE} " + " ".join(nodes)], [DC_NODES_FILE]
    devices = list(ctx.subckt.mosfets)
    for k in range(0, len(devices), DEVICES_PER_FILE):
        fname = f"dc_devices_{k // DEVICES_PER_FILE}.txt"
        vecs = ["v(tprobe)"] + [ctx.probe(d, p) for d in devices[k:k + DEVICES_PER_FILE] for p in DEVICE_PARAMS]
        lines.append(f"wrdata {fname} " + " ".join(vecs))
        files.append(fname)
    return "\n".join(lines), files


def render_dc(design: dict, cfg: dict, ctx: CircuitContext) -> str:
    params, _ = parameter_values(design, cfg, ctx)
    wr, _ = dc_wrdata_lines(ctx, cfg["sampling"]["variables"]["Ibias_uA"]["spice_parameter"])
    extra = "\n".join(str(x) for x in cfg["simulation"]["dc"].get("extra_options", []))
    return _render(Path(cfg["_meta"]["paths"]["templates"]) / "tb_dc_op.cir.tmpl", {
        **_common(cfg), "CIRCUIT": cfg["project"]["circuit"], "SAMPLE_ID": design["sample_id"],
        "INCLUDES": _includes(ctx, params), "SUBCKT": ctx.subckt.name, "WRDATA": wr,
        "EXTRA_OPTIONS": extra or "* (no extra DC options)"})


AC_INSTANCE = "xop1"
DC_CHECK_FILE = "ac_dc_check.txt"


def ac_dc_check(ctx: CircuitContext) -> tuple[str, list[tuple[str, str]]]:
    """Commands that save xop1's own operating point before the AC sweep, and the
    (AC-job vector, DC-job vector) pairs that must agree for the DC solution to be reusable."""
    pairs = [(f"v({AC_INSTANCE}.{n})", f"v({DC_INSTANCE}.{n})") for n in ctx.subckt.internal_nets]
    pairs.append(("v(opout)", f"v({DC_INSTANCE_NETS[4]})"))   # amplifier output
    text = "op\nwrdata " + DC_CHECK_FILE + " " + " ".join(a for a, _ in pairs)
    return text, pairs


def render_ac(design: dict, cfg: dict, ctx: CircuitContext | None, includes: str | None = None,
              subckt: str | None = None, extra_params: dict[str, str] | None = None,
              pre_ac: str | None = None, label: str | None = None) -> str:
    """AC job; `includes`/`subckt` replace the amplifier for the calibration bench.

    `extra_params` (compensation overrides) and `pre_ac` (DC-reuse check) are used by
    compensation variants; `label` names the variant in the netlist title.
    """
    ac = cfg["simulation"]["ac"]
    if includes is None:
        params, _ = parameter_values(design, cfg, ctx, extra_params)
        includes, subckt = _includes(ctx, params), ctx.subckt.name
    return _render(Path(cfg["_meta"]["paths"]["templates"]) / "tb_ac.cir.tmpl", {
        **_common(cfg), "CIRCUIT": cfg["project"]["circuit"], "SAMPLE_ID": label or design["sample_id"],
        "INCLUDES": includes, "SUBCKT": subckt, "AC_PPD": str(int(ac["points_per_decade"])),
        "AC_START": f"{float(ac['start_hz']):.9g}", "AC_STOP": f"{float(ac['stop_hz']):.9g}",
        "PRE_AC": pre_ac or "* (no operating-point check)"})


def build_variant_netlist(design: dict, variant: dict, overrides: dict[str, str], config: dict,
                          variant_directory: str | Path) -> dict:
    """AC job for one compensation variant: same design, only C0/C1/R0 changed."""
    ctx = circuit_context(config)
    vdir = Path(variant_directory)
    vdir.mkdir(parents=True, exist_ok=False)
    pre_ac, _ = ac_dc_check(ctx)
    data = render_ac(design, config, ctx, extra_params=overrides, pre_ac=pre_ac,
                     label=f"{design['sample_id']} {variant['compensation_id']}").encode("utf-8")
    (vdir / AC_NETLIST).write_bytes(data)
    return {"netlist": AC_NETLIST, "sha256": sha256_bytes(data), "variant_dir": str(vdir)}


def build_netlists(design_sample: dict, config: dict, sample_directory: str | Path) -> dict:
    """Render isolated DC/AC job files; return paths, parameter map and hashes."""
    ctx = circuit_context(config)
    sample_dir = Path(sample_directory)
    sample_dir.mkdir(parents=True, exist_ok=False)
    params, overrides = parameter_values(design_sample, config, ctx)
    jobs = {}
    for kind, name, text in (("dc", DC_NETLIST, render_dc(design_sample, config, ctx)),
                             ("ac", AC_NETLIST, render_ac(design_sample, config, ctx))):
        data = text.encode("utf-8")
        (sample_dir / name).write_bytes(data)
        jobs[kind] = {"netlist": name, "sha256": sha256_bytes(data)}
    return {
        "sample_dir": str(sample_dir),
        "jobs": jobs,
        "overrides": overrides,
        "fixed_parameters": {k: v for k, v in params.items() if k not in overrides},
        "parameters_sha256": sha256_bytes("\n".join(f"{k}={v}" for k, v in params.items()).encode()),
    }
