"""Small SPICE text parsers for the pinned AnalogGym sources (no simulation here)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6,
           "n": 1e-9, "p": 1e-12, "f": 1e-15}
_NUMBER = re.compile(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)(meg|[tgkmunpf])?[a-z]*$", re.I)


def spice_number(text: str) -> float:
    """'500.00p' -> 5e-10, '10k' -> 1e4, '300m' -> 0.3. Raises ValueError otherwise."""
    m = _NUMBER.match(text.strip().strip("'\""))
    if not m:
        raise ValueError(f"not a SPICE number: {text!r}")
    return float(m.group(1)) * _SUFFIX.get((m.group(2) or "").lower(), 1.0)


def logical_lines(text: str) -> list[str]:
    """Join '+' continuation lines and drop full-line '*' comments."""
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("*"):
            continue
        if line.lstrip().startswith("+") and out:
            out[-1] += " " + line.lstrip()[1:].strip()
        else:
            out.append(line.strip())
    return out


def parse_params(text: str) -> dict[str, str]:
    """All NAME=VALUE pairs of .param/.PARAM statements, in order (last wins)."""
    params: dict[str, str] = {}
    for line in logical_lines(text):
        if line.lower().startswith(".param"):
            for name, value in re.findall(r"([A-Za-z_]\w*)\s*=\s*('[^']*'|\S+)", line[6:]):
                params[name] = value
    return params


@dataclass
class Mosfet:
    name: str              # lower-case instance name, e.g. 'xm8'
    nets: list[str]        # D, G, S, B as written (lower-case)
    model: str             # e.g. 'sky130_fd_pr__pfet_01v8'
    params: dict[str, str]  # l=, w=, m= expressions

    @property
    def type(self) -> str:
        return "pmos" if "pfet" in self.model else "nmos"


@dataclass
class Subckt:
    name: str
    ports: list[str]
    mosfets: dict[str, Mosfet] = field(default_factory=dict)
    elements: dict[str, list[str]] = field(default_factory=dict)  # other instance lines, tokenized

    @property
    def internal_nets(self) -> list[str]:
        nets: list[str] = []
        for m in self.mosfets.values():
            nets += m.nets
        for toks in self.elements.values():
            nets += [t.lower() for t in toks[1:3]]
        seen: list[str] = []
        for n in nets:
            if n not in self.ports and n not in seen and n != "0":
                seen.append(n)
        return seen


def parse_subckt(text: str) -> Subckt:
    lines = logical_lines(text)
    head = next((l for l in lines if l.lower().startswith(".subckt")), None)
    if head is None:
        raise ValueError("no .subckt found")
    toks = head.split()
    sub = Subckt(name=toks[1].lower(), ports=[t.lower() for t in toks[2:]])
    for line in lines[lines.index(head) + 1:]:
        low = line.lower()
        if low.startswith(".ends"):
            break
        toks = line.split()
        name = toks[0].lower()
        if re.fullmatch(r"xm\d+", name):
            params = dict(re.findall(r"(\w+)\s*=\s*('[^']*'|\S+)", " ".join(toks[6:])))
            sub.mosfets[name] = Mosfet(name, [t.lower() for t in toks[1:5]], toks[5].lower(),
                                       {k.lower(): v.strip("'") for k, v in params.items()})
        else:
            sub.elements[name] = toks
    return sub


def read_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="strict")
