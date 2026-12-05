"""Netlist -> features for PROTOCOL.md §3 (M2 counts, M3 sizing summary, M4 graph)."""
import ast, math, operator, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments/2026-11-27-topology-stock-pilot"))
from topology_holdout import structural_features  # noqa: E402  (the pilot's 8 count features)

PORTS = ("gnda", "vdda", "vinn", "vinp", "vout", "ib")
DEV_TYPES = ("nfet", "pfet", "cap", "res")
# Edge (device terminal) roles. Passive terminals share "p"; the resistor body terminal is "sub".
ROLES = ("d", "g", "s", "b", "p", "sub")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(expr, params):
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant): return float(n.value)
        if isinstance(n, ast.Name): return float(params[n.id])
        if isinstance(n, ast.BinOp): return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        raise ValueError(f"unsupported expression {expr!r}")
    return ev(ast.parse(expr.strip("'"), mode="eval"))


def netlist_lines(path):
    lines = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("*", ".")): continue
        if line.startswith("+"): lines[-1] += " " + line[1:]
        else: lines.append(line)
    return lines


def parse_devices(path, params):
    """Return [(type, {role: net}, {'w','l','m'} effective values)] for one sizing."""
    devs = []
    for line in netlist_lines(path):
        tok = line.split()
        kv = dict(t.split("=", 1) for t in tok if "=" in t)
        kv = {k.lower(): _eval(v, params) for k, v in kv.items()}
        pos = [t for t in tok[1:] if "=" not in t]
        model = pos[-1].lower()
        if "__nfet_" in model or "__pfet_" in model:
            kind = "nfet" if "__nfet_" in model else "pfet"
            roles = dict(zip("dgsb", [p.lower() for p in pos[:4]]))
            size = dict(w=kv["w"], l=kv["l"], m=kv.get("m", 1.0))
        elif "__cap_" in model:
            kind = "cap"; roles = {"p": [p.lower() for p in pos[:2]]}
            size = dict(w=kv["w"], l=kv["l"], m=kv.get("m", kv.get("mf", 1.0)))
        elif "__res_" in model:
            kind = "res"; roles = {"p": [p.lower() for p in pos[:2]], "sub": pos[2].lower()}
            size = dict(w=0.35, l=kv["l"], m=kv.get("m", kv.get("mult", 1.0)))
        else:
            raise ValueError(f"unsupported primitive: {line}")
        devs.append((kind, roles, size))
    return devs


def sizing_summary(devs):
    """M3 features. 'W' is total width w*m (clarification D4)."""
    out = []
    for kind in ("nfet", "pfet"):
        d = [s for k, _, s in devs if k == kind]
        lw = np.log10([s["w"] * s["m"] for s in d]) if d else np.zeros(1)
        ll = np.log10([s["l"] for s in d]) if d else np.zeros(1)
        lr = lw - ll
        out += [len(d)] + [f(v) for v in (lw, ll, lr) for f in (np.mean, np.min, np.max)]
    cap = sum(s["w"] * s["l"] * s["m"] for k, _, s in devs if k == "cap")
    res = sum(s["l"] / s["m"] for k, _, s in devs if k == "res")
    out += [math.log10(cap) if cap else 0.0, math.log10(res) if res else 0.0]
    return out


def graph(devs):
    """Bipartite device/net graph.

    Device node feature: one-hot type (4) + log10 w, l, m (3).
    Net node feature: one-hot port (6) + internal flag (1).
    Edges: (device_index, net_index, role_index), one per terminal connection.
    """
    nets, edges, dev_x = {}, [], []
    def net_id(n):
        n = "gnda" if n == "0" else n
        if n not in nets: nets[n] = len(nets)
        return nets[n]
    for i, (kind, roles, s) in enumerate(devs):
        dev_x.append([float(kind == t) for t in DEV_TYPES] + [math.log10(s["w"]), math.log10(s["l"]), math.log10(s["m"])])
        for role, n in roles.items():
            for nn in (n if isinstance(n, list) else [n]):
                edges.append((i, net_id(nn), ROLES.index(role)))
    net_x = np.zeros((len(nets), len(PORTS) + 1), dtype=np.float32)
    for n, j in nets.items():
        if n in PORTS: net_x[j, PORTS.index(n)] = 1
        else: net_x[j, -1] = 1
    return np.array(dev_x, np.float32), net_x, np.array(edges, np.int64)


def counts(path):
    return structural_features(Path(path))
