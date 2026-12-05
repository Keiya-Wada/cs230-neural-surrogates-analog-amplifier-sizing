"""Load the Ckt-Bench-101 pickle without executing third-party code.

The pickle references exactly one global, igraph.Graph (checked with pickletools). A restricted Unpickler maps it
to a plain stub that records its constructor arguments and state, and refuses every other global.
"""
import pickle


class GraphStub:
    def __init__(self, *args):
        self.args = args
        self.state = None

    def __setstate__(self, state):
        self.state = state


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("igraph", "Graph"):
            return GraphStub
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def load(path):
    with open(path, "rb") as f:
        return _Restricted(f).load()
