"""Entry point:  python code/circuit_torch/ctorch.py <command> [...]   (see --help)"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from circuit_torch.cli import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
