"""Load a final ensemble (.pt, weights_only) and predict from raw physical inputs."""
from pathlib import Path

import numpy as np
import torch

from .data import Preprocessor
from .models import DTYPES, build_model


class Ensemble:
    def __init__(self, path):
        blob = torch.load(Path(path), map_location='cpu', weights_only=True)
        self.task, self.features, self.targets = blob['task'], blob['features'], blob['targets']
        self.threshold, self.model_cfg = blob['threshold'], blob['model']
        self.prep = Preprocessor.from_metadata(blob['preprocessing'])
        self.dtype = DTYPES[self.model_cfg.get('dtype', 'float64')]
        n_out = 1 if self.task == 'classifier' else len(self.targets)
        self.members = []
        for state in blob['member_state_dicts']:
            m = build_model(self.task, self.model_cfg, len(self.features), n_out)
            m.load_state_dict(state)
            m.eval()
            self.members.append(m)
        self.member_run_ids = blob['member_run_ids']

    def raw_outputs(self, x_raw):
        """Mean over members: P(valid) for the classifier, standardized outputs for the regressor."""
        x = torch.as_tensor(self.prep.x(np.asarray(x_raw, float)), dtype=self.dtype)
        with torch.no_grad():
            outs = [m(x) for m in self.members]
            if self.task == 'classifier':
                outs = [torch.sigmoid(o.squeeze(-1)) for o in outs]
        return torch.stack(outs).mean(0).numpy()

    def predict(self, x_raw):
        """Classifier: (P(valid), accepted). Regressor: predictions in report units, target order."""
        out = self.raw_outputs(x_raw)
        if self.task == 'classifier':
            return out, out >= self.threshold
        return self.prep.physical(out)
