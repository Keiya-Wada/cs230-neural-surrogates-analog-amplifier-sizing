"""ModelFactory: build a PyTorch MLP from its recorded configuration, plus the training objective.

The objective mirrors the gradient the frozen scikit-learn recipe actually followed:
  prediction term  classifier: mean BCE on the logit
                   regressor:  0.5 * mean over samples of the SUM over targets of squared error
  L2 term          0.5 * alpha * sum(W^2) / n_samples_in_batch, on weights only (not biases)
Note: scikit-learn reports its regressor loss as 0.5 * mean over all n*k elements, but its
gradient omits the 1/k, i.e. it descends the per-sample sum used here. Using the sum keeps the
gradients identical to scikit-learn's and gives L-BFGS a value consistent with its gradient.
(tests/test_torch_pipeline.py: ObjectiveParityTest.)
Initialization is scikit-learn's Glorot uniform (weights and biases ~ U(-b, b),
b = sqrt(6 / (fan_in + fan_out))), drawn from a seeded torch.Generator.
Changing hidden sizes or activations needs no change in monitoring or checkpoint code.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh}
DTYPES = {'float64': torch.float64, 'float32': torch.float32}


class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_out, activation):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.act = ACTIVATIONS[activation]()

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = self.act(layer(x))
        return self.linears[-1](x)  # identity output: regressor values / classifier logit

    def weights(self):
        return [layer.weight for layer in self.linears]


def glorot_uniform_(model, generator):
    with torch.no_grad():
        for layer in model.linears:
            fan_out, fan_in = layer.weight.shape
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            layer.weight.uniform_(-bound, bound, generator=generator)
            layer.bias.uniform_(-bound, bound, generator=generator)


def build_model(task, model_cfg, n_in, n_out, seed=None):
    """seed=None builds the module without initializing (for loading a state_dict)."""
    dtype = DTYPES[model_cfg.get('dtype', 'float64')]
    model = MLP(n_in, model_cfg['hidden'], 1 if task == 'classifier' else n_out, model_cfg['activation']).to(dtype)
    if seed is not None:
        glorot_uniform_(model, torch.Generator().manual_seed(int(seed)))
    return model


def prediction_loss(task, out, y):
    """Training prediction term; its gradients equal scikit-learn's (see module docstring)."""
    if task == 'classifier':
        return F.binary_cross_entropy_with_logits(out.squeeze(-1), y)
    return 0.5 * ((out - y) ** 2).sum(dim=1).mean()


def l2_penalty(model, alpha, n_samples):
    return 0.5 * alpha * sum((w * w).sum() for w in model.weights()) / n_samples


def objective(task, model, out, y, alpha):
    """What the optimizer minimizes on a batch: prediction term + L2."""
    return prediction_loss(task, out, y) + l2_penalty(model, alpha, out.shape[0])


def architecture(task, model_cfg, n_inputs, n_outputs):
    return {'layers': [n_inputs, *model_cfg['hidden'], 1 if task == 'classifier' else n_outputs],
            'activation': model_cfg['activation'], 'output': 'logit -> sigmoid' if task == 'classifier' else 'identity',
            'library': f'PyTorch {str(torch.__version__)}', 'dtype': model_cfg.get('dtype', 'float64'),
            'init': 'Glorot uniform (scikit-learn convention)'}
