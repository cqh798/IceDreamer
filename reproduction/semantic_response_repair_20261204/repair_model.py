"""A zero-initialized, normalized residual text path around the frozen forecaster."""
import copy
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import ROOT, OUT, FULL, WEIGHTS


class ResidualTextConditioner(nn.Module):
    def __init__(self, original, view_features=None):
        super().__init__()
        self.original = original.requires_grad_(False)
        self.encode = copy.deepcopy(original.encode).requires_grad_(True)
        self.temporal_position = nn.Parameter(original.temporal_position.detach().clone())
        hidden = original.film.in_features
        self.score = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.score.weight)
        self.film = nn.Linear(hidden, original.film.out_features)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.physical_head = nn.Linear(hidden, 3)
        self.register_buffer('historical_targets', torch.from_numpy(np.load(OUT / 'historical_targets.npy')), persistent=False)
        self.register_buffer('historical_targets_valid', torch.from_numpy(np.load(OUT / 'historical_targets_valid.npy')), persistent=False)
        if view_features is None:
            view_features = {k: np.load(OUT / f'embeddings/joint_{k}.npy') for k in ['paraphrase1', 'paraphrase2']}
        self.register_buffer('paraphrase1', torch.from_numpy(view_features['paraphrase1'].copy()), persistent=False)
        self.register_buffer('paraphrase2', torch.from_numpy(view_features['paraphrase2'].copy()), persistent=False)
        self.view = 'full'
        self.feature_override = None
        self.amplitude = .02
        self.last = None

    def features(self, indices):
        if self.feature_override is not None:
            return self.feature_override[indices]
        return {'full': self.original.embeddings, 'paraphrase1': self.paraphrase1,
                'paraphrase2': self.paraphrase2}[self.view][indices]

    def represent(self, features):
        encoded = F.layer_norm(self.encode(features), (self.film.in_features,))
        encoded = encoded + self.temporal_position.unsqueeze(2)
        attention = self.score(encoded).softmax(dim=1)
        context = F.layer_norm((encoded * attention).sum(1), (self.film.in_features,))
        logits = self.film(context)
        # Exactly the same global / uniform regional aggregation as the main model.
        global_logits = logits[:, 0]
        regional_logits = (logits[:, 1:] - logits[:, :1]).mean(1)
        return encoded, global_logits, regional_logits

    def forward(self, x, indices):
        indices = indices.to(device=x.device, dtype=torch.long)
        features = self.features(indices)
        if self.view == 'full' and self.feature_override is None:
            baseline = self.original(x, indices)
        else:
            with torch.no_grad():
                e = self.original.encode(features) + self.original.temporal_position.unsqueeze(2)
                context = (e * self.original.score(e).softmax(1)).sum(1)
                z = self.original.film(context)
                g = z[:, 0, :, None, None]
                r = (z[:, 1:] - z[:, :1]).mean(1)[:, :, None, None]
                field = g + .5 * r * self.original.routing_weights.sum(0)[None,None]
                scale, shift = field.chunk(2, dim=1)
                baseline = x * (1 + .1 * scale.tanh()) + .1 * shift.tanh()
        encoded, global_logits, regional_logits = self.represent(features)
        field = global_logits[:,:,None,None] + .5 * regional_logits[:,:,None,None] * self.original.routing_weights.sum(0)[None,None]
        scale, shift = field.tanh().chunk(2, dim=1)
        if self.training:
            self.last = (encoded, global_logits, regional_logits, indices)
        return baseline + self.amplitude * (x * scale + shift)

    def auxiliary_losses(self, alternate):
        encoded, g, r, indices = self.last
        other = {'paraphrase1':self.paraphrase1, 'paraphrase2':self.paraphrase2,
                 'full':self.original.embeddings}[alternate][indices]
        other_encoded, og, or_ = self.represent(other)
        # The target includes observed historical conditions only, at each source
        # month; no future SIC or hand-assigned forecast-response sign is used.
        truth = self.historical_targets[indices]
        valid = self.historical_targets_valid[indices]
        physical = .5 * (F.smooth_l1_loss(self.physical_head(encoded)[valid], truth[valid]) +
                         F.smooth_l1_loss(self.physical_head(other_encoded)[valid], truth[valid]))
        latent = F.mse_loss(encoded, other_encoded)
        coefficient = F.mse_loss(g.tanh(), og.tanh()) + F.mse_loss(r.tanh(), or_.tanh())
        return dict(physical=physical, latent=latent, coefficient=coefficient)


class RepairedPredictor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    @property
    def text(self):
        return self.backbone.text

    def forward(self, x, indices):
        return self.backbone(x, indices)

    def train(self, mode=True):
        # Frozen numerical layers retain deterministic evaluation behavior.
        super().train(False)
        self.text.train(mode)
        self.text.original.eval()
        if mode:
            for module in self.backbone.modules():
                if getattr(module, 'use_checkpoint', False):
                    module.training = True
        return self


def make_model(seed=42):
    torch.manual_seed(seed)
    sys.path.insert(0, str(ROOT / 'experiments/deepseek_ablation'))
    from fixed_model import make_model as original_factory
    model = original_factory('uniform_routing')
    state = torch.load(WEIGHTS, map_location='cpu')['model']
    model.load_state_dict(state)
    model.requires_grad_(False)
    model.text = ResidualTextConditioner(model.text)
    return RepairedPredictor(model)
