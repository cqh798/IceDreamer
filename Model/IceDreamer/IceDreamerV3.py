"""Controlled output-head ablation of V2's hard-clipped seasonal residual.

Both heads retain V2's gradient-carrying generator and deterministic text path.
Training predictions remain smooth (tanh / convex fusion) so nonzero forecast
errors cannot be hidden behind a zero derivative introduced by hard clipping.
"""
import math
import torch
from torch import nn

from .IceDreamerV2 import IceDreamerV2
from .IceDreamer import IceDreamer as OriginalIceDreamer


class IceDreamerV3(IceDreamerV2):
    def __init__(self, forecast_head='direct', **kwargs):
        if forecast_head not in ('direct', 'adaptive_seasonal'):
            raise ValueError(f'Unknown forecast head: {forecast_head}')
        kwargs.pop('seasonal_residual', None)
        super().__init__(seasonal_residual=False, **kwargs)
        self.forecast_head = forecast_head
        if forecast_head == 'adaptive_seasonal':
            # Each forecast lead learns how much to retain of last year's field.
            # Start near the direct head; the historical reference is optional.
            initial = math.log(0.1 / 0.9)
            self.seasonal_logits = nn.Parameter(torch.full((self.num_forecast, 1, 1), initial))
        else:
            self.register_parameter('seasonal_logits', None)

    def forward(self, x, txt_list):
        if x.shape[1] < self.sic_history:
            raise ValueError('Missing SIC history channels')
        # Call the original smooth tanh head, bypassing V2's output clamp.
        direct = OriginalIceDreamer.forward(self, x, txt_list)
        if self.seasonal_logits is None:
            return direct
        weight = self.seasonal_logits.sigmoid().unsqueeze(0)
        return (1 - weight) * direct + weight * x[:, :self.num_forecast]
