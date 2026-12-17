"""IceDreamer V2: useful spatial dream residuals and deterministic text conditioning.

The original IceDreamer and IceMamba files are intentionally retained for
reproducibility. This class reuses IceDreamer's scan and encoder/decoder scaffold.
"""
from collections import OrderedDict
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.layers import DropPath

from . import IceDreamer as original

SSMODE = original.SSMODE


class SpatialDreamGenerator(nn.Module):
    """Local detail plus attention on a true rectangular, pooled spatial grid."""
    def __init__(self, channels, hidden=96, pool_size=12):
        super().__init__()
        hidden = min(hidden, channels)
        hidden = max(4, hidden // 4 * 4)
        self.hidden = hidden
        self.pool_size = pool_size
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.position = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))
        self.expand = nn.Conv2d(hidden, channels, 1)
        # Small but nonzero: all generator parameters receive gradients immediately.
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.01))

    def forward(self, x):
        b, _, h, w = x.shape
        ph, pw = min(h, self.pool_size), min(w, self.pool_size)
        context = self.reduce(F.adaptive_avg_pool2d(x, (ph, pw)))
        context = context + self.position(context)
        tokens = context.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm1(tokens)).reshape(b, ph * pw, 3, 4, self.hidden // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn = attn.transpose(1, 2).reshape(b, ph * pw, self.hidden)
        tokens = tokens + self.proj(attn)
        tokens = tokens + self.ffn(self.norm2(tokens))
        context = tokens.transpose(1, 2).reshape(b, self.hidden, ph, pw)
        context = self.expand(context)
        context = F.interpolate(context, size=(h, w), mode='bilinear', align_corners=False)
        return self.scale * (self.local(x) + context)


class ResidualDWE(original.DWE):
    """Preserve the scan's input, adding the generated features on the same sample."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.in_proj.out_features // 2
        # These original modules were unused or followed by batch slicing.
        del self.attn
        del self.quantum_encoder
        del self.dream_generator
        self.dream_generator = SpatialDreamGenerator(channels)

    def forward(self, x, **kwargs):
        x, z = self.in_proj(x).chunk(2, dim=-1)
        if not self.disable_z_act:
            z = self.act(z)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x)) if self.d_conv > 1 else self.act(x)
        x = x + self.dream_generator(x)
        y = self.forward_core(x, channel_first=True)
        return self.dropout(self.out_proj(y * z))


class DreamBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0.0, norm_layer=nn.LayerNorm,
                 ssm_d_state=16, ssm_ratio=2.0, ssm_rank_ratio=2.0,
                 ssm_dt_rank='auto', ssm_act_layer=nn.SiLU, ssm_conv=3,
                 ssm_conv_bias=True, ssm_drop_rate=0.0, ssm_simple_init=False,
                 forward_type='v2', mlp_ratio=4.0, mlp_act_layer=nn.GELU,
                 mlp_drop_rate=0.0, use_checkpoint=False):
        super().__init__()
        if ssm_ratio <= 0 or mlp_ratio <= 0:
            raise ValueError('V2 requires positive scan and MLP ratios')
        self.use_checkpoint = use_checkpoint
        self.norm = norm_layer(hidden_dim)
        self.op = ResidualDWE(d_model=hidden_dim, d_state=ssm_d_state,
                              ssm_ratio=ssm_ratio, ssm_rank_ratio=ssm_rank_ratio,
                              dt_rank=ssm_dt_rank, act_layer=ssm_act_layer,
                              d_conv=ssm_conv, conv_bias=ssm_conv_bias,
                              dropout=ssm_drop_rate, simple_init=ssm_simple_init,
                              forward_type=forward_type)
        self.drop_path = DropPath(drop_path)
        self.norm2 = norm_layer(hidden_dim)
        self.mlp = original.Mlp(hidden_dim, int(hidden_dim * mlp_ratio),
                                act_layer=mlp_act_layer, drop=mlp_drop_rate)

    def _forward(self, x):
        x = x + self.drop_path(self.op(self.norm(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class TemporalTextFiLM(nn.Module):
    """Attention over each sample's own ordered historical prompt embeddings."""
    def __init__(self, channels, history=12, hidden=128, txt_path=None, embedding_path=None):
        super().__init__()
        self.history = history
        self.register_buffer('embeddings', torch.zeros(1,1536))
        self.encode = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, hidden), nn.GELU())
        self.temporal_position = nn.Parameter(torch.randn(1, history, hidden) * .01)
        self.score = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1, bias=False))
        self.film = nn.Linear(hidden, 2 * channels)
        nn.init.normal_(self.film.weight, std=.001)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, text):
        # torch default_collate transposes the history into [time][batch].
        if len(text) != self.history or any(len(step) != x.shape[0] for step in text):
            raise ValueError('Expected collated prompt layout [history][batch]')
        indices = [[self.lookup[text[t][b]] for t in range(self.history)] for b in range(x.shape[0])]
        indices = torch.tensor(indices, device=x.device, dtype=torch.long)
        encoded = self.encode(self.embeddings[indices]) + self.temporal_position
        attention = self.score(encoded).softmax(dim=1)
        context = (encoded * attention).sum(dim=1)
        scale, shift = self.film(context).chunk(2, dim=-1)
        return x * (1 + .1 * scale.tanh()[:, :, None, None]) + .1 * shift.tanh()[:, :, None, None]


class IceDreamerV2(original.IceDreamer):
    def __init__(self, in_chans=41, num_forecast=4, sic_history=12, use_checkpoint=True,
                 seasonal_residual=True, **kwargs):
        if sic_history != 12 or not 1 <= num_forecast <= 12:
            raise ValueError('Seasonal V2 requires a twelve-month SIC input history and 1..12 forecast months')
        self.sic_history = sic_history
        self.seasonal_residual = seasonal_residual
        super().__init__(in_chans=in_chans, num_forecast=num_forecast,
                         use_checkpoint=use_checkpoint, **kwargs)
        self.text = TemporalTextFiLM(in_chans, history=sic_history)
        # A small correction around the seasonal reference, with gradient to all layers.
        nn.init.normal_(self.output.weight, std=.001)

    @staticmethod
    def _make_layer(dim=96, drop_path=(.1, .1), use_checkpoint=False,
                    norm_layer=nn.LayerNorm, sample=None, type='down', **kwargs):
        sample = sample if sample is not None else nn.Identity()
        blocks = [DreamBlock(hidden_dim=int(dim), drop_path=p, norm_layer=norm_layer,
                             use_checkpoint=use_checkpoint, **kwargs) for p in drop_path]
        body = original.res_vssm_layer(dim=int(dim), blocks=blocks)
        if type == 'down':
            return nn.Sequential(OrderedDict(rsvssm=body, downsample=sample))
        if type == 'up':
            return nn.Sequential(OrderedDict(upsample=sample, rsvssm=body))
        raise ValueError(f'Unknown stage: {type}')

    def forward(self, x, txt_list):
        if x.shape[1] < self.sic_history:
            raise ValueError('Missing SIC history channels')
        seasonal_reference = x[:, :self.num_forecast]
        correction = super().forward(x, txt_list)
        if self.seasonal_residual:
            return (seasonal_reference + correction).clamp(0.0, 1.0)
        return correction.clamp(0.0, 1.0)
