"""Model definitions for GeoFlow."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

try:
    from .positional_encoding import PositionalEncoding2D
except ImportError:  # pragma: no cover - standalone execution fallback
    from positional_encoding import PositionalEncoding2D


class GeoFlowVIGOR(nn.Module):
    """GeoFlow model.

    Parameters
    ----------
    d_model:
        Latent feature width after projection.
    backbone:
        Timm backbone name.
    sat_size:
        Satellite image size used to size positional encodings.
    grd_size:
        Panorama size ``(height, width)`` used to size positional encodings.
    """

    def __init__(self, d_model: int = 128, backbone: str = "efficientnet_b0", sat_size: int = 512, grd_size: Tuple[int, int] = (256, 1024), pretrained: bool = True):
        super().__init__()

        print(f"Initializing GeoFlowVIGOR with backbone={backbone}.")

        try:
            self.sat_extractor = create_model(backbone, pretrained=pretrained, features_only=True)
            self.grd_extractor = create_model(backbone, pretrained=pretrained, features_only=True)
        except Exception as exc:  # pragma: no cover - runtime fallback path
            if pretrained:
                print(f"Warning: pretrained weights for '{backbone}' are unavailable ({exc}). Falling back to randomly initialized backbones.")
                self.sat_extractor = create_model(backbone, pretrained=False, features_only=True)
                self.grd_extractor = create_model(backbone, pretrained=False, features_only=True)
            else:
                raise

        self.feature_channels = self.sat_extractor.feature_info.channels()[-1]
        self.sat_feature_size = max(1, sat_size // 32)
        self.grd_feature_h = max(1, grd_size[0] // 32)
        self.grd_feature_w = max(1, grd_size[1] // 32)

        self.sat_proj = nn.Conv2d(self.feature_channels, d_model, kernel_size=1)
        self.grd_proj = nn.Conv2d(self.feature_channels, d_model, kernel_size=1)

        self.coord_proj = nn.Sequential(
            nn.Linear(2, 8),
            nn.LayerNorm(8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 16),
            nn.LayerNorm(16),
            nn.ReLU(inplace=True),
        )

        self.sat_pos_embed = PositionalEncoding2D(d_model, max_h=self.sat_feature_size + 4, max_w=self.sat_feature_size + 4)
        self.grd_pos_embed = PositionalEncoding2D(d_model, max_h=self.grd_feature_h + 4, max_w=self.grd_feature_w + 4)

        self.cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        decoder_input_size = d_model + 16
        self.decoder_r = nn.Sequential(
            nn.Linear(decoder_input_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )
        self.decoder_theta = nn.Sequential(
            nn.Linear(decoder_input_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

    def encode(self, sat: torch.Tensor, grd: torch.Tensor) -> torch.Tensor:
        sat_feat_maps = self.sat_extractor(sat)
        grd_feat_maps = self.grd_extractor(grd)

        sat_feats = self.sat_proj(sat_feat_maps[-1])
        grd_feats = self.grd_proj(grd_feat_maps[-1])

        sat_feats_with_pos = self.sat_pos_embed(sat_feats)
        grd_feats_with_pos = self.grd_pos_embed(grd_feats)

        sat_tokens = sat_feats_with_pos.flatten(2).permute(0, 2, 1)
        grd_tokens = grd_feats_with_pos.flatten(2).permute(0, 2, 1)

        fused_tokens, _ = self.cross_attention(query=grd_tokens, key=sat_tokens, value=sat_tokens)
        return self.global_pool(fused_tokens.permute(0, 2, 1)).squeeze(-1)

    def decode(self, fused_vec: torch.Tensor, coord: torch.Tensor):
        coord_token = self.coord_proj(coord)
        decoder_input = torch.cat([fused_vec, coord_token], dim=1)

        pred_log_r = self.decoder_r(decoder_input)
        pred_mu_r = pred_log_r[:, 0:1]
        pred_raw_var = pred_log_r[:, 1:2]

        pred_theta = self.decoder_theta(decoder_input)
        pred_mu_vec = pred_theta[:, 0:2]
        pred_raw_kappa = pred_theta[:, 2:3]

        pred_var = F.softplus(pred_raw_var) + 1e-6
        pred_kappa = F.softplus(pred_raw_kappa) + 1e-6

        return pred_mu_r, pred_var, pred_mu_vec, pred_kappa

    def forward(self, sat: torch.Tensor, grd: torch.Tensor, coord: torch.Tensor):
        return self.decode(self.encode(sat, grd), coord)
