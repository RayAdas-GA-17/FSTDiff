# -*- encoding: utf-8 -*-
"""
@File: font_style_transfer.py
@Description: font style transfer modules
@Author: Ray
@Time: 2025/01/14 11:39:38
"""

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from ldm.modules.attention import BasicTransformerBlock, CrossAttention
from ldm.modules.diffusionmodules.openaimodel import (
    AttentionBlock,
    Downsample,
    ResBlock,
    TimestepEmbedSequential,
    conv_nd,
    convert_module_to_f16,
    convert_module_to_f32,
    linear,
    normalization,
    timestep_embedding,
    zero_module,
)
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution


class BatchNormVAE(nn.Module):  # https://spaces.ac.cn/archives/7381/
    def __init__(self, num_features, **kwargs):
        super(BatchNormVAE, self).__init__()
        kwargs["affine"] = False
        self.TAU = 0.5
        self.bn_mu = nn.BatchNorm2d(num_features, **kwargs)
        self.bn_sigma = nn.BatchNorm2d(num_features, **kwargs)
        self.theta = nn.Parameter(th.zeros(1))

    def forward(self, mu, sigma):
        mu = self.bn_mu(mu)
        sigma = self.bn_sigma(sigma)
        scale_mu = th.sqrt(self.TAU + (1 - self.TAU) * F.sigmoid(self.theta))
        scale_sigma = th.sqrt((1 - self.TAU) * F.sigmoid(-self.theta))
        return mu * scale_mu, sigma * scale_sigma


class GroupNorm32BLC(nn.GroupNorm):
    def forward(self, x):
        """
        :param x: an [B x L x C]  Tensor of inputs.
        """
        x = rearrange(x, "b l c -> b c l")
        x = super().forward(x.float()).type(x.dtype)
        x = rearrange(x, "b c l -> b l c")
        return x


class LatentExtractor(nn.Module):
    def __init__(self, latent_channels, context_dim, num_heads, dim_head, dropout, use_checkpoint, depth=1):
        super().__init__()
        self.latent_channels = latent_channels
        self.context_channels = context_dim
        self.latent_extractor = nn.ModuleList(
            [
                BasicTransformerBlock(
                    dim=latent_channels,
                    n_heads=num_heads,
                    d_head=dim_head,
                    context_dim=context_dim,
                    dropout=dropout,
                    checkpoint=use_checkpoint,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, latent, context=None):
        """
        Apply the model to an input batch.
        :param latent: an [B x L x C]  Tensor of latent.
        :param context: an [B x L x C]  Tensor of context.
        :return: an [B x L x C] Tensor of outputs.
        """
        for module in self.latent_extractor:
            latent = module(latent, context)
        return latent


class StyleTransferEncoderV1(nn.Module):

    def __init__(
        self,
        latent_num,
        latent_channels,
        num_heads=1,
        dim_head=64,
        dropout=0.0,
        context_base_channels=64,
        channel_mult=(1, 2, 4),
        context_grid_num=(48, 24, 12),
        z_channel=1024,
        use_Gaussian_Distribution=True,
        use_checkpoint=False,
        use_fp16=False,
        depth=1,
    ):
        super().__init__()
        self.dtype = th.float16 if use_fp16 else th.float32
        self.latent_num = latent_num
        self.latent_channels = latent_channels
        self.latent = nn.Parameter(th.randn(latent_num, latent_channels) / latent_channels**0.5)
        if z_channel is None:
            z_channel = latent_channels * 2 if use_Gaussian_Distribution else latent_channels
        self.use_Gaussian_Distribution = use_Gaussian_Distribution
        context_dims = [mult * context_base_channels for mult in channel_mult]
        self.context_dims = context_dims
        self.context_len = [grid**2 for grid in context_grid_num]
        self.latent_extractor = nn.ModuleList(
            [
                LatentExtractor(
                    latent_channels=latent_channels,
                    context_dim=context_dim,
                    num_heads=num_heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    use_checkpoint=use_checkpoint,
                    depth=depth,
                )
                for context_dim in context_dims
            ]
        )
        # context position encoding
        self.context_pe = nn.ParameterList(
            [
                nn.Parameter(th.randn(context_len, context_dim) / context_dim**0.5)
                for context_len, context_dim in zip(self.context_len, self.context_dims)
            ]
        )

        fuse_dim = latent_channels * len(context_dims)
        self.fuse = nn.Sequential(
            BasicTransformerBlock(
                dim=fuse_dim,
                n_heads=num_heads,
                d_head=dim_head,
                dropout=dropout,
                checkpoint=use_checkpoint,
            ),
            BasicTransformerBlock(
                dim=fuse_dim,
                n_heads=num_heads,
                d_head=dim_head,
                dropout=dropout,
                checkpoint=use_checkpoint,
            ),
        )
        self.out = nn.Sequential(
            GroupNorm32BLC(32, fuse_dim),
            nn.SiLU(),
            zero_module(nn.Linear(fuse_dim, z_channel)),
        )
        self.skip_w = nn.Linear(in_features=z_channel, out_features=z_channel)
        nn.init.eye_(self.skip_w.weight)
        nn.init.zeros_(self.skip_w.bias)

        # self.out_bn = BatchNormVAE(z_channel // 2)
        if use_Gaussian_Distribution:
            # 在对分布进行采样之后, 用解码器进行处理, 从而适应高斯分布的噪声
            self.latent_decode = LatentExtractor(
                latent_channels=latent_channels,
                context_dim=None,
                num_heads=num_heads,
                dim_head=dim_head,
                dropout=dropout,
                use_checkpoint=use_checkpoint,
                depth=depth,
            )

    def forward(self, x, y, K=1):
        """
        Apply the model to an input batch.
        :param x: ([BK x C x ...], ) a feature list of font x (base font) image.
        :param y: ([BK x C x ...], ) a feature list of font y (target font) image.
        :return: an [B x L x d] Tensor of outputs | an [B C L 1] DiagonalGaussianDistribution if use_Gaussian_Distribution.
        """
        if len(x) > len(self.context_dims):
            x = x[-len(self.context_dims) :]
            y = y[-len(self.context_dims) :]
        BK = x[0].shape[0]
        B = BK // K
        # Transformer block, B L C
        latent = repeat(self.latent, "l c -> b l c", b=BK).type(self.dtype)
        res = []
        for i, module in enumerate(self.latent_extractor):
            feat_x = rearrange(x[i], "bk c h w -> bk (h w) c") + self.context_pe[i]
            feat_y = rearrange(y[i], "bk c h w -> bk (h w) c") + self.context_pe[i]
            latent_x = module(latent, context=feat_x)
            latent_y = module(latent, context=feat_y)
            latent_x2y = latent_y - latent_x
            latent_x2y = rearrange(latent_x2y, "(b k) l c -> b k l c", b=B, k=K)
            latent_x2y = latent_x2y.mean(dim=1)  # B L C
            res.append(latent_x2y)

        latent = th.cat(res, dim=-1)
        latent = self.fuse(latent)
        latent = self.out(latent)
        # B L C
        feat_y = rearrange(y[-1], "(b k) c h w -> b k (h w) c", b=B, k=K)
        feat_y = feat_y.mean(dim=1)
        if np.random.rand() < 0.1 and self.training:
            feat_y = feat_y * 0.0
        latent = th.cat([latent, self.skip_w(feat_y)], dim=1)

        if self.use_Gaussian_Distribution:
            latent = rearrange(latent, "b l c -> b c l 1")
            # mean, logvar = th.chunk(latent, 2, dim=1)
            # std = th.exp(0.5 * logvar)
            # mean, std = self.out_bn(mean, std)
            # logvar = 2 * th.log(std + 1e-8)
            # latent = th.cat([mean, logvar], dim=1)
            latent_d = DiagonalGaussianDistribution(latent)
            if self.training:
                latent = latent_d.sample()
            else:
                latent = latent_d.mode()
            latent = rearrange(latent, "b c l 1 -> b l c")
            latent = self.latent_decode(latent)
            return latent, latent_d
        else:
            return latent, latent
