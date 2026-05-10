# -*- encoding: utf-8 -*-
"""
@File: model.py
@Description: Forward function for FSTDiffuer with font style transfer encoder and unet.
@Author: Ray
@Time: 2025/01/15 18:55:51
"""


import math

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from einops import rearrange
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
from src.modules.content_encoder import ContentEncoder
from src.modules.font_style_transfer import StyleTransferEncoderV1
from src.modules.style_encoder import StyleEncoder


class FSTDiffuserModel(ModelMixin, ConfigMixin):
    """Forward function for FSTDiffuer with font style transfer encoder and unet."""

    @register_to_config
    def __init__(
        self,
        unet,
        style_transfer_encoder: StyleTransferEncoderV1,
        style_encoder: StyleEncoder,
        content_encoder: ContentEncoder,
    ):
        super().__init__()
        self.unet = unet
        self.style_transfer_encoder = style_transfer_encoder
        self.style_encoder = style_encoder
        self.content_encoder = content_encoder

    def encoder_style_transfer_feat(self, ref_style_image, ref_content_image):
        if ref_style_image.dim() == 5:
            # B K C H W - BK C H W
            B, K = ref_style_image.shape[:2]
            BK = B * K
            ref_style_image = rearrange(ref_style_image, "b k c h w -> (b k) c h w")
            ref_content_image = rearrange(ref_content_image, "b k c h w -> (b k) c h w")
        else:
            B = ref_style_image.shape[0]
            BK, K = B, 1

       
        imgs = th.cat([ref_style_image, ref_content_image], dim=0)
        feature_s, residual_features_s = self.style_encoder(imgs)
        residual_features_s.append(feature_s)
        ref_style_feature_s = []  # List[BK C H W]
        ref_content_feature_s = []
        for feature in residual_features_s:
            ref_style_feature_s.append(feature[:BK])
            ref_content_feature_s.append(feature[BK : 2 * BK])

        style_transfer_feature, _ = self.style_transfer_encoder(
            x=ref_content_feature_s, y=ref_style_feature_s, K=K
        )  # B C L 1 GaussianDistribution | B L C Tensor
        return style_transfer_feature
    
    def forward(
        self,
        x_t,
        timesteps,
        content_image,
        ref_style_image,
        ref_content_image,
        content_encoder_downsample_size=3,
    ):
        """
        :param x_t: noise tensor, B C H W
        :param timesteps: timesteps
        :param content_image: content image, B C H W
        :param ref_style_image: reference style image, B [K] C H W
        :param ref_content_image: reference content image, B [K] C H W
        :param return_none_transfer_loss: whether return none transfer loss
        # :param target_image: target image, B C H W
        """
        if ref_style_image.dim() == 5:
            # B K C H W - BK C H W
            B, K = ref_style_image.shape[:2]
            BK = B * K
            ref_style_image = rearrange(ref_style_image, "b k c h w -> (b k) c h w")
            ref_content_image = rearrange(ref_content_image, "b k c h w -> (b k) c h w")
        else:
            B = ref_style_image.shape[0]
            BK, K = B, 1

        assert (
            ref_style_image.shape[-2:] == content_image.shape[-2:]
        ), "The shape of ref_style_image and content_image should be the same. 简单起见 默认图像尺寸相同"
        # imgs = th.cat([ref_style_image, ref_content_image, content_image], dim=0)
        imgs = th.cat([ref_style_image, content_image], dim=0)
        _, residual_features_c = self.content_encoder(imgs)
        ref_style_feature_c = []  # List[BK C H W]
        # ref_content_feature_c = []
        content_feature_c = []
        for feature in residual_features_c:
            ref_s_c = feature[:BK]
            ref_s_c = rearrange(ref_s_c, "(b k) c h w -> b k c h w", b=B, k=K)
            ref_s_c = th.mean(ref_s_c, dim=1)
            ref_style_feature_c.append(ref_s_c)
            # ref_content_feature_c.append(feature[BK : 2 * BK])
            content_feature_c.append(feature[-B:])

        imgs = th.cat([ref_style_image, ref_content_image], dim=0)
        feature_s, residual_features_s = self.style_encoder(imgs)
        residual_features_s.append(feature_s)
        ref_style_feature_s = []  # List[BK C H W]
        ref_content_feature_s = []
        # content_feature_s = []
        for feature in residual_features_s:
            ref_style_feature_s.append(feature[:BK])
            ref_content_feature_s.append(feature[BK : 2 * BK])
            # content_feature_s.append(feature[-B:])

        style_transfer_feature, style_transfer_feature_d = self.style_transfer_encoder(
            x=ref_content_feature_s, y=ref_style_feature_s, K=K
        )  # B C L 1 GaussianDistribution | B L C Tensor

        input_hidden_states = [style_transfer_feature, content_feature_c, ref_style_feature_c]

        out = self.unet(
            x_t,
            timesteps,
            encoder_hidden_states=input_hidden_states,
            content_encoder_downsample_size=content_encoder_downsample_size,
        )
        noise_pred = out[0]
        offset_out_sum = out[1]

        return noise_pred, offset_out_sum, style_transfer_feature_d

    def get_none_transfer_loss(self, ref_style_feature, ref_content_feature, K, eps=1e-5):
        """
        Get the none transfer loss, which means the base font and the target font are the same for style transfer encoder.
        :param ref_style_feature: List[BK C H W]
        :param ref_content_feature: List[BK C H W]
        :return: none_transfer_loss
        """
        img_feature = [
            th.cat([ref_style_feature[i], ref_content_feature[i]], dim=0)
            for i in range(len(ref_style_feature))
        ]

        xyr_f = self.style_transfer_encoder(
            x=img_feature, y=img_feature, K=K
        )  # B C L 1 GaussianDistribution | B L C Tensor
        if isinstance(xyr_f, DiagonalGaussianDistribution):
            # B C L 1
            # we hope the mean is zero, and the smaller the variance, the better
            loss = th.pow(xyr_f.mean, 2).mean() + F.relu(xyr_f.std - eps).mean()
        else:
            loss = th.pow(xyr_f, 2).mean()

        return loss

    def init_weights(self, path):
        flag = self.unet.cross_attention_dim == 1024
        if (path / "style_transfer_encoder.pth").exists():
            res = self.style_transfer_encoder.load_state_dict(
                th.load(path / "style_transfer_encoder.pth", weights_only=True), strict=False
            )
            print(f"Load style_transfer_encoder.pth from {path}  >>>>> {res}")
        if (path / "unet.pth").exists():
            ckpt = th.load(path / "unet.pth", weights_only=True)
            if flag:
                res = self.unet.load_state_dict(ckpt)
                print(f"Load unet.pth from {path}  >>>>> {res}")
            else:
                ckpt_tmp = {}
                for p in ckpt:
                    if (
                        "transformer_blocks.0.attn2.to_q.weight" not in p
                        and "transformer_blocks.0.attn2.to_k.weight" not in p
                        and "transformer_blocks.0.attn2.to_v.weight" not in p
                    ):
                        ckpt_tmp[p] = ckpt[p]
                self.unet.load_state_dict(ckpt_tmp, strict=False)
            print(f"Load unet.pth from {path}   {'Full model !!!' if flag else 'not full model'}")
        if (path / "content_encoder.pth").exists():
            self.content_encoder.load_state_dict(th.load(path / "content_encoder.pth", weights_only=True))
            print(f"Load content_encoder.pth from {path}")
        if (path / "style_encoder.pth").exists():
            self.style_encoder.load_state_dict(th.load(path / "style_encoder.pth", weights_only=True))
            print(f"Load style_encoder.pth from {path}")


class FSTDiffuserModelDPM(ModelMixin, ConfigMixin):
    """DPM Forward function for FSTDiffuer with content encoder \
        style encoder and unet.
    """

    @register_to_config
    def __init__(
        self,
        unet,
        style_transfer_encoder: StyleTransferEncoderV1,
        content_encoder: ContentEncoder,
        style_encoder: StyleEncoder,
    ):
        super().__init__()
        self.unet = unet
        self.style_transfer_encoder = style_transfer_encoder
        self.content_encoder = content_encoder
        self.style_encoder = style_encoder
        self.cache = {}

    def feature_encoder_cache(self, cond):
        content_image = cond[0]  # x_n
        ref_style_image: th.Tensor = cond[1]  # y_r
        ref_content_image = cond[2]  # x_r

        ref_cache = self.cache.get("ref_cache")
        content_cache = self.cache.get("content_cache")
        if (
            ref_cache is not None
            and content_cache is not None
            and ref_style_image.allclose(ref_cache)
            and content_image.allclose(content_cache)
        ):
            return self.cache["input_hidden_states"]

        self.cache["ref_cache"] = ref_style_image
        self.cache["content_cache"] = content_image
        if ref_style_image.dim() == 5:
            # B K C H W - BK C H W
            B, K = ref_style_image.shape[:2]
            BK = B * K
            ref_style_image = rearrange(ref_style_image, "b k c h w -> (b k) c h w")
            ref_content_image = rearrange(ref_content_image, "b k c h w -> (b k) c h w")
        else:
            B = ref_style_image.shape[0]
            BK, K = B, 1

        assert (
            ref_style_image.shape[-2:] == content_image.shape[-2:]
        ), "The shape of ref_style_image and content_image should be the same. 简单起见 默认图像尺寸相同"

        imgs = th.cat([ref_style_image, content_image], dim=0)
        _, residual_features_c = self.content_encoder(imgs)
        ref_style_feature_c = []  # List[BK C H W]
        # ref_content_feature_c = []
        content_feature_c = []
        for feature in residual_features_c:
            ref_s_c = feature[:BK]
            ref_s_c = rearrange(ref_s_c, "(b k) c h w -> b k c h w", b=B, k=K)
            ref_s_c = th.mean(ref_s_c, dim=1)
            ref_style_feature_c.append(ref_s_c)
            # ref_content_feature_c.append(feature[BK : 2 * BK])
            content_feature_c.append(feature[-B:])

        imgs = th.cat([ref_style_image, ref_content_image], dim=0)
        feature_s, residual_features_s = self.style_encoder(imgs)
        residual_features_s.append(feature_s)
        ref_style_feature_s = []  # List[BK C H W]
        ref_content_feature_s = []
        # content_feature_s = []
        for feature in residual_features_s:
            ref_style_feature_s.append(feature[:BK])
            ref_content_feature_s.append(feature[BK : 2 * BK])
            # content_feature_s.append(feature[-B:])

        style_transfer_feature, _ = self.style_transfer_encoder(
            x=ref_content_feature_s, y=ref_style_feature_s, K=K
        )  # B C L 1 GaussianDistribution | B L C Tensor

        input_hidden_states = [style_transfer_feature, content_feature_c, ref_style_feature_c]
        self.cache["input_hidden_states"] = input_hidden_states
        return input_hidden_states

    def forward(
        self,
        x_t,
        timesteps,
        cond,
        version,
        content_encoder_downsample_size=3,
    ):
        input_hidden_states = self.feature_encoder_cache(cond)

        out = self.unet(
            x_t,
            timesteps,
            encoder_hidden_states=input_hidden_states,
            content_encoder_downsample_size=content_encoder_downsample_size,
        )
        noise_pred = out[0]

        return noise_pred
