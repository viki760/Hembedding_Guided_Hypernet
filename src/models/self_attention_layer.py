#!/usr/bin/env python3
# Copyright 2018 Cheonbok Park
"""
@title           :utils/self_attention_layer.py
@author          :ch
@contact         :henningc@ethz.ch
@created         :02/21/2019
@version         :1.0
@python_version  :3.6.6

This function was copied from 

    https://github.com/heykeetae/Self-Attention-GAN/blob/master/sagan_models.py

It was written by Cheonbok Park. Unfortunately, no license was visibly
provided with this code.

Note, that we use this code WITHOUT ANY WARRANTIES.

The code was slightly modified to fit our purposes.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttnLayer(nn.Module):
    """Self-Attention Layer

    This type of layer was proposed by:

        Zhang et al., "Self-Attention Generative Adversarial Networks", 2018
        https://arxiv.org/abs/1805.08318

    The goal is to capture global correlations in convolutional networks (such
    as generators and discriminators in GANs).
    """

    def __init__(self, in_dim, use_spectral_norm):
        """Initialize self-attention layer.

        Args:
            in_dim: Number of input channels (C).
            use_spectral_norm: Enable spectral normalization for all 1x1 conv.
                layers.
        """
        super(SelfAttnLayer, self).__init__()
        self.channel_in = in_dim

        # 1x1 convolution to generate f(x).
        self.query_conv = nn.Conv2d(
            in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1
        )
        # 1x1 convolution to generate g(x).
        self.key_conv = nn.Conv2d(
            in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1
        )
        # 1x1 convolution to generate h(x).
        self.value_conv = nn.Conv2d(
            in_channels=in_dim, out_channels=in_dim, kernel_size=1
        )
        # This parameter is on purpose initialized to be zero as described in
        # the paper.
        self.gamma = nn.Parameter(torch.zeros(1))

        # Spectral normalization is used in the original implementation:
        #   https://github.com/brain-research/self-attention-gan
        # Note, the original implementation also appears to use an additional
        # (fourth) 1x1 convolution to postprocess h(x) * beta before adding it
        # to the input tensor. Though, the reason is not fully obvious to me and
        # seems to be not mentioned in the paper.
        if use_spectral_norm:
            self.query_conv = nn.utils.spectral_norm(self.query_conv)
            self.key_conv = nn.utils.spectral_norm(self.key_conv)
            self.value_conv = nn.utils.spectral_norm(self.value_conv)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, ret_attention=False):
        """Compute and apply attention map to mix global information into local
        features.

        Args:
            x: Input feature maps (shape: B x C x W x H).
            ret_attention (optional): If the attention map should be returned
                as an additional return value.

        Returns:
            (tuple): Tuple (if ``ret_attention`` is ``True``) containing:

            - **out**: gamma * (self-)attention features + input features.
            - **attention**: Attention map, shape: B X N X N (N = W * H).
        """
        m_batchsize, C, width, height = x.size()

        # Compute f(x)^T, shape: B x N x C//8.
        proj_query = (
            self.query_conv(x).view(m_batchsize, -1, width * height).permute(0, 2, 1)
        )
        # Compute g(x), shape: B x C//8 x N.
        proj_key = self.key_conv(x).view(m_batchsize, -1, width * height)
        energy = torch.bmm(proj_query, proj_key)  # f(x)^T g(x)
        # We compute the softmax per column of "energy" -> columns should sum
        # up to 1.
        attention = self.softmax(energy)  # shape: B x N x N
        # Compute h(x), shape: B x C x N.
        proj_value = self.value_conv(x).view(m_batchsize, -1, width * height)

        # Compute h(x) * beta (equation 2 in the paper).
        # FIXME I am sure that taking the tranpose of "attention" is wrong, as
        # the columns (not rows) of "attention" sum to 1.
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, width, height)

        out = self.gamma * out + x

        if ret_attention:
            return out, attention
        return out
