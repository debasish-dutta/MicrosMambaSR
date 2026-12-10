import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

    return emb


class TimestepBlock(nn.Module):
    def forward(self, x, emb):
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


def normalization(channels, groups=32):
    groups = min(groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Upsample(nn.Module):
    def __init__(self, channels, use_conv=True):
        super().__init__()
        self.use_conv = use_conv
        self.conv = nn.Conv2d(channels, channels, 3, padding=1) if use_conv else nn.Identity()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class Downsample(nn.Module):
    def __init__(self, channels, use_conv=True):
        super().__init__()
        if use_conv:
            self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.op = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels,
        emb_channels,
        dropout=0.0,
        out_channels=None,
        use_scale_shift_norm=True,
        groups=32,
    ):
        super().__init__()

        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels, groups),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )

        emb_out_channels = 2 * self.out_channels if use_scale_shift_norm else self.out_channels

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, emb_out_channels),
        )

        self.out_norm = normalization(self.out_channels, groups)
        self.out_activation = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout)
        self.out_conv = nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(channels, self.out_channels, 1)

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)

        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_norm(h) * (1 + scale) + shift
            h = self.out_activation(h)
            h = self.dropout(h)
            h = self.out_conv(h)
        else:
            h = h + emb_out
            h = self.out_norm(h)
            h = self.out_activation(h)
            h = self.dropout(h)
            h = self.out_conv(h)

        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=4, groups=32):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")

        self.channels = channels
        self.num_heads = num_heads

        self.norm = normalization(channels, groups)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape

        x_in = x
        x = self.norm(x).reshape(b, c, h * w)

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        head_dim = c // self.num_heads

        q = q.reshape(b * self.num_heads, head_dim, h * w)
        k = k.reshape(b * self.num_heads, head_dim, h * w)
        v = v.reshape(b * self.num_heads, head_dim, h * w)

        scale = head_dim ** -0.5
        weight = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)

        out = torch.einsum("bts,bcs->bct", weight, v)
        out = out.reshape(b, c, h * w)
        out = self.proj_out(out)
        out = out.reshape(b, c, h, w)

        return x_in + out


@ARCH_REGISTRY.register()
class SR3UNet(nn.Module):
    """
    BasicSR-compatible SR3 conditional UNet.

    Input:
        noisy_hr: [B, 1, H, W]
        lq_up:   [B, 1, H, W]
        t:       [B]

    Network predicts:
        noise:   [B, 1, H, W]
    """

    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),
        num_res_blocks=2,
        time_dim=256,
        dropout=0.0,
        attn_resolutions=(16,),
        img_size=128,
        num_heads=4,
        use_conv=True,
        use_scale_shift_norm=True,
        groups=32,
    ):
        super().__init__()

        if isinstance(channel_mults, list):
            channel_mults = tuple(channel_mults)
        if isinstance(attn_resolutions, list):
            attn_resolutions = tuple(attn_resolutions)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.num_res_blocks = num_res_blocks
        self.img_size = img_size

        time_embed_dim = time_dim

        self.time_embed = nn.Sequential(
            nn.Linear(base_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        ch = base_channels
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(nn.Conv2d(in_channels, ch, 3, padding=1))]
        )
        input_block_chans = [ch]

        ds = 1
        curr_res = img_size

        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult

            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout=dropout,
                        out_channels=out_ch,
                        use_scale_shift_norm=use_scale_shift_norm,
                        groups=groups,
                    )
                ]
                ch = out_ch

                if curr_res in attn_resolutions:
                    layers.append(AttentionBlock(ch, num_heads=num_heads, groups=groups))

                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)

            if level != len(channel_mults) - 1:
                self.input_blocks.append(TimestepEmbedSequential(Downsample(ch, use_conv=use_conv)))
                input_block_chans.append(ch)
                ds *= 2
                curr_res = img_size // ds

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout=dropout,
                use_scale_shift_norm=use_scale_shift_norm,
                groups=groups,
            ),
            AttentionBlock(ch, num_heads=num_heads, groups=groups),
            ResBlock(
                ch,
                time_embed_dim,
                dropout=dropout,
                use_scale_shift_norm=use_scale_shift_norm,
                groups=groups,
            ),
        )

        self.output_blocks = nn.ModuleList()

        for level, mult in list(enumerate(channel_mults))[::-1]:
            out_ch = base_channels * mult

            for i in range(num_res_blocks + 1):
                skip_ch = input_block_chans.pop()

                layers = [
                    ResBlock(
                        ch + skip_ch,
                        time_embed_dim,
                        dropout=dropout,
                        out_channels=out_ch,
                        use_scale_shift_norm=use_scale_shift_norm,
                        groups=groups,
                    )
                ]

                ch = out_ch

                if curr_res in attn_resolutions:
                    layers.append(AttentionBlock(ch, num_heads=num_heads, groups=groups))

                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, use_conv=use_conv))
                    ds //= 2
                    curr_res = img_size // ds

                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            normalization(ch, groups),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

    def forward(self, noisy_hr, lq_up, t):
        x = torch.cat([noisy_hr, lq_up], dim=1)

        emb = timestep_embedding(t, self.base_channels)
        emb = self.time_embed(emb)

        hs = []

        h = x

        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)

        h = self.middle_block(h, emb)

        for module in self.output_blocks:
            skip = hs.pop()

            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")

            h = torch.cat([h, skip], dim=1)
            h = module(h, emb)

        return self.out(h)
