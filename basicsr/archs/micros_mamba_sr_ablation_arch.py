"""Branch ablations for the unchanged MicrosMambaSR backbone.

Install alongside ``micros_mamba_sr_arch.py`` in ``basicsr/archs``.
The A3 control uses the original ``MicrosMambaSR`` class, not this class.

A0: local only (no Mamba)
A1: local + independent full-resolution octo-directional SSM
A2: local + three-scale octo-directional SSM (contains directional SSMs)
"""

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.arch_util import Upsample
from basicsr.archs.micros_mamba_sr_arch import (
    DirectionalMambaPair,
    MicrosMambaBlock,
    MicrosMambaSR,
    MultiDirectionalSSM,
    MultiScaleDirectionalSSM,
    reverse_valid_prefix,
)
from basicsr.utils.registry import ARCH_REGISTRY


class ActiveBranchFusion(nn.Module):
    """Softmax-gate only the branches that actually exist in this variant."""

    def __init__(self, dim, num_branches):
        super().__init__()
        if num_branches not in (1, 2):
            raise ValueError("Ablations support one or two active branches.")
        self.num_branches = num_branches
        self.gate_generator = (
            nn.Sequential(
                nn.Conv2d(dim * num_branches, dim, 1),
                nn.GELU(),
                nn.Conv2d(dim, num_branches, 1),
            )
            if num_branches > 1 else None
        )
        self.projection = nn.Conv2d(dim, dim, 1)

    def forward(self, *features):
        if len(features) != self.num_branches:
            raise ValueError(
                f"Expected {self.num_branches} active features, got {len(features)}."
            )
        if self.gate_generator is None:
            return self.projection(features[0])
        gates = torch.softmax(
            self.gate_generator(torch.cat(features, dim=1)), dim=1
        )
        fused = sum(
            gates[:, i : i + 1] * feature
            for i, feature in enumerate(features)
        )
        return self.projection(fused)


class AblationMicrosMambaBlock(MicrosMambaBlock): 
    """Keep local, residual and reconstruction paths; omit unused SSMs."""

    def __init__(
        self,
        dim,
        upscale,
        d_state,
        d_conv,
        expand,
        min_signal_gate,
        use_domain_condition,
        domain_id,
        use_directional_branch,
        use_multiscale_branch,
    ):
        super().__init__(
            dim=dim,
            upscale=upscale,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
            use_domain_condition=use_domain_condition,
            domain_id=domain_id,
        )
        self.use_directional_branch = bool(use_directional_branch)
        self.use_multiscale_branch = bool(use_multiscale_branch)
        if not self.use_directional_branch:
            self.directional_ssm = None
        if not self.use_multiscale_branch:
            self.multiscale_ssm = None
        if not (self.use_directional_branch or self.use_multiscale_branch):
            self.orientation_router = None
            self.signal_estimator = None
            self.conditioning = None

        num_branches = 1 + int(self.use_directional_branch) + int(
            self.use_multiscale_branch
        )
        # A3 deliberately uses the unmodified original class and its
        # three-branch AdaptiveFusion; this class serves A0/A1/A2 only.
        self.fusion = ActiveBranchFusion(dim, num_branches)

    def forward(self, x):
        residual = x
        f = self.norm(x)
        active = [self.local_branch(f)]

        if self.orientation_router is not None:
            orientation_weights = self.orientation_router(f)
            signal_gate = self.signal_estimator(x)  # pre-normalization cue
            self.last_orientation_weights = orientation_weights.detach()
            self.last_signal_gate = signal_gate.detach()

            if self.use_directional_branch:
                active.append(
                    self.conditioning(
                        self.directional_ssm(f, orientation_weights, signal_gate)
                    )
                )
            if self.use_multiscale_branch:
                active.append(
                    self.conditioning(
                        self.multiscale_ssm(
                            f, orientation_weights, signal_gate, signal_source=x
                        )
                    )
                )

        return residual + self.fusion(*active)


@ARCH_REGISTRY.register()
class MicrosMambaSRAblation(MicrosMambaSR):
    """A0/A1/A2 with identical stem, block count, channels and SR head."""

    def __init__(
        self,
        num_in_ch=1,
        num_out_ch=1,
        num_feat=64,
        num_blocks=6,
        upscale=2,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        use_domain_condition=False,
        domain_id=0,
        img_range=1.0,
        use_directional_branch=False,
        use_multiscale_branch=False,
    ):
        # Construct the same stem, residual body projection and upsampler as
        # MicrosMambaSR, without temporarily allocating six full A3 blocks.
        nn.Module.__init__(self)
        if upscale not in (2, 4, 8) or num_blocks < 1:
            raise ValueError("Expected upscale in (2, 4, 8) and num_blocks >= 1.")
        if use_directional_branch and use_multiscale_branch:
            raise ValueError("Use original MicrosMambaSR for the A3 full model.")
        self.use_directional_branch = bool(use_directional_branch)
        self.use_multiscale_branch = bool(use_multiscale_branch)
        self.upscale = int(upscale)
        self.img_range = float(img_range)
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, stride=1, padding=1)
        self.body = nn.ModuleList(
            [
                AblationMicrosMambaBlock(
                    dim=num_feat,
                    upscale=upscale,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    min_signal_gate=min_signal_gate,
                    use_domain_condition=use_domain_condition,
                    domain_id=domain_id,
                    use_directional_branch=use_directional_branch,
                    use_multiscale_branch=use_multiscale_branch,
                )
                for _ in range(num_blocks)
            ]
        )
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, padding=1)
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, padding=1)

    def get_attention_maps(self, block_idx=-1):
        if not (self.use_directional_branch or self.use_multiscale_branch):
            raise RuntimeError("A0 has no directional routing or signal maps.")
        return super().get_attention_maps(block_idx)


class ConfigurableDirectionalMambaPair(DirectionalMambaPair):
    """One shared-parameter Mamba scan with optional reverse traversal."""

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        use_reverse_scan=True,
    ):
        super().__init__(dim, d_state, d_conv, expand)
        self.use_reverse_scan = bool(use_reverse_scan)

    def forward(self, sequence, lengths=None):
        sequence = self.norm(sequence)
        y_forward = self.ssm(sequence)

        if not self.use_reverse_scan:
            return y_forward

        if lengths is None:
            reverse_sequence = torch.flip(sequence, dims=[1])
        else:
            reverse_sequence = reverse_valid_prefix(sequence, lengths)

        y_backward = self.ssm(reverse_sequence)

        if lengths is None:
            y_backward = torch.flip(y_backward, dims=[1])
        else:
            y_backward = reverse_valid_prefix(y_backward, lengths)

        return 0.5 * (y_forward + y_backward)


class ConfigurableMultiDirectionalSSM(MultiDirectionalSSM):
    """Directional SSM with an explicit active-orientation mask."""

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        scan_horizontal=True,
        scan_vertical=True,
        scan_main_diagonal=True,
        scan_anti_diagonal=True,
        use_reverse_scan=True,
    ):
        super().__init__(dim, d_state, d_conv, expand)

        enabled = (
            bool(scan_horizontal),
            bool(scan_vertical),
            bool(scan_main_diagonal),
            bool(scan_anti_diagonal),
        )
        if not any(enabled):
            raise ValueError("At least one scan orientation must be enabled.")

        self.scan_horizontal = enabled[0]
        self.scan_vertical = enabled[1]
        self.scan_main_diagonal = enabled[2]
        self.scan_anti_diagonal = enabled[3]
        self.use_reverse_scan = bool(use_reverse_scan)

        def make_pair(active):
            if not active:
                return None
            return ConfigurableDirectionalMambaPair(
                dim=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                use_reverse_scan=use_reverse_scan,
            )

        # Replace the four default pairs. Disabled branches are removed from
        # the state dict, so the parameter count reflects the active model.
        self.horizontal = make_pair(self.scan_horizontal)
        self.vertical = make_pair(self.scan_vertical)
        self.diagonal = make_pair(self.scan_main_diagonal)
        self.anti_diagonal = make_pair(self.scan_anti_diagonal)

        self.register_buffer(
            "active_orientation_mask",
            torch.tensor(enabled, dtype=torch.float32).view(1, 4, 1, 1),
            persistent=False,
        )

    @property
    def num_active_directions(self):
        families = int(self.active_orientation_mask.sum().item())
        return families * (2 if self.use_reverse_scan else 1)

    def forward(self, x, orientation_weights, signal_gate):
        if orientation_weights.shape[1] != 4:
            raise ValueError("orientation_weights must have four channels.")

        x_signal = x * signal_gate

        # Re-normalize routing over enabled families only. Without this step,
        # disabling a family would incorrectly reduce the feature magnitude.
        mask = self.active_orientation_mask.to(
            device=orientation_weights.device,
            dtype=orientation_weights.dtype,
        )
        weights = orientation_weights * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

        output = torch.zeros_like(x)
        if self.scan_horizontal:
            output = output + weights[:, 0:1] * self._run_horizontal(x_signal)
        if self.scan_vertical:
            output = output + weights[:, 1:2] * self._run_vertical(x_signal)
        if self.scan_main_diagonal:
            output = output + weights[:, 2:3] * self._run_diagonal(
                x_signal, self.diagonal, anti_diagonal=False
            )
        if self.scan_anti_diagonal:
            output = output + weights[:, 3:4] * self._run_diagonal(
                x_signal, self.anti_diagonal, anti_diagonal=True
            )
        return output


class ConfigurableMultiScaleDirectionalSSM(MultiScaleDirectionalSSM):
    """Three-scale OD-SSM using the same scan configuration at every scale."""

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        scan_horizontal=True,
        scan_vertical=True,
        scan_main_diagonal=True,
        scan_anti_diagonal=True,
        use_reverse_scan=True,
    ):
        super().__init__(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
        )

        pair_options = dict(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_horizontal=scan_horizontal,
            scan_vertical=scan_vertical,
            scan_main_diagonal=scan_main_diagonal,
            scan_anti_diagonal=scan_anti_diagonal,
            use_reverse_scan=use_reverse_scan,
        )
        self.scale1 = ConfigurableMultiDirectionalSSM(**pair_options)
        self.scale2 = ConfigurableMultiDirectionalSSM(**pair_options)
        self.scale4 = ConfigurableMultiDirectionalSSM(**pair_options)


class DirectionAblationMicrosMambaBlock(AblationMicrosMambaBlock):
    """A2 block with configurable directions inside its MS-ODSSM branch."""

    def __init__(
        self,
        dim,
        upscale,
        d_state,
        d_conv,
        expand,
        min_signal_gate,
        use_domain_condition,
        domain_id,
        scan_horizontal,
        scan_vertical,
        scan_main_diagonal,
        scan_anti_diagonal,
        use_reverse_scan,
    ):
        super().__init__(
            dim=dim,
            upscale=upscale,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
            use_domain_condition=use_domain_condition,
            domain_id=domain_id,
            use_directional_branch=False,
            use_multiscale_branch=True,
        )
        self.multiscale_ssm = ConfigurableMultiScaleDirectionalSSM(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
            scan_horizontal=scan_horizontal,
            scan_vertical=scan_vertical,
            scan_main_diagonal=scan_main_diagonal,
            scan_anti_diagonal=scan_anti_diagonal,
            use_reverse_scan=use_reverse_scan,
        )


@ARCH_REGISTRY.register()
class MicrosMambaSRDirectionalAblation(MicrosMambaSR):
    """Local + MS-ODSSM model used for the D1--D5 scan ablation."""

    def __init__(
        self,
        num_in_ch=1,
        num_out_ch=1,
        num_feat=64,
        num_blocks=6,
        upscale=2,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        use_domain_condition=False,
        domain_id=0,
        img_range=1.0,
        scan_horizontal=True,
        scan_vertical=True,
        scan_main_diagonal=True,
        scan_anti_diagonal=True,
        use_reverse_scan=True,
    ):
        nn.Module.__init__(self)
        if upscale not in (2, 4, 8) or num_blocks < 1:
            raise ValueError("Expected upscale in (2, 4, 8) and num_blocks >= 1.")
        if not any((
            scan_horizontal,
            scan_vertical,
            scan_main_diagonal,
            scan_anti_diagonal,
        )):
            raise ValueError("At least one scan orientation must be enabled.")

        self.upscale = int(upscale)
        self.img_range = float(img_range)
        self.scan_configuration = {
            "horizontal": bool(scan_horizontal),
            "vertical": bool(scan_vertical),
            "main_diagonal": bool(scan_main_diagonal),
            "anti_diagonal": bool(scan_anti_diagonal),
            "reverse": bool(use_reverse_scan),
        }
        families = sum(self.scan_configuration[key] for key in (
            "horizontal", "vertical", "main_diagonal", "anti_diagonal"
        ))
        self.num_active_directions = families * (
            2 if use_reverse_scan else 1
        )

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.ModuleList([
            DirectionAblationMicrosMambaBlock(
                dim=num_feat,
                upscale=upscale,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                min_signal_gate=min_signal_gate,
                use_domain_condition=use_domain_condition,
                domain_id=domain_id,
                scan_horizontal=scan_horizontal,
                scan_vertical=scan_vertical,
                scan_main_diagonal=scan_main_diagonal,
                scan_anti_diagonal=scan_anti_diagonal,
                use_reverse_scan=use_reverse_scan,
            )
            for _ in range(num_blocks)
        ])
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, padding=1)
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, padding=1)


class ScaleAblationMultiScaleDirectionalSSM(MultiScaleDirectionalSSM):
    """MS-ODSSM with configurable spatial scales and fusion.

    The full-resolution branch is always active. Disabled lower-resolution
    branches are removed from the module tree so parameter counts and compute
    reflect the actual ablation rather than a masked full model.
    """

    VALID_FUSIONS = {"none", "concat", "mean", "sum"}

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        use_half_scale=True,
        use_quarter_scale=True,
        scale_fusion="concat",
    ):
        super().__init__(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
        )

        self.use_half_scale = bool(use_half_scale)
        self.use_quarter_scale = bool(use_quarter_scale)
        self.scale_fusion = str(scale_fusion).lower()
        if self.scale_fusion not in self.VALID_FUSIONS:
            raise ValueError(
                f"scale_fusion must be one of {sorted(self.VALID_FUSIONS)}, "
                f"got {scale_fusion!r}."
            )

        self.num_scales = (
            1 + int(self.use_half_scale) + int(self.use_quarter_scale)
        )
        if self.scale_fusion == "none" and self.num_scales != 1:
            raise ValueError("scale_fusion='none' requires full resolution only.")
        if self.scale_fusion in {"mean", "sum"} and self.num_scales != 3:
            raise ValueError(
                f"scale_fusion={self.scale_fusion!r} requires all three scales."
            )
        if self.scale_fusion == "concat" and self.num_scales < 2:
            raise ValueError("Concatenation requires at least two scales.")

        if not self.use_half_scale:
            self.scale2 = None
            self.down2 = None
            self.router2 = None
            self.signal2 = None
        if not self.use_quarter_scale:
            self.scale4 = None
            self.down4 = None
            self.router4 = None
            self.signal4 = None

        self.fusion = (
            nn.Conv2d(dim * self.num_scales, dim, kernel_size=1)
            if self.scale_fusion == "concat"
            else None
        )

    @staticmethod
    def _upsample(feature, size):
        return F.interpolate(
            feature,
            size=size,
            mode="bilinear",
            align_corners=False,
        )

    def forward(
        self,
        x,
        orientation_weights,
        signal_gate,
        signal_source,
    ):
        h, w = x.shape[-2:]
        features = [self.scale1(x, orientation_weights, signal_gate)]

        if self.use_half_scale:
            x2 = self.down2(x)
            source2 = self._upsample(signal_source, x2.shape[-2:])
            f2 = self.scale2(
                x2,
                self.router2(x2),
                self.signal2(source2),
            )
            features.append(self._upsample(f2, (h, w)))

        if self.use_quarter_scale:
            x4 = self.down4(x)
            source4 = self._upsample(signal_source, x4.shape[-2:])
            f4 = self.scale4(
                x4,
                self.router4(x4),
                self.signal4(source4),
            )
            features.append(self._upsample(f4, (h, w)))

        if self.scale_fusion == "none":
            return features[0]
        if self.scale_fusion == "concat":
            return self.fusion(torch.cat(features, dim=1))

        stacked = torch.stack(features, dim=0)
        if self.scale_fusion == "mean":
            return stacked.mean(dim=0)
        return stacked.sum(dim=0)


@ARCH_REGISTRY.register()
class MicrosMambaSRScaleAblation(MicrosMambaSRAblation):
    """Final A2 model with scale/fusion ablation inside MS-ODSSM."""

    def __init__(
        self,
        num_in_ch=1,
        num_out_ch=1,
        num_feat=64,
        num_blocks=6,
        upscale=2,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        use_domain_condition=False,
        domain_id=0,
        img_range=1.0,
        use_half_scale=True,
        use_quarter_scale=True,
        scale_fusion="concat",
    ):
        super().__init__(
            num_in_ch=num_in_ch,
            num_out_ch=num_out_ch,
            num_feat=num_feat,
            num_blocks=num_blocks,
            upscale=upscale,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            min_signal_gate=min_signal_gate,
            use_domain_condition=use_domain_condition,
            domain_id=domain_id,
            img_range=img_range,
            use_directional_branch=False,
            use_multiscale_branch=True,
        )
        self.scale_configuration = {
            "full": True,
            "half": bool(use_half_scale),
            "quarter": bool(use_quarter_scale),
            "fusion": str(scale_fusion).lower(),
        }
        for block in self.body:
            block.multiscale_ssm = ScaleAblationMultiScaleDirectionalSSM(
                dim=num_feat,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                min_signal_gate=min_signal_gate,
                use_half_scale=use_half_scale,
                use_quarter_scale=use_quarter_scale,
                scale_fusion=scale_fusion,
            )
