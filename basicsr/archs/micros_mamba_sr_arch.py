"""
MicrosMambaSR
=============

Final MicrosMambaSR (A2) for microscopy image super-resolution. Each block
combines a local spatial branch with a three-scale octo-directional state-space
module (MS-ODSSM). There is no separate single-scale directional branch.

Key ideas
---------
1. Local spatial feature extraction for fine microscopy detail.
2. Spatial orientation routing across horizontal, vertical, main-diagonal,
   and anti-diagonal orientation families.
3. Signal-significance gating using pre-normalization feature information.
4. True independent spatial sequence construction:
      horizontal      : each image row is one sequence
      vertical        : each image column is one sequence
      main diagonal   : each down-right diagonal is one sequence
      anti diagonal   : each down-left diagonal is one sequence
5. Bidirectional state-space processing with shared forward/backward Mamba
   parameters inside each orientation family.
6. Multi-scale directional processing at 1x, 1/2x, and 1/4x resolution.
7. Scale conditioning, with optional domain conditioning.
8. Spatially adaptive fusion of the local and multi-scale features.

The selective state-space computation itself is provided by mamba_ssm.Mamba.
This file only defines how 2-D microscopy features are organized into
meaningful spatial sequences before being passed to Mamba.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.archs.arch_util import Upsample
from basicsr.utils.registry import ARCH_REGISTRY


# -----------------------------------------------------------------------------
# Official Mamba implementation
# -----------------------------------------------------------------------------
# mamba_ssm.Mamba internally performs the selective state-space operation using
# the optimized kernels provided by the mamba-ssm package. We deliberately do
# not reimplement selective_scan_fn here; the architectural contribution is the
# microscopy-oriented 2-D sequence construction and routing around Mamba.
try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "MicrosMambaSR requires the 'mamba-ssm' package. "
        "Install a CUDA/PyTorch-compatible build of mamba-ssm before using "
        "this architecture."
    ) from exc


# =============================================================================
# Sequence utilities
# =============================================================================

def make_sequence_norm(dim):
    """Layer normalization for tensors in Mamba's expected [N, L, C] format."""
    return nn.LayerNorm(dim)


def pack_horizontal(x):
    """
    Pack a 2-D feature map into independent row sequences.

    Args:
        x: Tensor [B, C, H, W].

    Returns:
        Tensor [B*H, W, C].

    Each row is an independent Mamba sequence. Therefore, state propagation
    never crosses from the end of one image row into the beginning of another.
    """
    b, c, h, w = x.shape
    return (
        x.permute(0, 2, 3, 1)
        .contiguous()
        .view(b * h, w, c)
    )


def unpack_horizontal(sequence, b, c, h, w):
    """Restore packed row sequences [B*H, W, C] to [B, C, H, W]."""
    return (
        sequence.view(b, h, w, c)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def pack_vertical(x):
    """
    Pack a 2-D feature map into independent column sequences.

    Args:
        x: Tensor [B, C, H, W].

    Returns:
        Tensor [B*W, H, C].

    Each image column becomes an independent Mamba sequence.
    """
    b, c, h, w = x.shape
    return (
        x.permute(0, 3, 2, 1)
        .contiguous()
        .view(b * w, h, c)
    )


def unpack_vertical(sequence, b, c, h, w):
    """Restore packed column sequences [B*W, H, C] to [B, C, H, W]."""
    return (
        sequence.view(b, w, h, c)
        .permute(0, 3, 2, 1)
        .contiguous()
    )


def reverse_valid_prefix(sequence, lengths):
    """
    Reverse only the valid prefix of every padded sequence.

    Diagonal sequences have different lengths. They are stored with valid
    samples first and padding only at the end:

        [valid, valid, valid, PAD, PAD]

    A normal torch.flip would move padding to the beginning of the reversed
    sequence. For a causal SSM, those leading padding samples would alter the
    hidden state before the valid samples are processed.

    This function instead produces:

        [valid_reversed, valid_reversed, valid_reversed, PAD, PAD]

    so padding remains at the tail in both forward and backward passes.

    Args:
        sequence: Tensor [N, L, C].
        lengths:  Tensor [N] containing each sequence's valid length.

    Returns:
        Tensor [N, L, C].
    """
    n, max_len, c = sequence.shape

    positions = torch.arange(
        max_len,
        device=sequence.device,
        dtype=torch.long,
    ).unsqueeze(0).expand(n, -1)

    lengths = lengths.to(
        device=sequence.device,
        dtype=torch.long,
    )

    valid = positions < lengths.unsqueeze(1)

    # For a valid token at position p, gather token length-1-p.
    reversed_positions = lengths.unsqueeze(1) - 1 - positions

    # Padding positions remain where they are.
    gather_positions = torch.where(
        valid,
        reversed_positions,
        positions,
    ).clamp(min=0)

    gather_positions = gather_positions.unsqueeze(-1).expand(
        -1, -1, c
    )

    return torch.gather(
        sequence,
        dim=1,
        index=gather_positions,
    )


# =============================================================================
# Local spatial feature branch
# =============================================================================

class LocalSpatialFeatureBranch(nn.Module):
    """
    Lightweight local spatial feature enhancement.

    A depthwise 3x3 convolution captures local microscopy structure without
    heavy channel mixing. A pointwise 1x1 convolution then mixes channels.
    The residual connection preserves the original feature representation.
    """

    def __init__(self, dim):
        super().__init__()

        self.dwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim,
        )
        self.act = nn.GELU()
        self.pwconv = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
        )

    def forward(self, x):
        residual = x

        x = self.dwconv(x)
        x = self.act(x)
        x = self.pwconv(x)

        return residual + x


# =============================================================================
# Spatial orientation router
# =============================================================================

class SpatialOrientationRouter(nn.Module):
    """
    Predict spatially varying weights for four orientation families.

    Output channels:
        0 -> horizontal
        1 -> vertical
        2 -> main diagonal
        3 -> anti diagonal

    A softmax across the four channels ensures that the orientation weights
    sum to one at every spatial position.

    Note:
        This version retains the learned router from the current model. After
        correcting the actual directional scans, its learned maps should be
        re-evaluated before introducing stronger handcrafted directional cues.
    """

    def __init__(self, dim, hidden_dim=None):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = max(dim // 4, 16)

        self.extract = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
                groups=dim,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                hidden_dim,
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_dim,
                4,
                kernel_size=1,
            ),
        )

    def forward(self, x):
        logits = self.extract(x)
        return torch.softmax(logits, dim=1)


# =============================================================================
# Signal-significance estimator
# =============================================================================

class SignalSignificanceEstimator(nn.Module):
    """
    Estimate a soft spatial signal-significance map.

    The map is not a foreground/background segmentation mask. It determines
    how strongly local features are allowed to influence the directional
    state-space processing.

    Two cues are combined:
      1. learned local feature context;
      2. channel-averaged feature energy.

    The estimator should receive PRE-NORMALIZATION features so intensity- and
    energy-related information is not unnecessarily suppressed.

    Output:
        [B, 1, H, W] with values in [min_gate, 1].
    """

    def __init__(
        self,
        dim,
        hidden_dim=None,
        min_gate=0.1,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = max(dim // 4, 16)

        if not 0.0 <= min_gate < 1.0:
            raise ValueError(
                f"min_gate must lie in [0, 1), got {min_gate}."
            )

        self.min_gate = float(min_gate)

        self.feature_net = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
                groups=dim,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                hidden_dim,
                kernel_size=1,
            ),
            nn.GELU(),
        )

        # One extra channel is reserved for the normalized feature-energy cue.
        self.gate = nn.Conv2d(
            hidden_dim + 1,
            1,
            kernel_size=1,
        )

    def forward(self, x):
        learned_features = self.feature_net(x)

        # Channel-averaged magnitude gives a simple spatial signal-energy cue.
        energy = torch.mean(
            torch.abs(x),
            dim=1,
            keepdim=True,
        )

        # Per-sample spatial normalization keeps the energy cue in a stable
        # numerical range while preserving its relative spatial structure.
        energy_min = energy.amin(
            dim=(-2, -1),
            keepdim=True,
        )
        energy_max = energy.amax(
            dim=(-2, -1),
            keepdim=True,
        )

        energy = (
            energy - energy_min
        ) / (
            energy_max - energy_min + 1e-6
        )

        combined = torch.cat(
            [learned_features, energy],
            dim=1,
        )

        gate = torch.sigmoid(
            self.gate(combined)
        )

        # A non-zero floor prevents dark/weak regions from being completely
        # erased; they may still contain context or low-amplitude structure.
        return (
            self.min_gate
            + (1.0 - self.min_gate) * gate
        )


# =============================================================================
# Bidirectional Mamba sequence processor
# =============================================================================

class DirectionalMambaPair(nn.Module):
    """
    Bidirectional Mamba processor for one orientation family.

    Forward and backward traversals share the same Mamba parameters. This
    preserves parameter efficiency while allowing information propagation in
    both spatial directions.

    The input must already be organized as independent sequences:
        [N, L, C]

    For fixed-length rows/columns, backward processing uses torch.flip.
    For padded variable-length diagonals, a length-aware reversal keeps all
    padding at the sequence tail.
    """

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()

        self.norm = make_sequence_norm(dim)

        # Official mamba-ssm block. The package internally performs its
        # optimized selective state-space scan.
        self.ssm = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

    def forward(self, sequence, lengths=None):
        """
        Args:
            sequence: Tensor [N, L, C].
            lengths:
                Optional Tensor [N]. Required only for padded variable-length
                diagonal sequences.

        Returns:
            Bidirectionally processed Tensor [N, L, C].
        """
        sequence = self.norm(sequence)

        # Forward traversal.
        y_forward = self.ssm(sequence)

        # Construct the reverse traversal without allowing diagonal padding to
        # become a prefix of the sequence.
        if lengths is None:
            reverse_sequence = torch.flip(
                sequence,
                dims=[1],
            )
        else:
            reverse_sequence = reverse_valid_prefix(
                sequence,
                lengths,
            )

        y_backward = self.ssm(
            reverse_sequence
        )

        # Restore backward output to the original spatial ordering.
        if lengths is None:
            y_backward = torch.flip(
                y_backward,
                dims=[1],
            )
        else:
            y_backward = reverse_valid_prefix(
                y_backward,
                lengths,
            )

        return 0.5 * (
            y_forward + y_backward
        )


# =============================================================================
# True eight-direction spatial Mamba module
# =============================================================================

class MultiDirectionalSSM(nn.Module):
    """
    Four orientation-specific bidirectional Mamba branches.

    Orientation families:
        horizontal      : left -> right and right -> left
        vertical        : top -> bottom and bottom -> top
        main diagonal   : top-left -> bottom-right and reverse
        anti diagonal   : top-right -> bottom-left and reverse

    Therefore, four bidirectional orientation families correspond to eight
    spatial propagation directions.

    Crucially, rows, columns, and diagonals are treated as INDEPENDENT Mamba
    sequences. Hidden state is never allowed to leak from one row/column/
    diagonal into an unrelated one.
    """

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()

        self.horizontal = DirectionalMambaPair(
            dim,
            d_state,
            d_conv,
            expand,
        )
        self.vertical = DirectionalMambaPair(
            dim,
            d_state,
            d_conv,
            expand,
        )
        self.diagonal = DirectionalMambaPair(
            dim,
            d_state,
            d_conv,
            expand,
        )
        self.anti_diagonal = DirectionalMambaPair(
            dim,
            d_state,
            d_conv,
            expand,
        )

        # Dynamic diagonal layouts depend on feature-map size and device.
        # They are cached outside the state_dict because they are not model
        # parameters and can always be regenerated.
        self._diagonal_layout_cache = {}

    # -------------------------------------------------------------------------
    # Diagonal layout construction
    # -------------------------------------------------------------------------

    @staticmethod
    def _build_diagonal_layout(h, w, anti_diagonal=False):
        """
        Build padded flat-index tables for one diagonal orientation.

        Every pixel belongs to exactly one sequence. Valid indices are always
        stored at the beginning of a sequence and padding is only appended at
        the end. This layout is important for correct causal Mamba processing.

        Returns:
            index_map: [num_diagonals, max_length], padded with -1.
            lengths:   [num_diagonals].
        """
        diagonals = []

        if not anti_diagonal:
            # Main diagonals: ↘
            # Start on the top row.
            for start_col in range(w):
                coords = []
                row, col = 0, start_col

                while row < h and col < w:
                    coords.append(row * w + col)
                    row += 1
                    col += 1

                diagonals.append(coords)

            # Continue from the left border, excluding (0, 0).
            for start_row in range(1, h):
                coords = []
                row, col = start_row, 0

                while row < h and col < w:
                    coords.append(row * w + col)
                    row += 1
                    col += 1

                diagonals.append(coords)

        else:
            # Anti diagonals: ↙
            # Start on the top row.
            for start_col in range(w):
                coords = []
                row, col = 0, start_col

                while row < h and col >= 0:
                    coords.append(row * w + col)
                    row += 1
                    col -= 1

                diagonals.append(coords)

            # Continue from the right border, excluding (0, W-1).
            for start_row in range(1, h):
                coords = []
                row, col = start_row, w - 1

                while row < h and col >= 0:
                    coords.append(row * w + col)
                    row += 1
                    col -= 1

                diagonals.append(coords)

        lengths = torch.tensor(
            [len(coords) for coords in diagonals],
            dtype=torch.long,
        )

        max_length = int(lengths.max().item())

        index_map = torch.full(
            (len(diagonals), max_length),
            fill_value=-1,
            dtype=torch.long,
        )

        for diagonal_idx, coords in enumerate(diagonals):
            index_map[
                diagonal_idx,
                :len(coords)
            ] = torch.tensor(
                coords,
                dtype=torch.long,
            )

        return index_map, lengths

    def _get_diagonal_layout(
        self,
        h,
        w,
        device,
        anti_diagonal=False,
    ):
        """
        Return a device-resident diagonal layout, creating it only once for a
        given shape/device/orientation combination.
        """
        device_index = (
            device.index
            if device.index is not None
            else -1
        )

        cache_key = (
            h,
            w,
            device.type,
            device_index,
            bool(anti_diagonal),
        )

        if cache_key not in self._diagonal_layout_cache:
            index_map, lengths = self._build_diagonal_layout(
                h,
                w,
                anti_diagonal=anti_diagonal,
            )

            self._diagonal_layout_cache[
                cache_key
            ] = (
                index_map.to(device=device),
                lengths.to(device=device),
            )

        return self._diagonal_layout_cache[
            cache_key
        ]

    # -------------------------------------------------------------------------
    # Diagonal packing / restoration
    # -------------------------------------------------------------------------

    def _pack_diagonal(
        self,
        x,
        anti_diagonal=False,
    ):
        """
        Pack all diagonals into one padded Mamba batch.

        Args:
            x: Tensor [B, C, H, W].

        Returns:
            sequence:
                [B*num_diagonals, max_diagonal_length, C]
            sequence_lengths:
                [B*num_diagonals]
            layout:
                tuple required for spatial restoration.

        Padding is always at the tail. Because Mamba is causal along the
        sequence dimension, tail padding cannot influence earlier valid
        outputs. The backward traversal uses reverse_valid_prefix() so this
        property remains true in the reverse direction as well.
        """
        b, c, h, w = x.shape

        index_map, lengths = self._get_diagonal_layout(
            h,
            w,
            x.device,
            anti_diagonal=anti_diagonal,
        )

        num_diagonals, max_length = index_map.shape
        valid_mask = index_map >= 0

        # Replace -1 only for safe gather. Invalid values are explicitly
        # zeroed immediately afterwards.
        safe_indices = index_map.clamp(min=0)

        # [B, H*W, C]
        flat = (
            x.flatten(2)
            .transpose(1, 2)
            .contiguous()
        )

        # Advanced indexing gathers all diagonal locations simultaneously:
        # [B, D, L, C].
        packed = flat[
            :,
            safe_indices,
            :
        ]

        packed = packed * valid_mask[
            None, :, :, None
        ].to(dtype=packed.dtype)

        packed = packed.reshape(
            b * num_diagonals,
            max_length,
            c,
        )

        # Batch order after reshape is:
        # b0:d0...dD, b1:d0...dD, ...
        sequence_lengths = lengths.repeat(b)

        layout = (
            index_map,
            valid_mask,
            b,
            c,
            h,
            w,
        )

        return (
            packed,
            sequence_lengths,
            layout,
        )

    @staticmethod
    def _unpack_diagonal(
        sequence,
        layout,
    ):
        """
        Scatter processed diagonal sequences back to [B, C, H, W].

        Only valid diagonal positions are written; padded sequence outputs are
        discarded completely.
        """
        (
            index_map,
            valid_mask,
            b,
            c,
            h,
            w,
        ) = layout

        num_diagonals, max_length = index_map.shape

        sequence = sequence.view(
            b,
            num_diagonals,
            max_length,
            c,
        )

        mask_flat = valid_mask.reshape(-1)
        spatial_indices = index_map.reshape(-1)[
            mask_flat
        ]

        values = sequence.reshape(
            b,
            num_diagonals * max_length,
            c,
        )[:, mask_flat, :]

        # Each pixel appears exactly once in one diagonal family, so scatter is
        # unambiguous and remains differentiable with respect to `values`.
        scatter_index = spatial_indices.view(
            1, -1, 1
        ).expand(
            b, -1, c
        )

        flat_output = torch.zeros(
            b,
            h * w,
            c,
            device=sequence.device,
            dtype=sequence.dtype,
        )

        flat_output = flat_output.scatter(
            dim=1,
            index=scatter_index,
            src=values,
        )

        return (
            flat_output.transpose(1, 2)
            .contiguous()
            .view(b, c, h, w)
        )

    # -------------------------------------------------------------------------
    # Orientation-specific branches
    # -------------------------------------------------------------------------

    def _run_horizontal(self, x):
        b, c, h, w = x.shape

        sequence = pack_horizontal(x)
        sequence = self.horizontal(sequence)

        return unpack_horizontal(
            sequence,
            b,
            c,
            h,
            w,
        )

    def _run_vertical(self, x):
        b, c, h, w = x.shape

        sequence = pack_vertical(x)
        sequence = self.vertical(sequence)

        return unpack_vertical(
            sequence,
            b,
            c,
            h,
            w,
        )

    def _run_diagonal(
        self,
        x,
        ssm,
        anti_diagonal=False,
    ):
        sequence, lengths, layout = self._pack_diagonal(
            x,
            anti_diagonal=anti_diagonal,
        )

        sequence = ssm(
            sequence,
            lengths=lengths,
        )

        return self._unpack_diagonal(
            sequence,
            layout,
        )

    def forward(
        self,
        x,
        orientation_weights,
        signal_gate,
    ):
        """
        Args:
            x:
                Normalized feature map [B, C, H, W].
            orientation_weights:
                Router output [B, 4, H, W].
            signal_gate:
                Signal-significance map [B, 1, H, W].

        Returns:
            Orientation-routed directional feature [B, C, H, W].
        """
        if orientation_weights.shape[1] != 4:
            raise ValueError(
                "orientation_weights must have four channels "
                "(horizontal, vertical, diagonal, anti-diagonal)."
            )

        # Signal significance modulates what enters every spatial SSM branch.
        # This is intentionally applied before sequence packing so the same
        # spatial gate is preserved across all traversal orientations.
        x_signal = x * signal_gate

        # Four orientation families, each bidirectional inside its Mamba pair.
        f_horizontal = self._run_horizontal(
            x_signal
        )
        f_vertical = self._run_vertical(
            x_signal
        )
        f_diagonal = self._run_diagonal(
            x_signal,
            self.diagonal,
            anti_diagonal=False,
        )
        f_anti_diagonal = self._run_diagonal(
            x_signal,
            self.anti_diagonal,
            anti_diagonal=True,
        )

        # Spatially adaptive orientation routing.
        a_h = orientation_weights[:, 0:1]
        a_v = orientation_weights[:, 1:2]
        a_d = orientation_weights[:, 2:3]
        a_ad = orientation_weights[:, 3:4]

        return (
            a_h * f_horizontal
            + a_v * f_vertical
            + a_d * f_diagonal
            + a_ad * f_anti_diagonal
        )


# =============================================================================
# Multi-scale directional SSM
# =============================================================================

class MultiScaleDirectionalSSM(nn.Module):
    """
    Directional Mamba processing at three spatial scales.

        1x   : fine structures and local high-frequency detail
        1/2x : intermediate spatial context
        1/4x : broader cellular/contextual information

    Directional processing at every scale uses the same true independent
    row/column/diagonal sequence construction defined above.

    `signal_source` is kept separate from the normalized SSM feature so the
    lower-scale signal estimators can also use pre-normalization information.
    """

    def __init__(
        self,
        dim,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
    ):
        super().__init__()

        self.scale1 = MultiDirectionalSSM(
            dim,
            d_state,
            d_conv,
            expand,
        )
        self.scale2 = MultiDirectionalSSM(
            dim,
            d_state,
            d_conv,
            expand,
        )
        self.scale4 = MultiDirectionalSSM(
            dim,
            d_state,
            d_conv,
            expand,
        )

        # Lightweight downsampling for the SSM feature branches.
        self.down2 = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=dim,
        )

        self.down4 = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=dim,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )

        # Each lower-resolution scale receives its own spatial router because
        # dominant structure can change with receptive-field scale.
        self.router2 = SpatialOrientationRouter(dim)
        self.router4 = SpatialOrientationRouter(dim)

        self.signal2 = SignalSignificanceEstimator(
            dim,
            min_gate=min_signal_gate,
        )
        self.signal4 = SignalSignificanceEstimator(
            dim,
            min_gate=min_signal_gate,
        )

        self.fusion = nn.Conv2d(
            dim * 3,
            dim,
            kernel_size=1,
        )

    def forward(
        self,
        x,
        orientation_weights,
        signal_gate,
        signal_source,
    ):
        """
        Args:
            x:
                Normalized feature [B, C, H, W] used for SSM processing.
            orientation_weights:
                Full-resolution orientation router output.
            signal_gate:
                Full-resolution gate estimated from pre-normalization features.
            signal_source:
                Pre-normalization feature [B, C, H, W], used to estimate
                lower-scale signal maps.

        Returns:
            Fused multi-scale directional feature [B, C, H, W].
        """
        h, w = x.shape[-2:]

        # ---------------------------------------------------------------------
        # Full resolution
        # ---------------------------------------------------------------------
        f1 = self.scale1(
            x,
            orientation_weights,
            signal_gate,
        )

        # ---------------------------------------------------------------------
        # Half resolution
        # ---------------------------------------------------------------------
        x2 = self.down2(x)

        # Preserve the pre-normalization signal cue at this scale. Interpolation
        # is used only for the signal-estimation source, not for SSM features.
        signal_source2 = F.interpolate(
            signal_source,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        weights2 = self.router2(x2)
        gate2 = self.signal2(
            signal_source2
        )

        f2 = self.scale2(
            x2,
            weights2,
            gate2,
        )

        f2 = F.interpolate(
            f2,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        # ---------------------------------------------------------------------
        # Quarter resolution
        # ---------------------------------------------------------------------
        x4 = self.down4(x)

        signal_source4 = F.interpolate(
            signal_source,
            size=x4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        weights4 = self.router4(x4)
        gate4 = self.signal4(
            signal_source4
        )

        f4 = self.scale4(
            x4,
            weights4,
            gate4,
        )

        f4 = F.interpolate(
            f4,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        # ---------------------------------------------------------------------
        # Multi-scale fusion
        # ---------------------------------------------------------------------
        return self.fusion(
            torch.cat(
                [f1, f2, f4],
                dim=1,
            )
        )


# =============================================================================
# Scale / domain conditioning
# =============================================================================

class ScaleDomainConditioning(nn.Module):
    """
    Lightweight FiLM-like feature conditioning.

    Supported SR scales:
        x2 -> scale ID 0
        x4 -> scale ID 1
        x8 -> scale ID 2

    Optional domain IDs:
        BioSR     -> 0
        SR-CACO2  -> 1

    Domain conditioning is disabled by default. This keeps the architecture
    usable without making cross-domain labels a mandatory part of training.
    """

    SCALE_IDS = {
        2: 0,
        4: 1,
        8: 2,
    }

    def __init__(
        self,
        dim,
        upscale,
        num_domains=2,
        use_domain_condition=False,
        domain_id=0,
    ):
        super().__init__()

        if upscale not in self.SCALE_IDS:
            raise ValueError(
                f"Supported scales are x2/x4/x8, got x{upscale}."
            )

        self.scale_id = self.SCALE_IDS[
            upscale
        ]
        self.use_domain_condition = (
            use_domain_condition
        )
        self.domain_id = int(domain_id)

        self.scale_embedding = nn.Embedding(
            3,
            dim,
        )

        if use_domain_condition:
            self.domain_embedding = nn.Embedding(
                num_domains,
                dim,
            )

        conditioning_dim = (
            dim * 2
            if use_domain_condition
            else dim
        )

        self.modulator = nn.Sequential(
            nn.Linear(
                conditioning_dim,
                dim,
            ),
            nn.GELU(),
            nn.Linear(
                dim,
                dim * 2,
            ),
        )

    def forward(self, x):
        b = x.shape[0]

        scale_ids = torch.full(
            (b,),
            self.scale_id,
            device=x.device,
            dtype=torch.long,
        )

        scale_code = self.scale_embedding(
            scale_ids
        )

        if self.use_domain_condition:
            domain_ids = torch.full(
                (b,),
                self.domain_id,
                device=x.device,
                dtype=torch.long,
            )

            domain_code = self.domain_embedding(
                domain_ids
            )

            code = torch.cat(
                [scale_code, domain_code],
                dim=-1,
            )
        else:
            code = scale_code

        gamma_beta = self.modulator(
            code
        )
        gamma, beta = gamma_beta.chunk(
            2,
            dim=-1,
        )

        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]

        return (
            x * (1.0 + gamma)
            + beta
        )


# =============================================================================
# Adaptive branch fusion
# =============================================================================

class LocalMultiscaleFusion(nn.Module):
    """Spatially adaptive two-branch fusion for the final A2 block."""

    def __init__(self, dim):
        super().__init__()

        self.gate_generator = nn.Sequential(
            nn.Conv2d(2 * dim, dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim, 2, kernel_size=1),
        )
        self.projection = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, local_feature, multiscale_feature):
        features = (local_feature, multiscale_feature)
        gates = torch.softmax(
            self.gate_generator(torch.cat(features, dim=1)), dim=1
        )
        fused = sum(
            gates[:, i : i + 1] * feature
            for i, feature in enumerate(features)
        )
        return self.projection(fused)


# =============================================================================
# MicrosMamba block
# =============================================================================

class MicrosMambaBlock(nn.Module):
    """Residual A2 block: local features + conditioned MS-ODSSM features."""

    def __init__(
        self,
        dim,
        upscale,
        d_state=16,
        d_conv=4,
        expand=2,
        min_signal_gate=0.1,
        use_domain_condition=False,
        domain_id=0,
    ):
        super().__init__()

        # GroupNorm over all channels acts as a stable image-feature
        # normalization while preserving the original tensor layout.
        self.norm = nn.GroupNorm(
            1,
            dim,
        )

        self.local_branch = (
            LocalSpatialFeatureBranch(dim)
        )

        self.orientation_router = (
            SpatialOrientationRouter(dim)
        )

        self.signal_estimator = (
            SignalSignificanceEstimator(
                dim,
                min_gate=min_signal_gate,
            )
        )

        self.multiscale_ssm = (
            MultiScaleDirectionalSSM(
                dim,
                d_state,
                d_conv,
                expand,
                min_signal_gate=min_signal_gate,
            )
        )

        self.conditioning = (
            ScaleDomainConditioning(
                dim,
                upscale=upscale,
                use_domain_condition=use_domain_condition,
                domain_id=domain_id,
            )
        )

        self.fusion = LocalMultiscaleFusion(dim)

    def forward(self, x):
        residual = x

        # Normalized feature is used by local/router/SSM branches.
        f = self.norm(x)

        # Local short-range spatial information.
        f_local = self.local_branch(f)

        # Spatial weights over H/V/main-diagonal/anti-diagonal families.
        orientation_weights = (
            self.orientation_router(f)
        )

        # IMPORTANT:
        # The signal estimator receives the PRE-NORMALIZATION feature `x`.
        # This retains relative intensity/energy cues that normalization could
        # otherwise suppress.
        signal_gate = self.signal_estimator(
            x
        )

        # Cache maps for analysis/visualization. Detaching avoids retaining the
        # complete autograd graph after the forward pass.
        self.last_orientation_weights = (
            orientation_weights.detach()
        )
        self.last_signal_gate = (
            signal_gate.detach()
        )

        # MS-ODSSM keeps all four bidirectional orientation families at
        # each scale, including the full-resolution path within this branch.
        f_multiscale = self.multiscale_ssm(
            f,
            orientation_weights,
            signal_gate,
            signal_source=x,
        )

        # Scale modulation (with optional domain conditioning) precedes fusion.
        f_multiscale = self.conditioning(
            f_multiscale
        )

        out = self.fusion(
            f_local,
            f_multiscale,
        )

        return residual + out


# =============================================================================
# Full MicrosMambaSR network
# =============================================================================

@ARCH_REGISTRY.register()
class MicrosMambaSR(nn.Module):
    """
    Final MicrosMambaSR: local features and multi-scale octo-directional SSMs.

    The network is designed primarily for single-channel microscopy images,
    although the input/output channel counts remain configurable.
    Its parameter paths match the trained A2 model; the network and its
    blocks do not depend on the ablation module.

    Supported upscaling factors:
        x2, x4, x8

    Architecture:
        LR image
          -> shallow 3x3 convolution
          -> N MicrosMamba blocks
          -> 3x3 body projection
          -> long residual connection
          -> BasicSR pixel-shuffle upsampling
          -> final 3x3 reconstruction convolution
          -> SR image
    """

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
    ):
        super().__init__()

        if upscale not in (2, 4, 8):
            raise ValueError(
                "MicrosMambaSR supports only x2, x4, and x8 "
                f"super-resolution. Got x{upscale}."
            )

        if num_blocks < 1:
            raise ValueError(
                "num_blocks must be >= 1."
            )

        self.upscale = int(upscale)
        self.img_range = float(img_range)

        # ---------------------------------------------------------------------
        # Shallow feature extraction
        # ---------------------------------------------------------------------
        self.conv_first = nn.Conv2d(
            num_in_ch,
            num_feat,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        # ---------------------------------------------------------------------
        # MicrosMamba backbone
        # ---------------------------------------------------------------------
        self.body = nn.ModuleList(
            [
                MicrosMambaBlock(
                    dim=num_feat,
                    upscale=upscale,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    min_signal_gate=min_signal_gate,
                    use_domain_condition=use_domain_condition,
                    domain_id=domain_id,
                )
                for _ in range(num_blocks)
            ]
        )

        self.conv_after_body = nn.Conv2d(
            num_feat,
            num_feat,
            kernel_size=3,
            padding=1,
        )

        # ---------------------------------------------------------------------
        # SR reconstruction
        # ---------------------------------------------------------------------
        self.upsample = Upsample(
            upscale,
            num_feat,
        )

        self.conv_last = nn.Conv2d(
            num_feat,
            num_out_ch,
            kernel_size=3,
            padding=1,
        )

    def get_attention_maps(
        self,
        block_idx=-1,
    ):
        """
        Return the cached full-resolution signal and orientation maps from one
        MicrosMamba block.

        A forward pass must be executed before this method is called.

        Args:
            block_idx:
                Block index to inspect. -1 selects the final block.

        Returns:
            Dictionary containing:
                signal
                horizontal
                vertical
                diagonal
                anti_diagonal
        """
        if not (
            -len(self.body)
            <= block_idx
            < len(self.body)
        ):
            raise IndexError(
                f"block_idx={block_idx} is invalid for "
                f"{len(self.body)} MicrosMamba blocks."
            )

        block = self.body[block_idx]

        if (
            not hasattr(
                block,
                "last_signal_gate",
            )
            or not hasattr(
                block,
                "last_orientation_weights",
            )
        ):
            raise RuntimeError(
                "No routing maps are available yet. Run a forward pass "
                "before calling get_attention_maps()."
            )

        orientation = (
            block.last_orientation_weights
        )
        signal = block.last_signal_gate

        return {
            "signal": signal,
            "horizontal": orientation[:, 0:1],
            "vertical": orientation[:, 1:2],
            "diagonal": orientation[:, 2:3],
            "anti_diagonal": orientation[:, 3:4],
        }

    def forward(self, x):
        # Keep the original input/output range convention used by the model.
        x = x * self.img_range

        # Shallow feature embedding.
        shallow = self.conv_first(x)

        # Deep MicrosMamba feature extraction.
        body = shallow
        for block in self.body:
            body = block(body)

        body = self.conv_after_body(
            body
        )

        # Long residual path stabilizes deep feature learning and allows the
        # backbone to focus on residual information useful for reconstruction.
        body = body + shallow

        # Pixel-shuffle reconstruction supplied by BasicSR.
        out = self.upsample(body)
        out = self.conv_last(out)

        return out / self.img_range
