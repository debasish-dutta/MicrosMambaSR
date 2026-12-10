
"""Reusable building blocks for SPA-MambaSR.

Only the final network in spa_mamba_sr_arch.py is registered with BasicSR.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError("SPA-MambaSR requires the mamba-ssm package.") from exc


def make_sequence_norm(dim):
    """Layer normalization for Mamba sequences stored as [N, L, C]."""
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

class AdaptiveFusion(nn.Module):
    """
    Spatially adaptive fusion of three complementary feature branches:

        local feature
        directional feature
        multi-scale directional feature

    Three softmax gates are generated at every spatial position. This allows
    the network to vary the relative contribution of each branch locally.
    """

    def __init__(self, dim):
        super().__init__()

        self.gate_generator = nn.Sequential(
            nn.Conv2d(
                dim * 3,
                dim,
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                3,
                kernel_size=1,
            ),
        )

        self.projection = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
        )

    def forward(
        self,
        local_feature,
        directional_feature,
        multiscale_feature,
    ):
        combined = torch.cat(
            [
                local_feature,
                directional_feature,
                multiscale_feature,
            ],
            dim=1,
        )

        gates = torch.softmax(
            self.gate_generator(combined),
            dim=1,
        )

        g_local = gates[:, 0:1]
        g_directional = gates[:, 1:2]
        g_multiscale = gates[:, 2:3]

        fused = (
            g_local * local_feature
            + g_directional * directional_feature
            + g_multiscale * multiscale_feature
        )

        return self.projection(fused)

# =============================================================================
# Scale-only conditioning (no microscope/domain identity)
# =============================================================================

class ScaleConditioning(nn.Module):
    """FiLM-like scale conditioning for x2/x4/x8 SR."""
    SCALE_IDS = {2: 0, 4: 1, 8: 2}

    def __init__(self, dim, upscale):
        super().__init__()
        if upscale not in self.SCALE_IDS:
            raise ValueError(f"Supported scales are x2/x4/x8, got x{upscale}.")
        self.scale_id = self.SCALE_IDS[upscale]
        self.embedding = nn.Embedding(3, dim)
        self.modulator = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim * 2),
        )

    def forward(self, x):
        b = x.shape[0]
        ids = torch.full((b,), self.scale_id, device=x.device, dtype=torch.long)
        code = self.embedding(ids)
        gamma, beta = self.modulator(code).chunk(2, dim=-1)
        return x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


# =============================================================================
# Spatially varying PSF estimation
# =============================================================================

class SpatialPSFGenerator(nn.Module):
    """Generate normalized local elliptical-Gaussian PSFs from parameter maps.

    Parameters per coarse-grid location:
      sigma_x, sigma_y, theta, dx, dy

    Output shape: [B, Gh, Gw, K, K].
    """

    def __init__(self, kernel_size=9):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and >= 3.")
        self.kernel_size = int(kernel_size)
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", xx, persistent=False)
        self.register_buffer("grid_y", yy, persistent=False)

    def forward(self, sigma_x, sigma_y, theta, dx, dy):
        # [B,1,Gh,Gw] -> [B,1,Gh,Gw,1,1]
        sx = sigma_x[..., None, None]
        sy = sigma_y[..., None, None]
        th = theta[..., None, None]
        dx = dx[..., None, None]
        dy = dy[..., None, None]
        x = self.grid_x[None, None, None, None, :, :] - dx
        y = self.grid_y[None, None, None, None, :, :] - dy
        ct, st = torch.cos(th), torch.sin(th)
        xr = ct * x + st * y
        yr = -st * x + ct * y
        kernel = torch.exp(-0.5 * ((xr / sx).square() + (yr / sy).square()))
        kernel = kernel / (kernel.sum(dim=(-2, -1), keepdim=True) + 1e-8)
        return kernel[:, 0]


class SpatialPSFEstimator(nn.Module):
    """Estimate a spatial PSF field directly from each LR microscopy image.

    The estimator is system-independent: no microscope/domain ID is supplied.
    It fuses raw LR evidence with shallow features, predicts physically
    interpretable PSF parameters on a coarse grid, and derives the block
    conditioning map only from those PSF parameters.
    """

    def __init__(
        self, num_in_ch, dim, psf_dim=32, psf_grid_size=8,
        psf_kernel_size=9, hidden_dim=None, sigma_min=0.6,
        sigma_max=3.0, max_shift=1.0,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(dim // 2, 16)
        self.psf_grid_size = int(psf_grid_size)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.max_shift = float(max_shift)

        self.image_encoder = nn.Sequential(
            nn.Conv2d(num_in_ch, hidden_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 1), nn.GELU(),
        )
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.GELU(),
            nn.Conv2d(dim, hidden_dim, 1), nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1), nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1), nn.GELU(),
        )
        self.param_head = nn.Conv2d(hidden_dim, 5, 1)
        self.embedding_head = nn.Sequential(
            nn.Conv2d(5, psf_dim, 1), nn.GELU(),
            nn.Conv2d(psf_dim, psf_dim, 3, padding=1),
        )
        self.generator = SpatialPSFGenerator(psf_kernel_size)

    def _constrain(self, raw):
        sigma_range = self.sigma_max - self.sigma_min
        sx = self.sigma_min + sigma_range * torch.sigmoid(raw[:, 0:1])
        sy = self.sigma_min + sigma_range * torch.sigmoid(raw[:, 1:2])
        theta = 0.5 * math.pi * torch.tanh(raw[:, 2:3])
        dx = self.max_shift * torch.tanh(raw[:, 3:4])
        dy = self.max_shift * torch.tanh(raw[:, 4:5])
        params = torch.cat([sx, sy, theta, dx, dy], dim=1)
        return params, sx, sy, theta, dx, dy

    def forward(self, lr_image, shallow_feature):
        fi = self.image_encoder(lr_image)
        ff = self.feature_encoder(shallow_feature)
        if fi.shape[-2:] != ff.shape[-2:]:
            fi = F.interpolate(fi, size=ff.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fusion(torch.cat([fi, ff], dim=1))
        fused = F.adaptive_avg_pool2d(
            fused, (self.psf_grid_size, self.psf_grid_size)
        )
        raw = self.param_head(fused)
        params, sx, sy, theta, dx, dy = self._constrain(raw)
        kernels = self.generator(sx, sy, theta, dx, dy)
        embedding = self.embedding_head(params)
        return {"params": params, "kernels": kernels, "embedding": embedding}


class SpatialPSFModulation(nn.Module):
    """Spatial FiLM conditioning of directional features using local PSF cues."""

    def __init__(self, dim, psf_dim):
        super().__init__()
        self.directional = nn.Sequential(
            nn.Conv2d(psf_dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim * 2, 1)
        )
        self.multiscale = nn.Sequential(
            nn.Conv2d(psf_dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim * 2, 1)
        )
        nn.init.zeros_(self.directional[-1].weight); nn.init.zeros_(self.directional[-1].bias)
        nn.init.zeros_(self.multiscale[-1].weight); nn.init.zeros_(self.multiscale[-1].bias)

    @staticmethod
    def _apply_modulation(feature, gamma_beta):
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return feature * (1.0 + gamma) + beta

    def forward(self, directional_feature, multiscale_feature, psf_embedding):
        z = F.interpolate(
            psf_embedding, size=directional_feature.shape[-2:],
            mode="bilinear", align_corners=False
        )
        return (
            self._apply_modulation(directional_feature, self.directional(z)),
            self._apply_modulation(multiscale_feature, self.multiscale(z)),
        )


class SPAMambaBlock(nn.Module):
    """Core Spatial PSF-Adaptive eight-direction MicrosMamba block."""

    def __init__(
        self, dim, upscale, psf_dim, d_state=16, d_conv=4,
        expand=2, min_signal_gate=0.1,
    ):
        super().__init__()
        self.norm = nn.GroupNorm(1, dim)
        self.local_branch = LocalSpatialFeatureBranch(dim)
        self.orientation_router = SpatialOrientationRouter(dim)
        self.signal_estimator = SignalSignificanceEstimator(dim, min_gate=min_signal_gate)
        self.directional_ssm = MultiDirectionalSSM(dim, d_state, d_conv, expand)
        self.multiscale_ssm = MultiScaleDirectionalSSM(
            dim, d_state, d_conv, expand, min_signal_gate
        )
        self.scale_conditioning = ScaleConditioning(dim, upscale)
        self.psf_modulation = SpatialPSFModulation(dim, psf_dim)
        self.fusion = AdaptiveFusion(dim)

    def forward(self, x, psf_embedding):
        residual = x
        f = self.norm(x)
        f_local = self.local_branch(f)
        orientation = self.orientation_router(f)
        signal = self.signal_estimator(x)  # pre-normalization feature
        self.last_orientation_weights = orientation.detach()
        self.last_signal_gate = signal.detach()

        f_dir = self.directional_ssm(f, orientation, signal)
        f_ms = self.multiscale_ssm(f, orientation, signal, signal_source=x)
        f_dir = self.scale_conditioning(f_dir)
        f_ms = self.scale_conditioning(f_ms)
        f_dir, f_ms = self.psf_modulation(f_dir, f_ms, psf_embedding)
        return residual + self.fusion(f_local, f_dir, f_ms)


def apply_spatial_psf(image, kernel_grid, padding_mode="reflect"):
    """Apply a coarse spatially varying PSF grid to an image.

    Intended mainly for degradation-consistency training. To control memory,
    apply this to grayscale LR-resolution images rather than large feature maps.
    """
    b, c, h, w = image.shape
    _, gh, gw, k, _ = kernel_grid.shape
    kernels = kernel_grid.reshape(b, gh, gw, k * k).permute(0, 3, 1, 2).contiguous()
    kernels = F.interpolate(kernels, size=(h, w), mode="bilinear", align_corners=False)
    kernels = kernels.clamp_min(0.0)
    kernels = kernels / (kernels.sum(dim=1, keepdim=True) + 1e-8)
    pad = k // 2
    if padding_mode == "reflect" and (h <= pad or w <= pad):
        padding_mode = "replicate"
    padded = F.pad(image, (pad, pad, pad, pad), mode=padding_mode)
    patches = F.unfold(padded, kernel_size=k, padding=0)
    patches = patches.view(b, c, k * k, h * w)
    weights = kernels.view(b, 1, k * k, h * w)
    return (patches * weights).sum(dim=2).view(b, c, h, w)
