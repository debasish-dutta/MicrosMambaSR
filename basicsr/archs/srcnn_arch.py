import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class SRCNN(nn.Module):
    """SRCNN for paired single-image super-resolution.

    The LR input is first bicubically upscaled, then refined using
    three convolution layers.
    """

    def __init__(
        self,
        num_in_ch: int = 1,
        num_out_ch: int = 1,
        num_feat: int = 64,
        upscale: int = 2,
    ) -> None:
        super().__init__()

        self.upscale = int(upscale)

        self.conv1 = nn.Conv2d(
            num_in_ch,
            num_feat,
            kernel_size=9,
            stride=1,
            padding=4,
        )

        self.conv2 = nn.Conv2d(
            num_feat,
            num_feat // 2,
            kernel_size=5,
            stride=1,
            padding=2,
        )

        self.conv3 = nn.Conv2d(
            num_feat // 2,
            num_out_ch,
            kernel_size=5,
            stride=1,
            padding=2,
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.001,
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x,
            scale_factor=self.upscale,
            mode="bicubic",
            align_corners=False,
        )

        x = F.relu(self.conv1(x), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        x = self.conv3(x)

        return x
