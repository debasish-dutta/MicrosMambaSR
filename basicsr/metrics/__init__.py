from copy import deepcopy

from basicsr.utils.registry import METRIC_REGISTRY

from .niqe import calculate_niqe
from .psnr_ssim import calculate_psnr, calculate_ssim
from .rmse_metric import calculate_rmse
from .lpips_metric import calculate_lpips
from .microscopy_lpips import calculate_microscopy_lpips


__all__ = [
    "calculate_psnr",
    "calculate_ssim",
    "calculate_niqe",
    "calculate_rmse",
    "calculate_lpips",
    "calculate_microscopy_lpips",
]


def calculate_metric(data, opt):
    """Calculate a registered metric.

    Args:
        data (dict): Metric inputs, normally ``img`` and ``img2``.
        opt (dict): Metric configuration containing ``type``.
    """
    opt = deepcopy(opt)

    metric_type = opt.pop("type")
    opt.pop("better", None)

    metric_function = METRIC_REGISTRY.get(metric_type)

    return metric_function(**data, **opt)
