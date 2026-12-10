import lpips
import torch
import numpy as np

from basicsr.utils.registry import METRIC_REGISTRY

_lpips_model = lpips.LPIPS(net="alex")


@METRIC_REGISTRY.register()
def calculate_lpips(img, img2, **kwargs):

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img2.ndim == 2:
        img2 = np.stack([img2] * 3, axis=-1)

    t1 = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0)

    t1 = t1 * 2 - 1
    t2 = t2 * 2 - 1

    return _lpips_model(t1, t2).item()
