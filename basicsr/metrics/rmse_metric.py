import numpy as np

from basicsr.utils.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register()
def calculate_rmse(img, img2, crop_border=0, **kwargs):
    """
    Calculate RMSE.

    Args:
        img (ndarray): SR image.
        img2 (ndarray): GT image.
        crop_border (int): Crop border.

    Returns:
        float: RMSE value.
    """

    if crop_border != 0:
        img = img[
            crop_border:-crop_border,
            crop_border:-crop_border,
            ...
        ]
        img2 = img2[
            crop_border:-crop_border,
            crop_border:-crop_border,
            ...
        ]

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    mse = np.mean((img - img2) ** 2)

    return np.sqrt(mse)
