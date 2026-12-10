import lpips
import numpy as np
import torch

from basicsr.utils.registry import METRIC_REGISTRY


# Cache one LPIPS model for each device/backbone combination.
_LPIPS_MODELS = {}


def _get_lpips_model(device, backbone):
    key = (str(device), backbone)

    if key not in _LPIPS_MODELS:
        model = lpips.LPIPS(
            net=backbone,
            spatial=False,
        ).to(device).eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        _LPIPS_MODELS[key] = model

    return _LPIPS_MODELS[key]


def _numpy_to_tensor(image, input_order="HWC", bgr2rgb=True):
    """Convert a BasicSR NumPy image to an NCHW tensor in [0,1]."""
    image = np.asarray(image)

    if image.ndim == 2:
        # H W -> H W 1
        image = image[..., None]

    if image.ndim != 3:
        raise ValueError(
            "NumPy LPIPS input must have shape HxW, HxWxC or CxHxW, "
            f"but received {image.shape}."
        )

    input_order = input_order.upper()

    if input_order == "CHW":
        image = np.transpose(image, (1, 2, 0))
    elif input_order != "HWC":
        raise ValueError(
            f'input_order must be "HWC" or "CHW", got {input_order}.'
        )

    if image.shape[2] not in (1, 3):
        raise ValueError(
            "LPIPS expects one or three channels, "
            f"but received shape {image.shape}."
        )

    image = image.astype(np.float32)

    minimum = float(image.min())
    maximum = float(image.max())

    # BasicSR tensor2img normally produces uint8 images in [0,255].
    if maximum > 1.00001:
        if minimum < 0.0 or maximum > 255.00001:
            raise ValueError(
                "LPIPS image has unsupported range "
                f"[{minimum:.6f}, {maximum:.6f}]."
            )

        image = image / 255.0

    if image.min() < -1e-5 or image.max() > 1.00001:
        raise ValueError(
            "LPIPS input could not be converted to [0,1]. "
            f"Current range: [{image.min():.6f}, {image.max():.6f}]"
        )

    image = np.clip(image, 0.0, 1.0)

    # BasicSR images are usually BGR after tensor2img.
    if bgr2rgb and image.shape[2] == 3:
        image = image[..., ::-1].copy()

    tensor = torch.from_numpy(
        np.transpose(image, (2, 0, 1)).copy()
    ).unsqueeze(0)

    return tensor.float()


def _prepare_tensor(image, input_order="HWC", bgr2rgb=True):
    """Prepare NumPy or Torch input as an RGB NCHW tensor in [0,1]."""
    if isinstance(image, np.ndarray):
        tensor = _numpy_to_tensor(
            image,
            input_order=input_order,
            bgr2rgb=bgr2rgb,
        )

    elif torch.is_tensor(image):
        tensor = image.detach().float()

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)

        elif tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        elif tensor.ndim != 4:
            raise ValueError(
                "Torch LPIPS input must have shape HW, CHW or NCHW, "
                f"but received {tuple(tensor.shape)}."
            )

        minimum = tensor.min().item()
        maximum = tensor.max().item()

        if maximum > 1.00001:
            if minimum < 0.0 or maximum > 255.00001:
                raise ValueError(
                    "LPIPS tensor has unsupported range "
                    f"[{minimum:.6f}, {maximum:.6f}]."
                )

            tensor = tensor / 255.0

        if tensor.min().item() < -1e-5 or tensor.max().item() > 1.00001:
            raise ValueError(
                "LPIPS tensor could not be converted to [0,1]."
            )

        tensor = tensor.clamp(0.0, 1.0)

    else:
        raise TypeError(
            "LPIPS input must be a NumPy array or Torch tensor, "
            f"but received {type(image)}."
        )

    if tensor.shape[1] == 1:
        tensor = tensor.repeat(1, 3, 1, 1)

    elif tensor.shape[1] != 3:
        raise ValueError(
            "LPIPS expects one or three channels, "
            f"but received {tensor.shape[1]}."
        )

    if not torch.isfinite(tensor).all():
        raise ValueError("LPIPS input contains NaN or Inf.")

    return tensor


@METRIC_REGISTRY.register()
def calculate_microscopy_lpips(
    img,
    img2,
    crop_border=0,
    input_order="HWC",
    device=None,
    backbone="alex",
    bgr2rgb=True,
    **kwargs,
):
    """Calculate LPIPS for grayscale or RGB microscopy images.

    Args:
        img: SR image as NumPy array or Torch tensor.
        img2: Ground-truth image.
        crop_border: Number of pixels removed from every border.
        input_order: HWC or CHW for NumPy input.
        device: cuda, cuda:0, or cpu. Automatically selected if omitted.
        backbone: LPIPS backbone, normally alex.
        bgr2rgb: Convert three-channel BasicSR NumPy images from BGR to RGB.

    Returns:
        float: Mean LPIPS distance. Lower is better.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    prediction = _prepare_tensor(
        img,
        input_order=input_order,
        bgr2rgb=bgr2rgb,
    )

    target = _prepare_tensor(
        img2,
        input_order=input_order,
        bgr2rgb=bgr2rgb,
    )

    if prediction.shape != target.shape:
        raise ValueError(
            "LPIPS prediction/GT shape mismatch: "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}."
        )

    crop_border = int(crop_border)

    if crop_border > 0:
        height, width = prediction.shape[-2:]

        if height <= 2 * crop_border or width <= 2 * crop_border:
            raise ValueError(
                f"crop_border={crop_border} is too large for "
                f"image size {height}x{width}."
            )

        prediction = prediction[
            ...,
            crop_border:-crop_border,
            crop_border:-crop_border,
        ]

        target = target[
            ...,
            crop_border:-crop_border,
            crop_border:-crop_border,
        ]

    prediction = prediction.to(device)
    target = target.to(device)

    metric = _get_lpips_model(
        device=device,
        backbone=backbone,
    )

    with torch.no_grad():
        # normalize=True maps [0,1] to LPIPS's expected [-1,1].
        value = metric(
            prediction,
            target,
            normalize=True,
        )

    return float(value.mean().item())
