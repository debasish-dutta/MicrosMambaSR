import torch
from torch import nn as nn
from torch.nn import functional as F

from basicsr.archs.vgg_arch import VGGFeatureExtractor
from basicsr.utils.registry import LOSS_REGISTRY
from .loss_util import weighted_loss

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


@weighted_loss
def charbonnier_loss(pred, target, eps=1e-12):
    return torch.sqrt((pred - target)**2 + eps)


@LOSS_REGISTRY.register()
class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * mse_loss(pred, target, weight, reduction=self.reduction)


def _create_gaussian_window(
        window_size,
        sigma,
        channels,
        device,
        dtype):
    """Create a 2D Gaussian window for differentiable SSIM."""

    coordinates = torch.arange(
        window_size,
        device=device,
        dtype=dtype
    )

    coordinates = coordinates - window_size // 2

    gaussian = torch.exp(
        -(coordinates ** 2) / (2 * sigma ** 2)
    )

    gaussian = gaussian / gaussian.sum()

    window_2d = torch.outer(gaussian, gaussian)

    window = window_2d.expand(
        channels,
        1,
        window_size,
        window_size
    ).contiguous()

    return window


def differentiable_ssim(
        pred,
        target,
        window_size=11,
        sigma=1.5,
        data_range=1.0):
    """Calculate differentiable SSIM for NCHW tensors."""

    if pred.shape != target.shape:
        raise ValueError(
            f'Input shapes are different: '
            f'pred={pred.shape}, target={target.shape}'
        )

    _, channels, height, width = pred.shape

    actual_window_size = min(
        window_size,
        height,
        width
    )

    # SSIM window must be odd.
    if actual_window_size % 2 == 0:
        actual_window_size -= 1

    window = _create_gaussian_window(
        window_size=actual_window_size,
        sigma=sigma,
        channels=channels,
        device=pred.device,
        dtype=pred.dtype
    )

    # No padding avoids artificial zero-padding effects at image borders.
    mu_pred = F.conv2d(
        pred,
        window,
        groups=channels
    )

    mu_target = F.conv2d(
        target,
        window,
        groups=channels
    )

    mu_pred_sq = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = (
        F.conv2d(
            pred * pred,
            window,
            groups=channels
        )
        - mu_pred_sq
    ).clamp_min(0.0)

    sigma_target_sq = (
        F.conv2d(
            target * target,
            window,
            groups=channels
        )
        - mu_target_sq
    ).clamp_min(0.0)

    sigma_pred_target = (
        F.conv2d(
            pred * target,
            window,
            groups=channels
        )
        - mu_pred_target
    )

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    luminance = (
        2.0 * mu_pred_target + c1
    ) / (
        mu_pred_sq + mu_target_sq + c1
    )

    contrast_structure = (
        2.0 * sigma_pred_target + c2
    ) / (
        sigma_pred_sq + sigma_target_sq + c2
    )

    ssim_map = luminance * contrast_structure

    return ssim_map.mean()


@LOSS_REGISTRY.register()
class L2SSIMLoss(nn.Module):
    """Combined L2 and SSIM loss.

    Total loss:

        loss_weight * [
            mse_weight * MSE(pred, target)
            + ssim_weight * (1 - SSIM(pred, target))
        ]

    Args:
        loss_weight (float): Overall loss weight.
        mse_weight (float): Weight of the MSE component.
        ssim_weight (float): Weight of the SSIM component.
        window_size (int): SSIM Gaussian window size.
        sigma (float): Gaussian-window standard deviation.
        data_range (float): Image intensity range. Use 1.0 for [0,1].
        reduction (str): MSE reduction. Only ``mean`` is recommended.
    """

    def __init__(
            self,
            loss_weight=1.0,
            mse_weight=1.0,
            ssim_weight=0.01,
            window_size=11,
            sigma=1.5,
            data_range=1.0,
            reduction='mean'):
        super(L2SSIMLoss, self).__init__()

        if reduction != 'mean':
            raise ValueError(
                'L2SSIMLoss currently supports only '
                'reduction="mean".'
            )

        if mse_weight < 0 or ssim_weight < 0:
            raise ValueError(
                'Loss-component weights must be non-negative.'
            )

        self.loss_weight = float(loss_weight)
        self.mse_weight = float(mse_weight)
        self.ssim_weight = float(ssim_weight)
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.data_range = float(data_range)
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """Calculate the combined L2 and SSIM loss."""

        l_mse = mse_loss(
            pred,
            target,
            weight,
            reduction=self.reduction
        )

        ssim_value = differentiable_ssim(
            pred,
            target,
            window_size=self.window_size,
            sigma=self.sigma,
            data_range=self.data_range
        )

        l_ssim = 1.0 - ssim_value

        total_loss = (
            self.mse_weight * l_mse
            + self.ssim_weight * l_ssim
        )

        return self.loss_weight * total_loss


@LOSS_REGISTRY.register()
class CharbonnierLoss(nn.Module):
    """Charbonnier loss (one variant of Robust L1Loss, a differentiable
    variant of L1Loss).

    Described in "Deep Laplacian Pyramid Networks for Fast and Accurate
        Super-Resolution".

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): A value used to control the curvature near zero. Default: 1e-12.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
        super(CharbonnierLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)


@LOSS_REGISTRY.register()
class L1SSIMLoss(nn.Module):
    """Combined L1 and differentiable SSIM loss.

    Loss:
        loss_weight * (
            l1_weight * L1(pred, target)
            + ssim_weight * (1 - SSIM(pred, target))
        )
    """

    def __init__(
        self,
        loss_weight=1.0,
        l1_weight=1.0,
        ssim_weight=0.1,
        reduction='mean',
        window_size=11,
        data_range=1.0,
        k1=0.01,
        k2=0.03,
    ):
        super().__init__()

        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(
                f'Unsupported reduction mode: {reduction}. '
                f'Supported modes: none, mean, sum.'
            )

        if window_size < 1 or window_size % 2 == 0:
            raise ValueError('window_size must be a positive odd integer.')

        self.loss_weight = float(loss_weight)
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.reduction = reduction
        self.window_size = int(window_size)
        self.data_range = float(data_range)

        self.c1 = (float(k1) * self.data_range) ** 2
        self.c2 = (float(k2) * self.data_range) ** 2

    def _ssim_map(self, pred, target):
        padding = self.window_size // 2

        # Local statistics calculated independently for every channel.
        mu_pred = F.avg_pool2d(
            pred,
            kernel_size=self.window_size,
            stride=1,
            padding=padding,
        )
        mu_target = F.avg_pool2d(
            target,
            kernel_size=self.window_size,
            stride=1,
            padding=padding,
        )

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = (
            F.avg_pool2d(
                pred * pred,
                kernel_size=self.window_size,
                stride=1,
                padding=padding,
            )
            - mu_pred_sq
        )

        sigma_target_sq = (
            F.avg_pool2d(
                target * target,
                kernel_size=self.window_size,
                stride=1,
                padding=padding,
            )
            - mu_target_sq
        )

        sigma_pred_target = (
            F.avg_pool2d(
                pred * target,
                kernel_size=self.window_size,
                stride=1,
                padding=padding,
            )
            - mu_pred_target
        )

        # Avoid tiny negative variances caused by floating-point precision.
        sigma_pred_sq = torch.clamp(sigma_pred_sq, min=0.0)
        sigma_target_sq = torch.clamp(sigma_target_sq, min=0.0)

        numerator = (
            (2.0 * mu_pred_target + self.c1)
            * (2.0 * sigma_pred_target + self.c2)
        )

        denominator = (
            (mu_pred_sq + mu_target_sq + self.c1)
            * (sigma_pred_sq + sigma_target_sq + self.c2)
        )

        return numerator / (denominator + 1e-12)

    def forward(self, pred, target, weight=None, **kwargs):
        if pred.shape != target.shape:
            raise ValueError(
                f'L1SSIMLoss requires identical shapes, but received '
                f'pred={tuple(pred.shape)} and target={tuple(target.shape)}.'
            )

        l1_map = torch.abs(pred - target)

        if weight is not None:
            l1_map = l1_map * weight

        ssim_loss_map = 1.0 - self._ssim_map(pred, target)

        combined = (
            self.l1_weight * l1_map
            + self.ssim_weight * ssim_loss_map
        )

        if self.reduction == 'mean':
            combined = combined.mean()
        elif self.reduction == 'sum':
            combined = combined.sum()

        return self.loss_weight * combined


@LOSS_REGISTRY.register()
class WeightedTVLoss(L1Loss):
    """Weighted TV loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        if reduction not in ['mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: mean | sum')
        super(WeightedTVLoss, self).__init__(loss_weight=loss_weight, reduction=reduction)

    def forward(self, pred, weight=None):
        if weight is None:
            y_weight = None
            x_weight = None
        else:
            y_weight = weight[:, :, :-1, :]
            x_weight = weight[:, :, :, :-1]

        y_diff = super().forward(pred[:, :, :-1, :], pred[:, :, 1:, :], weight=y_weight)
        x_diff = super().forward(pred[:, :, :, :-1], pred[:, :, :, 1:], weight=x_weight)

        loss = x_diff + y_diff

        return loss


@LOSS_REGISTRY.register()
class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculating losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = torch.nn.L1Loss()
        elif self.criterion_type == 'l2':
            self.criterion = torch.nn.MSELoss()
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k]) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(
                        self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(
                        gt_features[k])) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss

    def _gram_mat(self, x):
        """Calculate Gram matrix.

        Args:
            x (torch.Tensor): Tensor with shape of (n, c, h, w).

        Returns:
            torch.Tensor: Gram matrix.
        """
        n, c, h, w = x.size()
        features = x.view(n, c, w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (c * h * w)
        return gram
