import torch
import torch.nn.functional as F

from basicsr.archs import build_network
from basicsr.models.sr_model import SRModel
from basicsr.utils.registry import MODEL_REGISTRY


def extract(a, t, x_shape):
    t = t.to(a.device)
    b = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


@MODEL_REGISTRY.register()
class SR3Model(SRModel):
    def __init__(self, opt):
        super().__init__(opt)

        if not self.is_train:
            train_opt = self.opt.get("train", {})
            self.setup_diffusion_schedule(train_opt)

    def setup_diffusion_schedule(self, train_opt):
        self.num_timesteps = int(train_opt.get("num_timesteps", 100))
        beta_start = float(train_opt.get("beta_start", 1e-4))
        beta_end = float(train_opt.get("beta_end", 2e-2))
        schedule = train_opt.get("beta_schedule", "linear")

        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.num_timesteps, device=self.device)
        elif schedule == "cosine":
            betas = self.cosine_beta_schedule(self.num_timesteps).to(self.device)
        else:
            raise ValueError(f"Unknown beta_schedule: {schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device), alphas_cumprod[:-1]],
            dim=0,
        )

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev

        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1.0)

        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20)
        )

        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

    def cosine_beta_schedule(self, timesteps, s=0.008):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def init_training_settings(self):
        train_opt = self.opt["train"]

        self.net_g.train()
        self.ema_decay = train_opt.get("ema_decay", 0)

        if self.ema_decay > 0:
            self.net_g_ema = build_network(self.opt["network_g"]).to(self.device)
            self.model_ema(0)
            self.net_g_ema.eval()

        self.setup_diffusion_schedule(train_opt)

        self.loss_type = train_opt.get("diffusion_loss", "l1")

        self.setup_optimizers()
        self.setup_schedulers()

    def feed_data(self, data):
        self.lq = data["lq"].to(self.device)

        if "gt" in data:
            self.gt = data["gt"].to(self.device)

            if self.lq.shape[-2:] != self.gt.shape[-2:]:
                self.lq_up = F.interpolate(
                    self.lq,
                    size=self.gt.shape[-2:],
                    mode="bicubic",
                    align_corners=False,
                )
            else:
                self.lq_up = self.lq

        else:
            scale = int(self.opt.get("scale", 2))
            self.lq_up = F.interpolate(
                self.lq,
                scale_factor=scale,
                mode="bicubic",
                align_corners=False,
            )

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )

        posterior_log_variance = extract(
            self.posterior_log_variance_clipped,
            t,
            x_t.shape,
        )

        return posterior_mean, posterior_log_variance

    def p_mean_variance(self, x, lq_up, t):
        net = self.net_g_ema if hasattr(self, "net_g_ema") else self.net_g

        pred_noise = net(x, lq_up, t)

        x_recon = self.predict_start_from_noise(x, t, pred_noise)
        x_recon = x_recon.clamp(0.0, 1.0)

        model_mean, posterior_log_variance = self.q_posterior(
            x_start=x_recon,
            x_t=x,
            t=t,
        )

        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, lq_up, t):
        model_mean, model_log_variance = self.p_mean_variance(x, lq_up, t)

        noise = torch.randn_like(x)

        nonzero_mask = (t != 0).float().reshape(
            x.shape[0],
            *((1,) * (len(x.shape) - 1)),
        )

        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise

    @torch.no_grad()
    def p_sample_loop(self, lq_up):
        img = torch.randn_like(lq_up)

        for i in reversed(range(self.num_timesteps)):
            t = torch.full(
                (lq_up.shape[0],),
                i,
                device=self.device,
                dtype=torch.long,
            )

            img = self.p_sample(img, lq_up, t)
            img = img.clamp(0.0, 1.0)

        return img

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        b = self.gt.shape[0]

        t = torch.randint(
            0,
            self.num_timesteps,
            (b,),
            device=self.device,
        ).long()

        noise = torch.randn_like(self.gt)
        noisy_gt = self.q_sample(self.gt, t, noise)

        pred_noise = self.net_g(noisy_gt, self.lq_up, t)

        if self.loss_type == "l1":
            loss = F.l1_loss(pred_noise, noise)
        elif self.loss_type == "l2":
            loss = F.mse_loss(pred_noise, noise)
        else:
            raise ValueError(f"Unsupported diffusion_loss: {self.loss_type}")

        loss.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict({"l_diff": loss})

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    @torch.no_grad()
    def test(self):
        was_training = self.net_g.training

        self.net_g.eval()

        if hasattr(self, "net_g_ema"):
            self.net_g_ema.eval()

        self.output = self.p_sample_loop(self.lq_up)

        if was_training:
            self.net_g.train()
