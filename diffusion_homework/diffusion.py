from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image

from diffusion_homework.schedules import make_schedule


class GaussianDiffusion:
    def __init__(self, schedule_name: str, timesteps: int, device: torch.device):
        self.schedule = make_schedule(schedule_name, timesteps=timesteps)
        self.device = device

        for key in ("betas", "alphas", "alpha_bars", "snr", "logsnr"):
            value = getattr(self.schedule, key).to(device)
            setattr(self, key, value)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self.alpha_bars[t][:, None, None, None]
        return alpha_bar_t.sqrt() * x0 + (1.0 - alpha_bar_t).sqrt() * noise

    def training_loss(self, model, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred_noise = model(xt, t)
        return F.mse_loss(pred_noise, noise)

    def training_losses_per_example(self, model, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred_noise = model(xt, t)
        dims = tuple(range(1, noise.ndim))
        return ((pred_noise - noise) ** 2).mean(dim=dims)

    @torch.no_grad()
    def p_sample(self, model, xt: torch.Tensor, t_scalar: int) -> torch.Tensor:
        t = torch.full((xt.shape[0],), t_scalar, device=xt.device, dtype=torch.long)
        alpha_t = self.alphas[t][:, None, None, None]
        alpha_bar_t = self.alpha_bars[t][:, None, None, None]
        beta_t = self.betas[t][:, None, None, None]
        eps_theta = model(xt, t)
        mean = (1.0 / alpha_t.sqrt()) * (
            xt - ((1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()) * eps_theta
        )
        if t_scalar == 0:
            return mean
        noise = torch.randn_like(xt)
        return mean + beta_t.sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        model,
        image_size: int,
        batch_size: int,
        channels: int = 3,
        capture_steps=None,
    ):
        xt = torch.randn(batch_size, channels, image_size, image_size, device=self.device)
        captured = {}
        capture_set = set(capture_steps or [])
        total_steps = self.schedule.timesteps
        for step in reversed(range(total_steps)):
            xt = self.p_sample(model, xt, step)
            if step in capture_set:
                captured[step] = xt.detach().cpu()
        return xt.detach().cpu(), captured


def save_schedule_plot(schedule_name: str, timesteps: int, output_path: Path) -> None:
    schedule = make_schedule(schedule_name, timesteps=timesteps)
    steps = torch.arange(schedule.timesteps).cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(steps, schedule.snr.cpu().numpy())
    axes[0].set_title(f"{schedule_name} SNR(t)")
    axes[0].set_xlabel("timestep")
    axes[0].set_ylabel("SNR")

    axes[1].plot(steps, schedule.logsnr.cpu().numpy())
    axes[1].set_title(f"{schedule_name} logSNR(t)")
    axes[1].set_xlabel("timestep")
    axes[1].set_ylabel("logSNR")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def save_image_grid(images: torch.Tensor, output_path: Path, nrow: int = 4, normalize: bool = True) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(images, output_path, nrow=nrow, normalize=normalize, value_range=(-1, 1))


def save_denoising_strip(captured: dict, output_path: Path) -> None:
    if not captured:
        return
    ordered_steps = sorted(captured.keys(), reverse=True)
    frames = [captured[step][:1] for step in ordered_steps]
    grid = make_grid(torch.cat(frames, dim=0), nrow=len(frames), normalize=True, value_range=(-1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, output_path)
