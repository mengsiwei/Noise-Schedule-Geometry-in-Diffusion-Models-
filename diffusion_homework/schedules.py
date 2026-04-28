import math
from dataclasses import dataclass

import torch


@dataclass
class DiffusionSchedule:
    name: str
    timesteps: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor
    snr: torch.Tensor
    logsnr: torch.Tensor


def _betas_from_alpha_bar(
    timesteps: int,
    alpha_bar_fn,
    max_beta: float = 0.999,
) -> torch.Tensor:
    betas = []
    for i in range(timesteps):
        t1 = i / timesteps
        t2 = (i + 1) / timesteps
        beta = min(1.0 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta)
        betas.append(beta)
    return torch.tensor(betas, dtype=torch.float32)


def _linear_betas(timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def _cosine_betas(timesteps: int, s: float = 0.008) -> torch.Tensor:
    def alpha_bar_fn(t: float) -> float:
        return math.cos((t + s) / (1 + s) * math.pi / 2) ** 2

    return _betas_from_alpha_bar(timesteps, alpha_bar_fn)


def _exponential_betas(timesteps: int, decay: float = 12.0) -> torch.Tensor:
    def alpha_bar_fn(t: float) -> float:
        return math.exp(-decay * t)

    return _betas_from_alpha_bar(timesteps, alpha_bar_fn)


def make_schedule(
    name: str,
    timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    exponential_decay: float = 12.0,
) -> DiffusionSchedule:
    name = name.lower()
    if name == "linear":
        betas = _linear_betas(timesteps, beta_start, beta_end)
    elif name == "cosine":
        betas = _cosine_betas(timesteps)
    elif name == "exponential":
        betas = _exponential_betas(timesteps, exponential_decay)
    else:
        raise ValueError(f"Unsupported schedule: {name}")

    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0).clamp(min=1e-12, max=1.0)
    snr = alpha_bars / (1.0 - alpha_bars).clamp(min=1e-12)
    logsnr = torch.log(snr.clamp(min=1e-12))
    return DiffusionSchedule(
        name=name,
        timesteps=timesteps,
        betas=betas,
        alphas=alphas,
        alpha_bars=alpha_bars,
        snr=snr,
        logsnr=logsnr,
    )
