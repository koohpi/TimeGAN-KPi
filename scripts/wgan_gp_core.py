"""Canonical PyTorch WGAN-GP models, loss, and metrics."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class WGANGPConfig:
    latent_dim: int = 24
    hidden_dim: int = 24
    generator_layers: int = 3
    critic_channels: tuple[int, int] = (64, 32)
    critic_kernel_size: int = 5
    gp_lambda: float = 10.0
    n_critic: int = 1
    critic_learning_rate: float = 5e-5
    generator_learning_rate: float = 1e-4
    beta_1: float = 0.5
    beta_2: float = 0.9


class WGANCritic(nn.Module):
    def __init__(self, seq_len: int, n_features: int, config: WGANGPConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, config.critic_channels[0], config.critic_kernel_size, padding=config.critic_kernel_size // 2),
            nn.ReLU(),
            nn.Conv1d(config.critic_channels[0], config.critic_channels[1], config.critic_kernel_size, padding=config.critic_kernel_size // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(config.critic_channels[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T) for Conv1d
        return self.net(x.permute(0, 2, 1))


class TimeGANGenerator(nn.Module):
    def __init__(self, n_features: int, config: WGANGPConfig):
        super().__init__()
        self.gru = nn.GRU(config.latent_dim, config.hidden_dim, num_layers=config.generator_layers, batch_first=True)
        self.fc = nn.Linear(config.hidden_dim, n_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(z)
        return torch.sigmoid(self.fc(out))


def build_models(seq_len: int, n_features: int, config: WGANGPConfig):
    critic = WGANCritic(seq_len, n_features, config)
    generator = TimeGANGenerator(n_features, config)
    return critic, generator


def gradient_penalty(critic: WGANCritic, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, device=real.device)
    interp = alpha * real + (1.0 - alpha) * fake
    interp.requires_grad_(True)
    score = critic(interp)
    grads = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
    )[0]
    if grads is None:
        raise RuntimeError("WGAN-GP gradient penalty received None gradients")
    slopes = grads.reshape(B, -1).norm(2, dim=1)
    penalty = ((slopes - 1) ** 2).mean()
    return penalty


def critic_loss(critic: WGANCritic, generator: TimeGANGenerator, real: torch.Tensor, noise: torch.Tensor, config: WGANGPConfig) -> tuple[torch.Tensor, dict]:
    fake = generator(noise)
    d_real = critic(real).mean()
    d_fake = critic(fake).mean()
    gp = gradient_penalty(critic, real, fake.detach())
    loss = d_fake - d_real + config.gp_lambda * gp
    metrics = {
        "loss": loss,
        "d_real": d_real.detach(),
        "d_fake": d_fake.detach(),
        "wasserstein_gap": (d_real - d_fake).detach(),
        "gp": gp.detach(),
    }
    return loss, metrics


def generator_loss(critic: WGANCritic, generator: TimeGANGenerator, noise: torch.Tensor) -> torch.Tensor:
    fake = generator(noise)
    loss = -critic(fake).mean()
    return loss
