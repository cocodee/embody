#!/usr/bin/env python3
"""
A small runnable Variational Autoencoder demo for embodied intelligence.

Task:
    Learn a compact latent space for simple robot manipulation states.

Each state contains:
    [end_effector_x, end_effector_y, object_x, object_y, gripper_open]

Run:
    python3 vae/vae_demo.py
"""

from __future__ import annotations

import random

import torch
from torch import nn
from torch.nn import functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STATE_DIM = 5
LATENT_DIM = 2


class RobotStateVAE(nn.Module):
    """A compact VAE for low-dimensional robot observations."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(STATE_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, LATENT_DIM)
        self.logvar_head = nn.Linear(hidden_dim, LATENT_DIM)

        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, STATE_DIM),
        )

    def encode(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(state)
        return self.mean_head(hidden), self.logvar_head(hidden)

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        return mean + std * noise

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(state)
        latent = self.reparameterize(mean, logvar)
        reconstruction = self.decode(latent)
        return reconstruction, mean, logvar


def set_seed(seed: int = 11) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def interpolate(start: torch.Tensor, end: torch.Tensor, progress: torch.Tensor) -> torch.Tensor:
    return (1.0 - progress) * start + progress * end


def make_robot_state_batch(batch_size: int) -> torch.Tensor:
    """Create toy robot states from two manipulation phases.

    Phase 0: the gripper moves from a home pose toward an object.
    Phase 1: the gripper carries the object from the pickup pose to a target.
    """

    phase = torch.randint(0, 2, (batch_size, 1), device=DEVICE)
    progress = torch.rand(batch_size, 1, device=DEVICE)

    home = torch.tensor([-0.8, -0.45], device=DEVICE).expand(batch_size, 2)
    pickup_base = torch.tensor([-0.35, 0.25], device=DEVICE)
    target_base = torch.tensor([0.65, 0.35], device=DEVICE)

    pickup_variation = torch.cat(
        [
            0.10 * torch.randn(batch_size, 1, device=DEVICE),
            0.18 * torch.randn(batch_size, 1, device=DEVICE),
        ],
        dim=-1,
    )
    target_variation = torch.cat(
        [
            0.12 * torch.randn(batch_size, 1, device=DEVICE),
            0.16 * torch.randn(batch_size, 1, device=DEVICE),
        ],
        dim=-1,
    )
    pickup = pickup_base + pickup_variation
    target = target_base + target_variation

    approach_ee = interpolate(home, pickup, progress)
    approach_object = pickup
    approach_gripper = 1.0 - 0.65 * progress

    carry_ee = interpolate(pickup, target, progress)
    carry_object = carry_ee + torch.tensor([0.03, -0.02], device=DEVICE)
    carry_gripper = 0.25 + 0.55 * progress

    is_carry = phase.float()
    end_effector = torch.where(is_carry.bool(), carry_ee, approach_ee)
    object_position = torch.where(is_carry.bool(), carry_object, approach_object)
    gripper_open = torch.where(is_carry.bool(), carry_gripper, approach_gripper)

    state = torch.cat([end_effector, object_position, gripper_open], dim=-1)
    noise_scale = torch.tensor([0.025, 0.025, 0.018, 0.018, 0.015], device=DEVICE)
    return state + noise_scale * torch.randn_like(state)


def vae_loss(
    reconstruction: torch.Tensor,
    state: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reconstruction_loss = F.mse_loss(reconstruction, state)
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mean.pow(2) - logvar.exp())
    return reconstruction_loss + beta * kl_loss, reconstruction_loss, kl_loss


def train_vae(
    model: RobotStateVAE,
    steps: int = 1800,
    batch_size: int = 256,
    learning_rate: float = 2e-3,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    for step in range(1, steps + 1):
        state = make_robot_state_batch(batch_size)
        reconstruction, mean, logvar = model(state)
        loss, reconstruction_loss, kl_loss = vae_loss(reconstruction, state, mean, logvar)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 300 == 0:
            print(
                f"step {step:4d} | "
                f"loss={loss.item():.5f} "
                f"recon={reconstruction_loss.item():.5f} "
                f"kl={kl_loss.item():.5f}"
            )


def format_state(state: torch.Tensor) -> str:
    names = ["ee_x", "ee_y", "obj_x", "obj_y", "grip"]
    return " ".join(f"{name}={value: .3f}" for name, value in zip(names, state.tolist()))


@torch.no_grad()
def print_reconstructions(model: RobotStateVAE) -> None:
    model.eval()
    states = make_robot_state_batch(5)
    reconstructions, means, _ = model(states)

    print("\nReconstruction examples")
    for index, (state, reconstruction, mean) in enumerate(
        zip(states.cpu(), reconstructions.cpu(), means.cpu()),
        start=1,
    ):
        print(f"example {index}")
        print(f"  input:  {format_state(state)}")
        print(f"  recon:  {format_state(reconstruction)}")
        print(f"  latent: z1={mean[0]: .3f} z2={mean[1]: .3f}")


@torch.no_grad()
def print_prior_samples(model: RobotStateVAE) -> None:
    model.eval()
    latent = torch.randn(5, LATENT_DIM, device=DEVICE)
    samples = model.decode(latent).cpu()

    print("\nGenerated states from random latent vectors")
    for index, (z_value, state) in enumerate(zip(latent.cpu(), samples), start=1):
        print(
            f"sample {index}: "
            f"z=[{z_value[0]: .3f}, {z_value[1]: .3f}] -> "
            f"{format_state(state)}"
        )


def main() -> None:
    set_seed()
    print(f"device: {DEVICE}")
    print("Training a VAE for compact robot state representation...\n")

    model = RobotStateVAE().to(DEVICE)
    train_vae(model)
    print_reconstructions(model)
    print_prior_samples(model)

    print("\nInterpretation:")
    print("  The encoder maps a 5D robot state to a 2D latent distribution.")
    print("  The decoder reconstructs states from sampled latent vectors.")
    print("  Random latent samples should look like plausible manipulation states.")


if __name__ == "__main__":
    main()
