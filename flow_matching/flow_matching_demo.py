#!/usr/bin/env python3
"""
A small runnable Conditional Flow Matching demo for embodied intelligence.

Task:
    Given a 2D target position relative to a robot, generate a 2D action
    pointing toward that target.

The model learns a velocity field that transports random Gaussian action noise
to expert actions conditioned on the target position.

Run:
    python3 flow_matching/flow_matching_demo.py
"""

from __future__ import annotations

import math
import random

import torch
from torch import nn
from torch.nn import functional as F


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ACTION_DIM = 2
COND_DIM = 2
STEP_SIZE = 0.45


class FlowPolicy(nn.Module):
    """MLP velocity field v_theta(x_t, t, condition)."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ACTION_DIM + 1 + COND_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, ACTION_DIM),
        )

    def forward(
        self,
        action_t: torch.Tensor,
        time_t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        model_input = torch.cat([action_t, time_t, condition], dim=-1)
        return self.net(model_input)


def set_seed(seed: int = 7) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_expert_batch(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create toy embodied imitation data.

    condition:
        Target position relative to the robot, [target_x, target_y].

    expert_action:
        A short action step roughly pointing toward the target. Small noise
        mimics variation in human teleoperation demonstrations.
    """

    condition = torch.empty(batch_size, COND_DIM, device=DEVICE).uniform_(-1.0, 1.0)

    direction = condition / (condition.norm(dim=-1, keepdim=True) + 1e-6)
    expert_action = STEP_SIZE * direction

    demonstration_noise = 0.04 * torch.randn(batch_size, ACTION_DIM, device=DEVICE)
    expert_action = expert_action + demonstration_noise
    return condition, expert_action


def train_flow_model(
    model: FlowPolicy,
    steps: int = 2500,
    batch_size: int = 512,
    learning_rate: float = 2e-3,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    for step in range(1, steps + 1):
        condition, action_1 = make_expert_batch(batch_size)
        action_0 = torch.randn_like(action_1)

        time_t = torch.rand(batch_size, 1, device=DEVICE)
        action_t = (1.0 - time_t) * action_0 + time_t * action_1
        target_velocity = action_1 - action_0

        predicted_velocity = model(action_t, time_t, condition)
        loss = F.mse_loss(predicted_velocity, target_velocity)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 500 == 0:
            print(f"step {step:4d} | flow matching loss: {loss.item():.6f}")


@torch.no_grad()
def sample_actions(
    model: FlowPolicy,
    condition: torch.Tensor,
    num_samples: int = 5,
    integration_steps: int = 40,
) -> torch.Tensor:
    """Generate actions by integrating the learned velocity field from t=0 to t=1."""

    model.eval()
    condition = condition.to(DEVICE).float()
    condition = condition.repeat(num_samples, 1)

    action = torch.randn(num_samples, ACTION_DIM, device=DEVICE)
    dt = 1.0 / integration_steps

    for index in range(integration_steps):
        time_value = index / integration_steps
        time_t = torch.full((num_samples, 1), time_value, device=DEVICE)
        velocity = model(action, time_t, condition)
        action = action + velocity * dt

    return action.cpu()


def ideal_action(condition: torch.Tensor) -> torch.Tensor:
    direction = condition / (condition.norm(dim=-1, keepdim=True) + 1e-6)
    return STEP_SIZE * direction


def angle_degrees(vector: torch.Tensor) -> float:
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def print_action_table(model: FlowPolicy) -> None:
    test_conditions = torch.tensor(
        [
            [0.9, 0.1],
            [0.2, 0.9],
            [-0.8, 0.4],
            [-0.5, -0.7],
            [0.7, -0.6],
        ],
        dtype=torch.float32,
    )

    print("\nGenerated robot actions")
    print("Each row uses the same target condition and samples three possible actions.\n")

    for condition in test_conditions:
        generated = sample_actions(model, condition.unsqueeze(0), num_samples=3)
        mean_action = generated.mean(dim=0)
        target_action = ideal_action(condition.unsqueeze(0))[0]

        print(f"target position: [{condition[0]: .2f}, {condition[1]: .2f}]")
        print(
            "ideal action:    "
            f"[{target_action[0]: .3f}, {target_action[1]: .3f}] "
            f"angle={angle_degrees(target_action): .1f} deg"
        )
        print(
            "mean generated:  "
            f"[{mean_action[0]: .3f}, {mean_action[1]: .3f}] "
            f"angle={angle_degrees(mean_action): .1f} deg"
        )
        for sample_index, action in enumerate(generated, start=1):
            print(
                f"  sample {sample_index}:     "
                f"[{action[0]: .3f}, {action[1]: .3f}] "
                f"angle={angle_degrees(action): .1f} deg"
            )
        print()


def main() -> None:
    set_seed()
    print(f"device: {DEVICE}")
    print("Training a conditional flow policy for 2D robot actions...\n")

    model = FlowPolicy().to(DEVICE)
    train_flow_model(model)
    print_action_table(model)

    print("Interpretation:")
    print("  The condition is the target position relative to the robot.")
    print("  The generated action is a short motion command.")
    print("  Flow Matching learns how noise should move toward expert-like actions.")


if __name__ == "__main__":
    main()
