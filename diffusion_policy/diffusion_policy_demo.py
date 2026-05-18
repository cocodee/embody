#!/usr/bin/env python3
"""A tiny conditional denoising diffusion policy demo using only stdlib."""

from __future__ import annotations

import random


def expert_action(condition: float) -> float:
    return 0.5 if condition > 0 else -0.5


def predict_clean(weights: list[float], noisy_action: float, noise_level: float, condition: float) -> float:
    bias, w_noisy, w_noise_level, w_condition = weights
    return bias + w_noisy * noisy_action + w_noise_level * noise_level + w_condition * condition


def main() -> None:
    random.seed(9)
    weights = [0.0, 0.0, 0.0, 0.0]
    lr = 0.02

    for step in range(1, 3001):
        condition = random.choice([-1.0, 1.0])
        clean = expert_action(condition)
        noise_level = random.random()
        noise = random.gauss(0.0, 1.0)
        noisy = clean + noise_level * noise

        pred = predict_clean(weights, noisy, noise_level, condition)
        error = pred - clean
        features = [1.0, noisy, noise_level, condition]
        for i, feature in enumerate(features):
            weights[i] -= lr * error * feature

        if step in [1, 750, 1500, 2250, 3000]:
            print(f"step {step:4d} | denoising loss {error * error:.6f}")

    print("\nSampling by iterative denoising")
    for condition in [-1.0, 1.0]:
        action = random.gauss(0.0, 1.0)
        print(f"\ncondition={condition:+.0f}, start noise action={action:+.3f}")
        for level in [1.0, 0.75, 0.5, 0.25, 0.0]:
            clean_estimate = predict_clean(weights, action, level, condition)
            action = 0.6 * clean_estimate + 0.4 * action
            print(f"  noise_level={level:.2f} action={action:+.3f}")
        print(f"  expected expert action={expert_action(condition):+.3f}")


if __name__ == "__main__":
    main()
