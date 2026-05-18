#!/usr/bin/env python3
"""Behavior cloning with a tiny linear policy and manual gradients."""

from __future__ import annotations

import math
import random


def expert_action(target_x: float, target_y: float) -> tuple[float, float]:
    norm = math.sqrt(target_x * target_x + target_y * target_y) + 1e-6
    return 0.45 * target_x / norm, 0.45 * target_y / norm


def predict(weights: list[list[float]], x: float, y: float) -> tuple[float, float]:
    return weights[0][0] * x + weights[0][1] * y, weights[1][0] * x + weights[1][1] * y


def main() -> None:
    random.seed(4)
    weights = [[random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)] for _ in range(2)]
    lr = 0.04

    for step in range(1, 2001):
        x = random.uniform(-1.0, 1.0)
        y = random.uniform(-1.0, 1.0)
        target_dx, target_dy = expert_action(x, y)
        pred_dx, pred_dy = predict(weights, x, y)

        err_dx = pred_dx - target_dx
        err_dy = pred_dy - target_dy

        weights[0][0] -= lr * err_dx * x
        weights[0][1] -= lr * err_dx * y
        weights[1][0] -= lr * err_dy * x
        weights[1][1] -= lr * err_dy * y

        if step in [1, 500, 1000, 1500, 2000]:
            loss = err_dx * err_dx + err_dy * err_dy
            print(f"step {step:4d} | behavior cloning loss {loss:.6f}")

    print("\nLearned linear policy weights:", weights)
    for x, y in [(0.9, 0.1), (-0.7, 0.4), (0.2, -0.8)]:
        pred = predict(weights, x, y)
        expert = expert_action(x, y)
        print(f"target=({x: .2f},{y: .2f}) predicted=({pred[0]: .3f},{pred[1]: .3f}) expert=({expert[0]: .3f},{expert[1]: .3f})")


if __name__ == "__main__":
    main()
