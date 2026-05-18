#!/usr/bin/env python3
"""Demonstrate predicting a short chunk of future robot actions."""

from __future__ import annotations

import math


def make_action_chunk(position: tuple[float, float], target: tuple[float, float], horizon: int = 5) -> list[tuple[float, float]]:
    px, py = position
    tx, ty = target
    chunk = []
    for _ in range(horizon):
        dx = tx - px
        dy = ty - py
        norm = math.sqrt(dx * dx + dy * dy) + 1e-6
        step_size = min(0.18, norm)
        action = (step_size * dx / norm, step_size * dy / norm)
        chunk.append(action)
        px += action[0]
        py += action[1]
    return chunk


def main() -> None:
    position = (0.0, 0.0)
    target = (1.0, 0.6)
    print("Start:", position, "Target:", target)

    for replan in range(3):
        chunk = make_action_chunk(position, target)
        print(f"\nReplan {replan + 1}: predicted 5-step action chunk")
        for index, action in enumerate(chunk, start=1):
            print(f"  future step {index}: dx={action[0]: .3f}, dy={action[1]: .3f}")

        execute = chunk[:2]
        for action in execute:
            position = (position[0] + action[0], position[1] + action[1])
        print("Executed first 2 actions, new position:", tuple(round(v, 3) for v in position))


if __name__ == "__main__":
    main()
