#!/usr/bin/env python3
"""Toy multimodal fusion with language-to-vision attention."""

from __future__ import annotations

import math


OBJECT_TOKENS = {
    "red cup": [1.0, 0.0, 0.8, 0.2],
    "blue bowl": [0.0, 1.0, 0.2, 0.7],
    "yellow sponge": [0.8, 0.8, 0.1, 0.3],
}

TEXT_QUERY = {
    "pick red cup": [1.0, 0.0, 0.9, 0.1],
    "move blue bowl": [0.0, 1.0, 0.2, 0.8],
}


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(values: list[float]) -> list[float]:
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [v / total for v in exps]


def main() -> None:
    instruction = "pick red cup"
    query = TEXT_QUERY[instruction]
    names = list(OBJECT_TOKENS)
    scores = [dot(query, OBJECT_TOKENS[name]) for name in names]
    attention = softmax(scores)

    print("Instruction:", instruction)
    print("\nLanguage-to-vision attention:")
    for name, weight in zip(names, attention):
        print(f"  {name:<14} attention={weight:.3f}")

    selected = names[attention.index(max(attention))]
    gripper_open = True
    action = "move_to_and_grasp" if gripper_open and "pick" in instruction else "move_to"

    print("\nFused decision:")
    print("  selected visual token:", selected)
    print("  robot state: gripper_open =", gripper_open)
    print("  action:", action)


if __name__ == "__main__":
    main()
