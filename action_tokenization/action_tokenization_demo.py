#!/usr/bin/env python3
"""Quantize continuous robot actions into discrete action tokens."""

from __future__ import annotations


ACTION_LOW = -1.0
ACTION_HIGH = 1.0
NUM_BINS = 16


def encode_value(value: float, name: str) -> str:
    clipped = min(max(value, ACTION_LOW), ACTION_HIGH)
    ratio = (clipped - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    bin_index = min(NUM_BINS - 1, int(round(ratio * (NUM_BINS - 1))))
    return f"<{name.upper()}_{bin_index:02d}>"


def decode_token(token: str) -> float:
    bin_index = int(token.strip("<>").split("_")[-1])
    ratio = bin_index / (NUM_BINS - 1)
    return ACTION_LOW + ratio * (ACTION_HIGH - ACTION_LOW)


def encode_action(action: dict[str, float]) -> list[str]:
    return [encode_value(action[name], name) for name in ["dx", "dy", "dz", "gripper"]]


def decode_action(tokens: list[str]) -> dict[str, float]:
    names = ["dx", "dy", "dz", "gripper"]
    return {name: decode_token(token) for name, token in zip(names, tokens)}


def main() -> None:
    action = {"dx": 0.34, "dy": -0.62, "dz": 0.05, "gripper": -1.0}
    tokens = encode_action(action)
    decoded = decode_action(tokens)

    print("Continuous action:", action)
    print("Action tokens:", " ".join(tokens))
    print("Decoded action:", decoded)
    print("\nQuantization error:")
    for name in action:
        error = decoded[name] - action[name]
        print(f"  {name:<8} original={action[name]: .3f} decoded={decoded[name]: .3f} error={error: .3f}")


if __name__ == "__main__":
    main()
