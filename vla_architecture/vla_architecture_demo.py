#!/usr/bin/env python3
"""Tiny Vision-Language-Action architecture demo."""

from __future__ import annotations


SCENE_OBJECTS = {
    "red cup": {"x": 0.25, "y": 0.70, "graspable": 1.0},
    "blue bowl": {"x": 0.75, "y": 0.62, "graspable": 0.2},
    "green block": {"x": 0.45, "y": 0.35, "graspable": 0.8},
}


def vision_encoder() -> dict[str, dict[str, float]]:
    return SCENE_OBJECTS


def language_encoder(instruction: str) -> dict[str, str]:
    instruction = instruction.lower()
    target = "red cup" if "red cup" in instruction else "green block"
    intent = "pick" if "pick" in instruction or "grasp" in instruction else "move"
    return {"target": target, "intent": intent}


def state_encoder(gripper_open: bool) -> dict[str, float]:
    return {"gripper_open": 1.0 if gripper_open else 0.0}


def action_head(
    image_features: dict[str, dict[str, float]],
    text_features: dict[str, str],
    state_features: dict[str, float],
) -> tuple[str, dict[str, float]]:
    target = text_features["target"]
    obj = image_features[target]

    if text_features["intent"] == "pick" and state_features["gripper_open"] > 0.5:
        action = "move_to_target_and_close_gripper"
        command = {"dx": obj["x"] - 0.50, "dy": obj["y"] - 0.50, "gripper": -1.0}
    else:
        action = "move_near_target"
        command = {"dx": obj["x"] - 0.50, "dy": obj["y"] - 0.50, "gripper": 0.0}

    return action, command


def main() -> None:
    instruction = "pick the red cup"
    image_features = vision_encoder()
    text_features = language_encoder(instruction)
    state_features = state_encoder(gripper_open=True)
    action, command = action_head(image_features, text_features, state_features)

    print("Instruction:", instruction)
    print("Vision tokens:", list(image_features.keys()))
    print("Text features:", text_features)
    print("Robot state:", state_features)
    print("Selected action:", action)
    print("Continuous command:", command)


if __name__ == "__main__":
    main()
