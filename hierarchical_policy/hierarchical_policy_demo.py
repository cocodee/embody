#!/usr/bin/env python3
"""Hierarchical policy: high-level subgoals plus low-level actions."""

from __future__ import annotations


def high_level_planner(instruction: str) -> list[dict[str, str]]:
    if "cup" in instruction and "bowl" in instruction:
        return [
            {"skill": "move_to", "object": "cup"},
            {"skill": "grasp", "object": "cup"},
            {"skill": "move_to", "object": "bowl"},
            {"skill": "release", "object": "cup"},
        ]
    return [{"skill": "wait", "object": "none"}]


def low_level_controller(subgoal: dict[str, str]) -> list[str]:
    skill = subgoal["skill"]
    obj = subgoal["object"]
    if skill == "move_to":
        return [f"move end-effector near {obj}", f"align gripper with {obj}"]
    if skill == "grasp":
        return ["lower gripper", "close gripper", "lift object"]
    if skill == "release":
        return ["lower object", "open gripper", "move up"]
    return ["hold position"]


def main() -> None:
    instruction = "put the cup into the bowl"
    plan = high_level_planner(instruction)

    print("Instruction:", instruction)
    print("\nHigh-level plan:")
    for i, subgoal in enumerate(plan, start=1):
        print(f"  {i}. {subgoal}")

    print("\nLow-level actions:")
    for subgoal in plan:
        print(f"\nSubgoal: {subgoal['skill']} {subgoal['object']}")
        for action in low_level_controller(subgoal):
            print("  -", action)


if __name__ == "__main__":
    main()
