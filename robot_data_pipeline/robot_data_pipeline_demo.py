#!/usr/bin/env python3
"""Build training windows from tiny robot episodes."""

from __future__ import annotations


EPISODES = [
    {
        "instruction": "push cup right",
        "steps": [
            {"state": [0.0, 0.0], "action": [0.1, 0.0]},
            {"state": [0.1, 0.0], "action": [0.1, 0.0]},
            {"state": [0.2, 0.0], "action": [0.1, 0.0]},
            {"state": [0.3, 0.0], "action": [0.0, 0.0]},
        ],
    },
    {
        "instruction": "push cup up",
        "steps": [
            {"state": [0.0, 0.0], "action": [0.0, 0.1]},
            {"state": [0.0, 0.1], "action": [0.0, 0.1]},
            {"state": [0.0, 0.2], "action": [0.0, 0.1]},
            {"state": [0.0, 0.3], "action": [0.0, 0.0]},
        ],
    },
]


def make_windows(history: int = 2, horizon: int = 2) -> list[dict[str, object]]:
    windows = []
    for episode_id, episode in enumerate(EPISODES):
        steps = episode["steps"]
        for start in range(0, len(steps) - history - horizon + 1):
            obs_window = steps[start : start + history]
            action_chunk = steps[start + history : start + history + horizon]
            windows.append(
                {
                    "episode_id": episode_id,
                    "instruction": episode["instruction"],
                    "state_history": [step["state"] for step in obs_window],
                    "future_actions": [step["action"] for step in action_chunk],
                }
            )
    return windows


def normalize_action(action: list[float], scale: float = 0.1) -> list[float]:
    return [value / scale for value in action]


def main() -> None:
    windows = make_windows()
    print(f"episodes: {len(EPISODES)}")
    print(f"training windows: {len(windows)}")

    for i, sample in enumerate(windows, start=1):
        normalized_actions = [normalize_action(action) for action in sample["future_actions"]]
        print(f"\nSample {i}")
        print("  episode_id:", sample["episode_id"])
        print("  instruction:", sample["instruction"])
        print("  state_history:", sample["state_history"])
        print("  future_actions:", sample["future_actions"])
        print("  normalized_actions:", normalized_actions)


if __name__ == "__main__":
    main()
