#!/usr/bin/env python3
"""
A tiny runnable Vision Transformer intuition demo.

This is not a trained ViT model. It is a dependency-free toy program that
shows the key idea behind ViT:

1. Split an image into patches.
2. Convert patches into token vectors.
3. Use self-attention to decide which patches matter.
4. Aggregate information to make a classification.

Run:
    python3 vit/vit_demo.py
"""

from __future__ import annotations

import math


PATCH_GRID = [
    ["background", "background", "background", "background"],
    ["background", "cat_ear", "cat_face", "background"],
    ["sofa", "cat_body", "cat_body", "sofa"],
    ["sofa", "sofa", "cat_tail", "sofa"],
]

FEATURES = ["background", "sofa", "ear", "face", "body", "tail"]

PATCH_EMBEDDINGS = {
    "background": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "sofa": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "cat_ear": [0.0, 0.0, 1.0, 0.2, 0.0, 0.0],
    "cat_face": [0.0, 0.0, 0.3, 1.0, 0.2, 0.0],
    "cat_body": [0.0, 0.1, 0.0, 0.2, 1.0, 0.2],
    "cat_tail": [0.0, 0.0, 0.0, 0.0, 0.2, 1.0],
}

# A learned [CLS] token would be optimized during training. Here we manually set
# it to ask: "which patches look like cat-related parts?"
CLS_QUERY = [0.0, 0.0, 0.9, 1.0, 0.9, 0.8]

CLASS_PROTOTYPES = {
    "cat": [0.0, 0.0, 0.8, 1.0, 0.9, 0.7],
    "sofa": [0.0, 1.0, 0.0, 0.0, 0.1, 0.0],
    "background": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def softmax(values: list[float]) -> list[float]:
    max_value = max(values)
    exp_values = [math.exp(value - max_value) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def weighted_sum(weights: list[float], vectors: list[list[float]]) -> list[float]:
    result = [0.0 for _ in vectors[0]]
    for weight, vector in zip(weights, vectors):
        for index, value in enumerate(vector):
            result[index] += weight * value
    return result


def format_bar(value: float, width: int = 24) -> str:
    filled = round(value * width)
    return "#" * filled + "." * (width - filled)


def print_patch_grid() -> None:
    print("Input image split into 4 x 4 patches:\n")
    for row in PATCH_GRID:
        print(" | ".join(f"{name:^10}" for name in row))
    print()


def print_attention_map(attention: list[float]) -> None:
    print("CLS attention over image patches:")
    print("Higher value means the classifier token focuses more on that patch.\n")
    for row_index in range(4):
        row = attention[row_index * 4 : row_index * 4 + 4]
        print(" ".join(f"{value:0.2f}" for value in row))
    print()


def print_ranked_patches(attention: list[float], patch_names: list[str]) -> None:
    ranked = sorted(
        enumerate(zip(patch_names, attention), start=1),
        key=lambda item: item[1][1],
        reverse=True,
    )
    print("Most attended patches:")
    for patch_index, (name, value) in ranked[:6]:
        print(f"  P{patch_index:02d} {name:<10} {value:0.3f} {format_bar(value)}")
    print()


def print_image_vector(image_vector: list[float]) -> None:
    print("Aggregated image representation:")
    for feature, value in zip(FEATURES, image_vector):
        print(f"  {feature:<10} {value:0.3f} {format_bar(value)}")
    print()


def classify(image_vector: list[float]) -> list[tuple[str, float]]:
    scores = [
        (label, dot(image_vector, prototype))
        for label, prototype in CLASS_PROTOTYPES.items()
    ]
    probabilities = softmax([score for _, score in scores])
    return [
        (label, probability)
        for (label, _), probability in sorted(
            zip(scores, probabilities), key=lambda item: item[1], reverse=True
        )
    ]


def main() -> None:
    patch_names = [patch for row in PATCH_GRID for patch in row]
    patch_vectors = [PATCH_EMBEDDINGS[name] for name in patch_names]

    # Simplified attention:
    # score_i = CLS query dot patch_i key / sqrt(d)
    scale = math.sqrt(len(CLS_QUERY))
    # Make the toy demo easier to read by sharpening the attention distribution.
    # Real ViT models learn this behavior through projection matrices and training.
    attention_sharpness = 4.0
    attention_scores = [
        attention_sharpness * dot(CLS_QUERY, vector) / scale
        for vector in patch_vectors
    ]
    attention = softmax(attention_scores)

    # The [CLS] output is approximated by attention-weighted patch features.
    image_vector = weighted_sum(attention, patch_vectors)
    predictions = classify(image_vector)

    print_patch_grid()
    print_attention_map(attention)
    print_ranked_patches(attention, patch_names)
    print_image_vector(image_vector)

    print("Classification result:")
    for label, probability in predictions:
        print(f"  {label:<10} {probability:0.3f} {format_bar(probability)}")

    print("\nExplanation:")
    print("  The CLS query pays more attention to cat_face, cat_body, cat_ear, and cat_tail.")
    print("  After aggregating those patches, the final vector is closest to the cat prototype.")


if __name__ == "__main__":
    main()
