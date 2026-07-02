"""Decide whether gathering more data is worth it.

The technique: split the training set into k equal parts, train the same
model on cumulative subsets (part 1, parts 1-2, parts 1-3, ...), and score
each model on a fixed validation set. The shape of the resulting curve
tells you whether more data is likely to help:

* still rising at the right edge  -> more data will probably help
* flat at the right edge          -> performance has saturated; invest in
                                     features/models instead of data

Run:
    python learning_curve.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

K_PARTS = 10  # 7-12 parts is a reasonable range
SEED = 42


def cumulative_learning_curve(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    k: int = K_PARTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Train on cumulative slices of the training data.

    Returns (train_sizes, val_scores).
    """
    n = len(x_train)
    boundaries = [int(n * (i + 1) / k) for i in range(k)]
    sizes, scores = [], []
    for end in boundaries:
        model = LogisticRegression(max_iter=2000)
        model.fit(x_train[:end], y_train[:end])
        pred = model.predict(x_val)
        sizes.append(end)
        scores.append(accuracy_score(y_val, pred))
    return np.array(sizes), np.array(scores)


def saturation_verdict(scores: np.ndarray, tolerance: float = 0.005) -> str:
    """Compare the average gain over the last few slices to a tolerance."""
    tail_gain = (scores[-1] - scores[-4]) / 3  # mean gain per slice, last 3 steps
    if tail_gain > tolerance:
        return (
            f"still improving (~{tail_gain:.4f} accuracy per extra slice) -> "
            "gathering more data will likely help"
        )
    return (
        f"flat tail (~{tail_gain:.4f} accuracy per extra slice) -> "
        "performance has saturated; more data is unlikely to move the needle"
    )


def make_scenarios(rng_seed: int = SEED):
    """Two synthetic datasets that produce the two curve shapes.

    Scenario A: small sample of a hard problem -> curve still rising.
    Scenario B: plenty of data for an easy problem -> curve saturates.
    """
    x_a, y_a = make_classification(
        n_samples=1_500,
        n_features=30,
        n_informative=20,
        n_redundant=5,
        flip_y=0.05,
        class_sep=0.6,
        random_state=rng_seed,
    )
    x_b, y_b = make_classification(
        n_samples=6_000,
        n_features=15,
        n_informative=6,
        n_redundant=3,
        flip_y=0.02,
        class_sep=1.8,
        random_state=rng_seed,
    )
    return ("A: hard problem, little data", x_a, y_a), (
        "B: easy problem, ample data",
        x_b,
        y_b,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, x, y in make_scenarios():
        x_tr, x_val, y_tr, y_val = train_test_split(
            x, y, test_size=0.25, random_state=SEED, stratify=y
        )
        sizes, scores = cumulative_learning_curve(x_tr, y_tr, x_val, y_val)
        fractions = sizes / sizes[-1]
        ax.plot(fractions, scores, marker="o", label=label)
        print(f"Scenario {label}")
        for frac, score in zip(fractions, scores):
            print(f"  {frac:5.0%} of training data -> val accuracy {score:.4f}")
        print(f"  verdict: {saturation_verdict(scores)}\n")

    ax.set_xlabel("Fraction of training data used")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Cumulative-subset learning curves")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("learning_curves.png", dpi=120)
    print("saved learning_curves.png")


if __name__ == "__main__":
    main()
