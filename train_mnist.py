"""MNIST 1-Epoch classification script using raw UBYTE parser and NumPy AutoGrad."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import DataLoader, load_mnist
from src.layer import CrossEntropyLoss, Linear, ReLU, Sequential
from src.optimizer import Adam
from src.tensor import Tensor


def _configure_utf8_and_fonts() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def evaluate_accuracy(model: Sequential, X: np.ndarray, y: np.ndarray, batch_size: int = 256) -> float:
    """Compute top-1 classification accuracy in mini-batches."""
    correct = 0
    total = X.shape[0]
    for start in range(0, total, batch_size):
        x_batch = Tensor(X[start : start + batch_size], requires_grad=False)
        logits = model(x_batch).data
        preds = np.argmax(logits, axis=1)
        correct += int(np.sum(preds == y[start : start + batch_size]))
    return correct / total


def train_mnist_one_epoch(
    data_dir: str = "data/mnist",
    batch_size: int = 128,
    hidden_dim: int = 128,
    lr: float = 0.003,
    seed: int = 42,
    save_figure: bool = True,
    figure_path: str = "figures/mnist_training_curve.png",
) -> Dict[str, Any]:
    """Train a 2-layer MLP on MNIST for 1 epoch and evaluate test accuracy."""
    _configure_utf8_and_fonts()
    t0 = time.perf_counter()

    X_train, y_train, X_test, y_test = load_mnist(
        data_dir=data_dir,
        normalize=True,
        flatten=True,
        auto_download=True,
    )
    loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)

    model = Sequential(
        Linear(784, hidden_dim, init="he", seed=seed),
        ReLU(),
        Linear(hidden_dim, 10, init="he", seed=seed + 1),
    )
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    step_losses: List[float] = []
    eval_steps: List[int] = []
    eval_accs: List[float] = []

    for step, (x_np, y_np) in enumerate(loader, start=1):
        logits = model(Tensor(x_np, requires_grad=False))
        loss = criterion(logits, y_np)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        step_losses.append(loss.item())
        if step == 1 or step % 100 == 0 or step == len(loader):
            acc = evaluate_accuracy(model, X_test, y_test)
            eval_steps.append(step)
            eval_accs.append(acc)

    elapsed = time.perf_counter() - t0
    final_test_acc = eval_accs[-1]

    if save_figure:
        os.makedirs(os.path.dirname(figure_path) or ".", exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
        steps_x = np.arange(1, len(step_losses) + 1)

        axes[0].plot(steps_x, step_losses, color="#1F77B4", alpha=0.35, label="Mini-batch Loss")
        window = 15
        if len(step_losses) >= window:
            smooth = np.convolve(step_losses, np.ones(window) / window, mode="valid")
            axes[0].plot(
                steps_x[window - 1 :],
                smooth,
                color="#0D47A1",
                linewidth=2.2,
                label="이동 평균 Loss (15-step)",
            )
        axes[0].set_title("MNIST 1-Epoch 미니배치 Cross-Entropy Loss", fontsize=11.5, fontweight="bold")
        axes[0].set_xlabel("Iteration (Mini-batch Step)")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(
            eval_steps,
            [a * 100.0 for a in eval_accs],
            marker="o",
            color="#2CA02C",
            linewidth=2.3,
            label="Test Accuracy (%)",
        )
        axes[1].axhline(80.0, color="#D62728", linestyle="--", linewidth=1.2, label="합격 기준 (80%)")
        for sx, sa in zip(eval_steps, eval_accs):
            axes[1].annotate(
                f"{sa * 100:.1f}%",
                (sx, sa * 100.0),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
            )
        axes[1].set_title("MNIST 1-Epoch 테스트 정확도 추이", fontsize=11.5, fontweight="bold")
        axes[1].set_xlabel("Iteration (Mini-batch Step)")
        axes[1].set_ylabel("Test Accuracy (%)")
        axes[1].set_ylim(0, 105)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="lower right")

        fig.suptitle(
            f"MNIST 1-Epoch 학습 결과 (최종 테스트 정확도: {final_test_acc * 100:.2f}%)",
            fontsize=13.5,
            fontweight="bold",
            y=1.01,
        )
        plt.tight_layout()
        fig.savefig(figure_path, bbox_inches="tight", dpi=180)
        plt.close(fig)

    return {
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "num_steps": len(step_losses),
        "initial_loss": step_losses[0],
        "final_loss": step_losses[-1],
        "test_accuracy": final_test_acc,
        "elapsed_sec": elapsed,
        "eval_checkpoints": list(zip(eval_steps, eval_accs)),
        "figure_path": figure_path if save_figure else None,
    }


def main() -> int:
    _configure_utf8_and_fonts()
    print("=" * 66)
    print("  MNIST 1-Epoch Training (Pure NumPy AutoGrad + UBYTE Parser)")
    print("=" * 66)

    result = train_mnist_one_epoch()
    for step, acc in result["eval_checkpoints"]:
        print(f"  Step {step:4d}/{result['num_steps']} | Test Accuracy: {acc * 100:6.2f}%")

    print("-" * 66)
    print(f"  Initial Loss  : {result['initial_loss']:.4f}")
    print(f"  Final Loss    : {result['final_loss']:.4f}")
    print(f"  Test Accuracy : {result['test_accuracy'] * 100:.2f}% (Target >= 80.0%)")
    print(f"  Elapsed Time  : {result['elapsed_sec']:.2f}s")
    print(f"  Saved Figure  : {result['figure_path']}")
    passed = result["test_accuracy"] >= 0.80
    print(f"  Status        : {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
