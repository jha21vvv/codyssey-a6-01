"""Initialization comparison experiment (Zero vs Random vs He vs Xavier) with figure generation."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train_xor import train_xor


def _configure_utf8_and_fonts() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def run_init_experiment(
    epochs: int = 100,
    lr: float = 0.05,
    hidden_dim: int = 16,
    seed: int = 42,
    save_path: str = "figures/init_comparison_xor.png",
) -> Dict[str, Any]:
    """Compare Zero, Random, He, and Xavier initializations on XOR and save figure."""
    _configure_utf8_and_fonts()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    modes = ["zero", "random", "he", "xavier"]
    results: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        results[mode] = train_xor(
            init_mode=mode,
            epochs=epochs,
            lr=lr,
            hidden_dim=hidden_dim,
            seed=seed,
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    styles = {
        "zero": ("#D62728", "--", "Zero Init (대칭성 붕괴 실패)"),
        "random": ("#FF7F0E", "-.", "Random Init N(0, 1)"),
        "he": ("#1F77B4", "-", "He Init (ReLU 최적)"),
        "xavier": ("#2CA02C", ":", "Xavier Init (선택 비교)"),
    }
    epoch_axis = np.arange(1, epochs + 1)

    ax_loss, ax_acc = axes
    for mode in modes:
        color, ls, label = styles[mode]
        ax_loss.plot(
            epoch_axis,
            results[mode]["loss_history"],
            color=color,
            linestyle=ls,
            linewidth=2.3,
            label=label,
        )
        ax_acc.plot(
            epoch_axis,
            [a * 100.0 for a in results[mode]["acc_history"]],
            color=color,
            linestyle=ls,
            linewidth=2.3,
            label=label,
        )

    ax_loss.axvline(50, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
    ax_loss.text(51.5, 0.23, "50 Epoch 기준선", fontsize=9, color="#444444")
    ax_loss.axhline(0.1, color="#1F77B4", linestyle="--", linewidth=1.0, alpha=0.5)
    ax_loss.text(2, 0.106, "목표 기준 (Loss < 0.1)", fontsize=8.5, color="#1F77B4")
    ax_loss.set_title("초기화 전략별 XOR 학습 손실(MSE Loss) 변화", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE Loss")
    ax_loss.set_ylim(-0.02, 0.35)
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=9)

    ax_acc.axhline(95.0, color="#2CA02C", linestyle="--", linewidth=1.0, alpha=0.6)
    ax_acc.text(2, 96.0, "목표 기준 (95% 이상)", fontsize=8.5, color="#2CA02C")
    ax_acc.set_title("초기화 전략별 XOR 정확도(Accuracy) 변화", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 108)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="lower right", fontsize=9)

    fig.suptitle(
        "가중치 초기화 비교 실험: Zero vs Random vs He (+Xavier)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=180)
    plt.close(fig)

    return results


def main() -> int:
    _configure_utf8_and_fonts()
    results = run_init_experiment()

    print("=" * 74)
    print("  Initialization Comparison Report (Zero vs Random vs He vs Xavier)")
    print("=" * 74)
    print(f"  {'Init':<10s} | {'Init Loss':>10s} | {'Ep50 Loss':>10s} | {'Ep100 Loss':>10s} | {'Final Acc':>9s}")
    print("-" * 74)
    for mode, res in results.items():
        print(
            f"  {mode:<10s} | {res['initial_loss']:10.6f} | {res['loss_epoch_50']:10.6f} "
            f"| {res['final_loss']:10.6f} | {res['final_accuracy'] * 100:8.1f}%"
        )

    zero_failed = abs(results["zero"]["initial_loss"] - results["zero"]["loss_epoch_50"]) < 1e-6
    he_passed = results["he"]["final_loss"] < 0.1 and results["he"]["final_accuracy"] >= 0.95
    print("-" * 74)
    print(f"  Zero Init symmetry failure reproduced (50 Ep no decrease): {zero_failed}")
    print(f"  He Init XOR convergence (< 0.1 loss & >= 95% acc):        {he_passed}")
    print("  Saved figure: figures/init_comparison_xor.png")
    return 0 if (zero_failed and he_passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
