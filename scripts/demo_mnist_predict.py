"""Evaluator interactive demo: predict MNIST test digit by sample index."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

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


def _build_model(hidden_dim: int = 128, seed: int = 42) -> Sequential:
    return Sequential(
        Linear(784, hidden_dim, init="he", seed=seed),
        ReLU(),
        Linear(hidden_dim, 10, init="he", seed=seed + 1),
    )


def _load_or_train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    weights_path: str,
    retrain: bool = False,
) -> Sequential:
    model = _build_model(hidden_dim=128, seed=42)
    if os.path.exists(weights_path) and not retrain:
        saved = np.load(weights_path)
        for idx, param in enumerate(model.parameters()):
            param.data = saved[f"p{idx}"].astype(np.float64)
        print(f"[INFO] 캐시된 학습 가중치를 불러왔습니다: {weights_path}")
        return model

    t0 = time.perf_counter()
    print("[INFO] 순수 NumPy MLP (784→128→10, He Init + Adam) 1-Epoch 학습 중...")
    loader = DataLoader(X_train, y_train, batch_size=128, shuffle=True, seed=42)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.003)

    for x_np, y_np in loader:
        logits = model(Tensor(x_np, requires_grad=False))
        loss = criterion(logits, y_np)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    np.savez(weights_path, **{f"p{i}": p.data for i, p in enumerate(model.parameters())})
    print(f"[INFO] 1-Epoch 학습 완료 ({time.perf_counter() - t0:.2f}s) → 가중치 저장: {weights_path}")
    return model


def _render_ascii(img_28x28: np.ndarray) -> str:
    """Render a compact 14x28 ASCII art preview of a 28x28 grayscale digit."""
    ramp = " .:-=+*#%@"
    lines: List[str] = []
    for r in range(0, 28, 2):
        row_avg = 0.5 * (img_28x28[r] + img_28x28[r + 1])
        chars = [ramp[min(len(ramp) - 1, int(val * len(ramp)))] for val in row_avg]
        lines.append("    |" + "".join(chars) + "|")
    return "\n".join(lines)


def _save_prediction_grid(
    images_flat: np.ndarray,
    labels: np.ndarray,
    indices: List[int],
    preds: List[int],
    confs: List[float],
    save_path: str,
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    n = len(indices)
    fig, axes = plt.subplots(1, n, figsize=(2.7 * n, 3.3), dpi=170)
    if n == 1:
        axes = [axes]

    for ax, idx, pred, conf in zip(axes, indices, preds, confs):
        img = images_flat[idx].reshape(28, 28)
        true_lbl = int(labels[idx])
        ok = pred == true_lbl
        ax.imshow(img, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        title_color = "#15803D" if ok else "#DC2626"
        ax.set_title(
            f"샘플 #{idx}\n예측: {pred} ({conf * 100:.1f}%)\n정답: {true_lbl} [{'OK' if ok else 'NG'}]",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )

    fig.suptitle(
        "MNIST 테스트 샘플 번호별 예측 시연 결과 (Pure NumPy AutoGrad)",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=170)
    plt.close(fig)


def main() -> int:
    _configure_utf8_and_fonts()
    parser = argparse.ArgumentParser(
        description="Predict MNIST test digits by sample index (0~9999)."
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=[0, 1, 2, 7, 15],
        help="MNIST test sample index(es) between 0 and 9999 (default: 0 1 2 7 15).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining 1 epoch instead of using cached weights.",
    )
    parser.add_argument(
        "--save-figure",
        action="store_true",
        help="Save visual prediction grid to figures/mnist_demo_predictions.png.",
    )
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist(
        data_dir=os.path.join(ROOT_DIR, "data", "mnist"),
        normalize=True,
        flatten=True,
        auto_download=True,
    )

    for idx in args.indices:
        if not (0 <= idx < X_test.shape[0]):
            raise ValueError(f"Sample index {idx} out of range (0 ~ {X_test.shape[0] - 1}).")

    weights_path = os.path.join(ROOT_DIR, "data", "mnist_demo_weights.npz")
    model = _load_or_train_model(X_train, y_train, weights_path, retrain=args.retrain)

    print("\n" + "=" * 68)
    print("  MNIST 테스트 샘플 번호별 숫자 예측 시연 (Pure NumPy MLP)")
    print("=" * 68)

    preds_out: List[int] = []
    confs_out: List[float] = []
    correct_cnt = 0

    for idx in args.indices:
        x_sample = Tensor(X_test[idx : idx + 1], requires_grad=False)
        logits = model(x_sample)
        probs = logits.softmax(axis=-1).data[0]
        top3 = np.argsort(probs)[::-1][:3]
        pred = int(top3[0])
        conf = float(probs[pred])
        true_lbl = int(y_test[idx])
        ok = pred == true_lbl
        correct_cnt += int(ok)
        preds_out.append(pred)
        confs_out.append(conf)

        top3_str = ", ".join(f"{d}({probs[d] * 100:.1f}%)" for d in top3)
        print(f"\n  [샘플 #{idx}] 예측: {pred} ({conf * 100:.2f}%) | 실제 정답: {true_lbl} -> {'CORRECT' if ok else 'WRONG'}")
        print(f"    Top-3 확률: {top3_str}")
        print(_render_ascii(X_test[idx].reshape(28, 28)))

    print("\n" + "=" * 68)
    print(f"  시연 요약: {len(args.indices)}개 중 {correct_cnt}개 정답 ({correct_cnt / len(args.indices) * 100:.1f}%)")
    if args.save_figure:
        fig_path = os.path.join(ROOT_DIR, "figures", "mnist_demo_predictions.png")
        _save_prediction_grid(X_test, y_test, args.indices, preds_out, confs_out, fig_path)
        print(f"  시각화 저장 완료: figures/mnist_demo_predictions.png")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
