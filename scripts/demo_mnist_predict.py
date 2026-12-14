"""Evaluator layer-by-layer demo: trace 1 MNIST digit through every layer."""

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
        print(f"[INFO] 캐시된 학습 가중치 로드 완료: {weights_path}")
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
    print(f"[INFO] 1-Epoch 학습 완료 ({time.perf_counter() - t0:.2f}s) → 저장: {weights_path}")
    return model


def _render_ascii(img_28x28: np.ndarray) -> str:
    ramp = " .:-=+*#%@"
    lines: List[str] = []
    for r in range(0, 28, 2):
        row_avg = 0.5 * (img_28x28[r] + img_28x28[r + 1])
        chars = [ramp[min(len(ramp) - 1, int(val * len(ramp)))] for val in row_avg]
        lines.append("    |" + "".join(chars) + "|")
    return "\n".join(lines)


def _fmt_head(arr: np.ndarray, k: int = 5) -> str:
    flat = arr.reshape(-1)
    head = ", ".join(f"{v:+.3f}" for v in flat[:k])
    suffix = f", ... (총 {flat.size}개)" if flat.size > k else ""
    return f"[{head}{suffix}]"


def _save_layer_trace_figure(
    sample_idx: int,
    img_28x28: np.ndarray,
    h1_linear: np.ndarray,
    h1_relu: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    true_lbl: int,
    pred_lbl: int,
    save_path: str,
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), dpi=175)

    # Panel 1: Input Image
    axes[0].imshow(img_28x28, cmap="gray")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_title(f"① 입력 이미지 (샘플 #{sample_idx})\n28×28 → 784개 픽셀", fontsize=10.5, fontweight="bold")

    # Panel 2: Layer 1 Linear (first 5 neurons)
    k = 5
    idx_5 = np.arange(k)
    vals_lin = h1_linear[:k]
    colors_lin = ["#2563EB" if v >= 0 else "#DC2626" for v in vals_lin]
    axes[1].bar(idx_5, vals_lin, color=colors_lin, width=0.58)
    axes[1].axhline(0, color="#334155", linewidth=1.0)
    axes[1].set_xticks(idx_5)
    axes[1].set_xticklabels([f"N{i+1}" for i in idx_5])
    axes[1].set_title("② 1층 Linear (784→128)\n앞 5개 뉴런 출력 (음수 포함)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("출력 값")
    axes[1].grid(True, axis="y", alpha=0.3)

    # Panel 3: After ReLU (first 5 neurons)
    vals_relu = h1_relu[:k]
    colors_relu = ["#EA580C" if v > 0 else "#CBD5E1" for v in vals_relu]
    axes[2].bar(idx_5, vals_relu, color=colors_relu, width=0.58)
    axes[2].axhline(0, color="#334155", linewidth=1.0)
    axes[2].set_xticks(idx_5)
    axes[2].set_xticklabels([f"N{i+1}" for i in idx_5])
    axes[2].set_ylim(min(axes[1].get_ylim()[0], -0.2), max(axes[1].get_ylim()[1], 1.0))
    axes[2].set_title("③ ReLU 통과 후\n앞 5개 (음수는 0으로 차단!)", fontsize=10.5, fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.3)

    # Panel 4: Softmax 0~9 Probabilities
    digits = np.arange(10)
    colors_prob = ["#16A34A" if d == pred_lbl else "#94A3B8" for d in digits]
    axes[3].bar(digits, probs * 100.0, color=colors_prob, width=0.65)
    axes[3].set_xticks(digits)
    axes[3].set_ylim(0, 112)
    axes[3].set_xlabel("숫자 클래스 (0 ~ 9)")
    axes[3].set_ylabel("확률 (%)")
    axes[3].set_title(
        f"④ 2층 Linear + Softmax\n최종 예측: {pred_lbl} ({probs[pred_lbl]*100:.1f}%) / 정답: {true_lbl}",
        fontsize=10.5,
        fontweight="bold",
        color="#15803D" if pred_lbl == true_lbl else "#DC2626",
    )
    axes[3].grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"MNIST 샘플 #{sample_idx} 층별(Layer-by-Layer) 순전파 추적 시연",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=175)
    plt.close(fig)


def main() -> int:
    _configure_utf8_and_fonts()
    parser = argparse.ArgumentParser(
        description="Trace 1 MNIST test sample layer-by-layer through the NumPy MLP."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="MNIST test sample index between 0 and 9999 (default: 0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of leading values to preview per layer (default: 5).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining 1 epoch instead of using cached weights.",
    )
    parser.add_argument(
        "--save-figure",
        action="store_true",
        help="Save layer-by-layer visualization to figures/mnist_demo_predictions.png.",
    )
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist(
        data_dir=os.path.join(ROOT_DIR, "data", "mnist"),
        normalize=True,
        flatten=True,
        auto_download=True,
    )

    idx = args.index
    if not (0 <= idx < X_test.shape[0]):
        raise ValueError(f"Sample index {idx} out of range (0 ~ {X_test.shape[0] - 1}).")

    weights_path = os.path.join(ROOT_DIR, "data", "mnist_demo_weights.npz")
    model = _load_or_train_model(X_train, y_train, weights_path, retrain=args.retrain)

    k = max(1, args.top_k)
    x_raw = X_test[idx : idx + 1]
    img_28x28 = x_raw.reshape(28, 28)
    true_lbl = int(y_test[idx])

    # Layer-by-layer forward trace
    layer1_linear, layer_relu, layer2_linear = model.layers
    t_in = Tensor(x_raw, requires_grad=False)
    t_l1 = layer1_linear(t_in)
    t_relu = layer_relu(t_l1)
    t_l2 = layer2_linear(t_relu)
    t_prob = t_l2.softmax(axis=-1)

    l1_vec = t_l1.data[0]
    relu_vec = t_relu.data[0]
    logits_vec = t_l2.data[0]
    probs_vec = t_prob.data[0]
    pred_lbl = int(np.argmax(probs_vec))
    ok = pred_lbl == true_lbl

    nonzero_pixels = x_raw[0][x_raw[0] > 0]

    print("\n" + "=" * 74)
    print(f"  MNIST 샘플 #{idx} 층별(Layer-by-Layer) 순전파 추적 시연 (앞 {k}개 미리보기)")
    print("=" * 74)

    print(f"\n[STEP 0] 입력 이미지 (28×28 → Flatten 784개, 0~1 정규화)")
    print(_render_ascii(img_28x28))
    print(f"  - shape           : {t_in.shape}")
    print(f"  - 앞 {k}개 픽셀      : {_fmt_head(x_raw[0], k)}")
    print(f"  - 글씨 픽셀(앞 {k}개): {_fmt_head(nonzero_pixels, k)} (활성 픽셀 {nonzero_pixels.size}/784개)")

    print(f"\n[STEP 1] 1층 Linear(784 → 128) : x @ W1 + b1")
    print(f"  - shape           : {t_l1.shape}")
    print(f"  - 앞 {k}개 뉴런 출력 : {_fmt_head(l1_vec, k)}")
    print(f"  - 분포 요약       : 양수 {int(np.sum(l1_vec > 0))}개 / 음수 {int(np.sum(l1_vec <= 0))}개")

    print(f"\n[STEP 2] 은닉층 ReLU() : max(0, z)  ← 음수 차단!")
    print(f"  - shape           : {t_relu.shape}")
    print(f"  - 앞 {k}개 뉴런 출력 : {_fmt_head(relu_vec, k)}")
    print(f"  - 생존 뉴런       : {int(np.sum(relu_vec > 0))} / 128개 활성화 (나머지 0으로 차단)")

    print(f"\n[STEP 3] 2층 Linear(128 → 10) : 숫자 0~9 원시 점수(Logits)")
    print(f"  - shape           : {t_l2.shape}")
    print(f"  - 앞 {k}개(0~{k-1}번)  : {_fmt_head(logits_vec, k)}")
    print(f"  - 최고점 클래스   : 숫자 {int(np.argmax(logits_vec))} (점수 {np.max(logits_vec):+.3f})")

    print(f"\n[STEP 4] Softmax 확률 변환 (0~100%) & 최종 예측")
    top_order = np.argsort(probs_vec)[::-1][:k]
    print(f"  - 상위 {k}개 후보 확률:")
    for rank, digit in enumerate(top_order, start=1):
        pct = probs_vec[digit] * 100.0
        bar = "#" * int(pct // 4)
        mark = " ◀ 최종 예측!" if rank == 1 else ""
        print(f"      {rank}위) 숫자 {digit}: {pct:6.2f}% | {bar}{mark}")

    print("\n" + "=" * 74)
    print(
        f"  FINAL RESULT: 샘플 #{idx} → 예측 숫자 [{pred_lbl}] ({probs_vec[pred_lbl]*100:.2f}%) "
        f"| 실제 정답 [{true_lbl}] → {'[CORRECT]' if ok else '[WRONG]'}"
    )
    if args.save_figure:
        fig_path = os.path.join(ROOT_DIR, "figures", "mnist_demo_predictions.png")
        _save_layer_trace_figure(
            idx, img_28x28, l1_vec, relu_vec, logits_vec, probs_vec, true_lbl, pred_lbl, fig_path
        )
        print("  시각화 저장 완료: figures/mnist_demo_predictions.png")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
