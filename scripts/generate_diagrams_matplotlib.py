"""Generate high-resolution architecture and concept diagrams using Matplotlib."""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.layer import init_weights


def _setup_style() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = "#E3F2FD",
    edgecolor: str = "#1565C0",
    title_color: str = "#0D47A1",
    fontsize_title: float = 10.5,
    fontsize_body: float = 8.8,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=fontsize_title,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=fontsize_body,
            color="#263238",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize_title,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    color: str = "#37474F",
    rad: float = 0.0,
    linestyle: str = "-",
    label_offset: tuple[float, float] = (0.0, 0.02),
) -> None:
    arrow = patches.FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8,head_width=5",
        linewidth=1.8,
        linestyle=linestyle,
        color=color,
    )
    ax.add_patch(arrow)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
        )


def diagram_01_framework_architecture(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(13, 6.8), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "1. 미니 딥러닝 프레임워크 전체 아키텍처 (Pure NumPy)",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#1A237E",
    )

    _draw_box(
        ax, 0.04, 0.62, 0.22, 0.22,
        "Data Pipeline\n(src/data.py)",
        "• XOR 생성기\n• MNIST UBYTE 파서\n• 커스텀 DataLoader",
        facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20",
    )
    _draw_box(
        ax, 0.34, 0.62, 0.27, 0.22,
        "Layers & Init\n(src/layer.py)",
        "• Linear, ReLU, Sigmoid, Softmax\n• Init: Zero / Random / He / Xavier\n• Sequential, MSE, CrossEntropy",
        facecolor="#E3F2FD", edgecolor="#1565C0", title_color="#0D47A1",
    )
    _draw_box(
        ax, 0.70, 0.62, 0.26, 0.22,
        "Tensor & Ops\n(src/tensor.py)",
        "• data / grad / _backward\n• +, -, *, /, **, @, sum, mean\n• 동적 계산 그래프 노드 생성",
        facecolor="#FFF3E0", edgecolor="#EF6C00", title_color="#E65100",
    )

    _draw_box(
        ax, 0.70, 0.22, 0.26, 0.24,
        "AutoGrad Engine\n(src/autograd.py)",
        "• 반복형 DFS 위상 정렬\n• Chain Rule 역순 전파\n• unbroadcast 축 합산",
        facecolor="#FCE4EC", edgecolor="#C2185B", title_color="#880E4F",
    )
    _draw_box(
        ax, 0.34, 0.22, 0.27, 0.24,
        "Optimizer\n(src/optimizer.py)",
        "• SGD (+Momentum)\n• Adam (1차/2차 모멘트 보정)\n• param.data 갱신 & zero_grad",
        facecolor="#EDE7F6", edgecolor="#5E35B1", title_color="#311B92",
    )
    _draw_box(
        ax, 0.04, 0.22, 0.22, 0.24,
        "Gradient Checker\n(src/grad_check.py)",
        "• 중앙 차분 수치 미분 (ε=1e-5)\n• 해석적 vs 수치 기울기 비교\n• 상대 오차 < 1e-7 증명",
        facecolor="#FFFDE7", edgecolor="#F9A825", title_color="#F57F17",
    )

    _draw_arrow(ax, (0.26, 0.73), (0.34, 0.73), "미니배치 (X, y)", color="#2E7D32", label_offset=(0, 0.04))
    _draw_arrow(ax, (0.61, 0.73), (0.70, 0.73), "순전파 (Forward)", color="#1565C0", label_offset=(0, 0.04))
    _draw_arrow(ax, (0.83, 0.62), (0.83, 0.46), "loss.backward()", color="#C2185B", label_offset=(0.08, 0.0))
    _draw_arrow(ax, (0.70, 0.34), (0.61, 0.34), "param.grad", color="#5E35B1", label_offset=(0, 0.04))
    _draw_arrow(ax, (0.475, 0.46), (0.475, 0.62), "가중치 업데이트", color="#5E35B1", label_offset=(-0.08, 0.0))
    _draw_arrow(ax, (0.26, 0.34), (0.34, 0.34), "검증 대상", color="#F57F17", linestyle="--", label_offset=(0, -0.04))
    _draw_arrow(ax, (0.15, 0.46), (0.34, 0.65), "무결성 체크 (<1e-7)", color="#F57F17", linestyle="--", label_offset=(-0.04, 0.04))

    ax.text(
        0.5,
        0.07,
        "학습 루프: DataLoader → Forward(Tensor 그래프 생성) → Loss → backward()(기울기 계산) → optimizer.step()(가중치 갱신)",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#37474F",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECEFF1", edgecolor="#90A4AE"),
    )

    path = os.path.join(out_dir, "01_framework_architecture.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def diagram_02_computational_graph(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "2. 동적 계산 그래프 & 연쇄 법칙(Chain Rule) 역전파 예시: L = (x·w + b)²",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#1A237E",
    )

    _draw_box(ax, 0.04, 0.64, 0.14, 0.18, "x = 2.0", "dL/dx = 42.0", facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20")
    _draw_box(ax, 0.04, 0.36, 0.14, 0.18, "w = 3.0", "dL/dw = 28.0", facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20")
    _draw_box(ax, 0.28, 0.14, 0.14, 0.18, "b = 1.0", "dL/db = 14.0", facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20")

    _draw_box(ax, 0.28, 0.50, 0.16, 0.20, "u = x * w\n= 6.0", "dL/du = 14.0", facecolor="#E3F2FD", edgecolor="#1565C0", title_color="#0D47A1")
    _draw_box(ax, 0.54, 0.42, 0.16, 0.22, "z = u + b\n= 7.0", "dL/dz = 14.0", facecolor="#FFF3E0", edgecolor="#EF6C00", title_color="#E65100")
    _draw_box(ax, 0.80, 0.42, 0.16, 0.22, "L = z²\n= 49.0", "dL/dL = 1.0", facecolor="#FCE4EC", edgecolor="#C2185B", title_color="#880E4F")

    # Forward arrows (blue)
    _draw_arrow(ax, (0.18, 0.72), (0.28, 0.63), "Forward", color="#1565C0", label_offset=(0, 0.04))
    _draw_arrow(ax, (0.18, 0.46), (0.28, 0.56), "", color="#1565C0")
    _draw_arrow(ax, (0.44, 0.58), (0.54, 0.54), "u=6", color="#1565C0", label_offset=(0, 0.035))
    _draw_arrow(ax, (0.42, 0.25), (0.54, 0.46), "b=1", color="#1565C0", label_offset=(-0.03, 0.03))
    _draw_arrow(ax, (0.70, 0.55), (0.80, 0.55), "z=7", color="#1565C0", label_offset=(0, 0.035))

    # Backward arrows (red dashed)
    _draw_arrow(ax, (0.80, 0.47), (0.70, 0.47), "× 2z = 14", color="#C62828", linestyle="--", label_offset=(0, -0.045))
    _draw_arrow(ax, (0.54, 0.49), (0.44, 0.52), "× 1 = 14", color="#C62828", linestyle="--", label_offset=(0, -0.045))
    _draw_arrow(ax, (0.54, 0.42), (0.42, 0.21), "× 1 = 14", color="#C62828", linestyle="--", label_offset=(0.06, -0.02))
    _draw_arrow(ax, (0.28, 0.66), (0.18, 0.76), "× w(3) = 42", color="#C62828", linestyle="--", label_offset=(0.01, 0.04))
    _draw_arrow(ax, (0.28, 0.52), (0.18, 0.42), "× x(2) = 28", color="#C62828", linestyle="--", label_offset=(0.01, -0.05))

    ax.text(
        0.5,
        0.05,
        "위상 정렬 순서: [x, w, u, b, z, L]  ▶  역전파 실행 순서(reversed): L → z → u, b → x, w  (파란 실선: 순전파 / 빨간 점선: 역전파)",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#263238",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F5F5", edgecolor="#BDBDBD"),
    )

    path = os.path.join(out_dir, "02_computational_graph_autograd.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def diagram_03_gradient_checking(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(12.5, 5.8), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.93,
        "3. 기울기 검증(Gradient Checking) 무결성 진단 파이프라인",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#1A237E",
    )

    _draw_box(
        ax, 0.04, 0.40, 0.18, 0.24,
        "입력 & 가중치\nTensor θ",
        "동일한 입력 x,\n파라미터 θ 고정",
        facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20",
    )

    _draw_box(
        ax, 0.30, 0.62, 0.28, 0.22,
        "경로 A: 해석적 기울기\n(Analytic Gradient)",
        "loss = f(θ)\nloss.backward()\ng_analytic = θ.grad",
        facecolor="#E3F2FD", edgecolor="#1565C0", title_color="#0D47A1",
    )

    _draw_box(
        ax, 0.30, 0.18, 0.28, 0.24,
        "경로 B: 수치 미분 기울기\n(Numerical Gradient)",
        "각 원소 θ_i 에 대해 ε = 1e-5 변동\ng_num = [f(θ+ε) - f(θ-ε)] / (2ε)\n(중앙 차분 공식: O(ε²) 정밀도)",
        facecolor="#FFF3E0", edgecolor="#EF6C00", title_color="#E65100",
    )

    _draw_box(
        ax, 0.66, 0.39, 0.30, 0.26,
        "상대 오차 판정\n(Relative Difference)",
        "err = ||g_a - g_n||₂ / (||g_a||₂ + ||g_n||₂ + 1e-12)\n\n• err ≤ 1e-7 : PASS (역전파 무결성 증명)\n• 본 프로젝트 실측 최대 오차: 3.36e-10",
        facecolor="#FCE4EC", edgecolor="#C2185B", title_color="#880E4F",
    )

    _draw_arrow(ax, (0.22, 0.56), (0.30, 0.72), "자동 미분", color="#1565C0", label_offset=(-0.02, 0.05))
    _draw_arrow(ax, (0.22, 0.48), (0.30, 0.31), "미소 변동 ±ε", color="#EF6C00", label_offset=(-0.03, -0.05))
    _draw_arrow(ax, (0.58, 0.72), (0.66, 0.56), "g_analytic", color="#1565C0", label_offset=(0.03, 0.04))
    _draw_arrow(ax, (0.58, 0.31), (0.66, 0.48), "g_num", color="#EF6C00", label_offset=(0.03, -0.04))

    ax.text(
        0.5,
        0.05,
        "핵심 원리: 역전파 코드(경로 A)가 복잡해져도, 단순 사칙연산 기반의 수치 미분(경로 B)과 비교하면 10⁻¹⁰ 수준으로 버그를 즉시 탐지 가능",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#37474F",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", edgecolor="#FBC02D"),
    )

    path = os.path.join(out_dir, "03_gradient_checking_flow.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def diagram_04_weight_init_variance(out_dir: str) -> str:
    rng = np.random.default_rng(42)
    x0 = rng.normal(0.0, 1.0, size=(256, 128))

    modes = ["zero", "random", "he", "xavier"]
    colors = {"zero": "#D62728", "random": "#FF7F0E", "he": "#1F77B4", "xavier": "#2CA02C"}
    labels = {
        "zero": "Zero (모두 0)",
        "random": "Random N(0,1)",
        "he": "He N(0, √(2/n_in))",
        "xavier": "Xavier N(0, √(2/(n_in+n_out)))",
    }

    layer_stds = {m: [] for m in modes}
    for m in modes:
        h = x0.copy()
        for layer_idx in range(6):
            W = init_weights(128, 128, mode=m, seed=100 + layer_idx)
            h = np.maximum(0.0, h @ W)
            layer_stds[m].append(float(np.std(h)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)

    # Left: Initial weight histograms (Random vs He vs Xavier)
    for m in ["random", "he", "xavier"]:
        W = init_weights(128, 128, mode=m, seed=42).ravel()
        axes[0].hist(W, bins=45, density=True, alpha=0.45, color=colors[m], label=labels[m])
    axes[0].axvline(0.0, color=colors["zero"], linewidth=2.5, linestyle="--", label="Zero (단일 점 0에 집중)")
    axes[0].set_xlim(-3.2, 3.2)
    axes[0].set_title("초기 가중치 분포 비교 (n_in=128, n_out=128)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("가중치 값 (W)")
    axes[0].set_ylabel("확률 밀도 (Density)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.8)

    # Right: Activation std across 6 ReLU layers (log scale)
    layers_x = np.arange(1, 7)
    for m in modes:
        vals = [max(v, 1e-6) for v in layer_stds[m]]
        axes[1].plot(layers_x, vals, marker="o", linewidth=2.3, color=colors[m], label=labels[m])
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda val, _: f"{val:g}"))
    axes[1].axhline(1.0, color="#555555", linestyle=":", linewidth=1.2, label="이상적 표준편차 (≈ 1.0)")
    axes[1].set_title("6층 ReLU 신경망 층별 활성화 출력 표준편차 (로그 스케일)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("은닉층 번호 (Layer Depth)")
    axes[1].set_ylabel("활성화 출력 표준편차 (log scale)")
    axes[1].set_xticks(layers_x)
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "4. 가중치 초기화 전략이 신호 전파(소실·폭주)에 미치는 영향",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    path = os.path.join(out_dir, "04_weight_init_variance.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def diagram_05_broadcasting_unbroadcast(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "5. 텐서 브로드캐스팅(Forward)과 언브로드캐스팅(Backward unbroadcast) 원리",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#1A237E",
    )

    # Top row: Forward broadcasting
    ax.text(0.05, 0.82, "[순전파 Forward] (2, 3) 행렬 X + (1, 3) 편향 b", fontsize=11, fontweight="bold", color="#0D47A1")
    _draw_box(ax, 0.05, 0.56, 0.22, 0.20, "X  shape=(2, 3)", "[[1, 2, 3],\n [4, 5, 6]]", facecolor="#E3F2FD", edgecolor="#1565C0")
    ax.text(0.30, 0.66, "+", ha="center", va="center", fontsize=18, fontweight="bold", color="#1565C0")
    _draw_box(ax, 0.33, 0.56, 0.24, 0.20, "b  shape=(1, 3) → 복제", "[[10, 20, 30]]\n↓ 행 방향 브로드캐스트 ↓\n[[10, 20, 30], [10, 20, 30]]", facecolor="#FFF3E0", edgecolor="#EF6C00", title_color="#E65100")
    _draw_arrow(ax, (0.57, 0.66), (0.66, 0.66), "덧셈", color="#1565C0", label_offset=(0, 0.04))
    _draw_box(ax, 0.66, 0.56, 0.29, 0.20, "Y = X + b  shape=(2, 3)", "[[11, 22, 33],\n [14, 25, 36]]", facecolor="#E8F5E9", edgecolor="#2E7D32", title_color="#1B5E20")

    # Bottom row: Backward unbroadcast
    ax.text(0.05, 0.43, "[역전파 Backward] Y의 기울기 (2, 3)을 원래 b의 모양 (1, 3)으로 합산(sum)", fontsize=11, fontweight="bold", color="#880E4F")
    _draw_box(ax, 0.66, 0.14, 0.29, 0.22, "out.grad  shape=(2, 3)", "[[g11, g12, g13],\n [g21, g22, g23]]\n예: [[1, 2, 3], [4, 5, 6]]", facecolor="#FCE4EC", edgecolor="#C2185B", title_color="#880E4F")
    _draw_arrow(ax, (0.66, 0.25), (0.53, 0.25), "axis=0 합산", color="#C2185B", linestyle="--", label_offset=(0, 0.05))
    _draw_box(ax, 0.24, 0.14, 0.29, 0.22, "unbroadcast(out.grad, (1,3))", "[[g11+g21, g12+g22, g13+g23]]\n예: [[1+4, 2+5, 3+6]]\n= [[5, 7, 9]]  shape=(1, 3)", facecolor="#FFF3E0", edgecolor="#EF6C00", title_color="#E65100")
    _draw_arrow(ax, (0.24, 0.25), (0.19, 0.25), "", color="#C2185B", linestyle="--")
    _draw_box(ax, 0.05, 0.14, 0.14, 0.22, "b.grad\n(1, 3)", "복제되어 쓰인\n모든 행의 책임\n합산 완료!", facecolor="#EDE7F6", edgecolor="#5E35B1", title_color="#311B92", fontsize_title=9.5, fontsize_body=8.2)

    ax.text(
        0.5,
        0.04,
        "핵심: 순전파에서 1개의 편향 b가 배치의 모든 샘플에 복사(Copy)되어 사용되므로, 역전파에서는 모든 샘플에서 온 기울기를 더해서(Sum) b에 전달합니다.",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#263238",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECEFF1", edgecolor="#90A4AE"),
    )

    path = os.path.join(out_dir, "05_broadcasting_unbroadcast.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def diagram_06_linear_relu_sigmoid_2d(out_dir: str) -> str:
    x = np.linspace(-5.0, 5.0, 400)
    y_linear = 2.0 * x + 1.0
    y_relu = np.maximum(0.0, x)
    y_sigmoid = 1.0 / (1.0 + np.exp(-x))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=180)

    # 1. Linear
    ax = axes[0]
    ax.axhline(0, color="#90A4AE", linewidth=1.0)
    ax.axvline(0, color="#90A4AE", linewidth=1.0)
    ax.plot(x, y_linear, color="#1565C0", linewidth=2.6, label="y = 2x + 1")
    pts_x = [-2.0, 0.0, 2.0]
    pts_y = [2.0 * v + 1.0 for v in pts_x]
    ax.scatter(pts_x, pts_y, color="#D32F2F", zorder=5, s=45)
    for px, py in zip(pts_x, pts_y):
        ax.annotate(
            f"({px:g}, {py:g})",
            (px, py),
            textcoords="offset points",
            xytext=(8, -14 if px >= 0 else 8),
            fontsize=8.8,
            fontweight="bold",
            color="#B71C1C",
        )
    ax.set_title("① Linear (선형 함수)\ny = w·x + b  (예: 2x + 1)", fontsize=11.5, fontweight="bold", color="#0D47A1")
    ax.set_xlabel("입력 x")
    ax.set_ylabel("출력 y")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-10, 12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.text(
        0.0, -8.5,
        "항상 곧은 직선!\n(몇 층을 쌓아도 직선 1개와 같음)",
        ha="center", fontsize=8.5, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD", edgecolor="#90CAF9"),
    )

    # 2. ReLU
    ax = axes[1]
    ax.axhline(0, color="#90A4AE", linewidth=1.0)
    ax.axvline(0, color="#90A4AE", linewidth=1.0)
    ax.plot(x, y_relu, color="#EF6C00", linewidth=2.6, label="y = max(0, x)")
    pts_x = [-3.0, 0.0, 3.0]
    pts_y = [max(0.0, v) for v in pts_x]
    ax.scatter(pts_x, pts_y, color="#D32F2F", zorder=5, s=45)
    ax.annotate("(-3, 0)\n음수는 0으로 끔!", (-3.0, 0.0), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.annotate("(0, 0) 꺾임점", (0.0, 0.0), textcoords="offset points", xytext=(10, -16), fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.annotate("(3, 3)\n양수는 통과!", (3.0, 3.0), textcoords="offset points", xytext=(-18, 10), ha="center", fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.set_title("② ReLU (은닉층 활성화)\ny = max(0, x)", fontsize=11.5, fontweight="bold", color="#E65100")
    ax.set_xlabel("입력 x")
    ax.set_ylabel("출력 y")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-1.2, 5.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.text(
        0.0, 4.5,
        "0에서 딱 꺾이는 스위치!\n→ 꺾인 경계선(비선형) 학습 가능",
        ha="center", fontsize=8.5, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3E0", edgecolor="#FFCC80"),
    )

    # 3. Sigmoid
    ax = axes[2]
    ax.axhline(0, color="#90A4AE", linewidth=1.0)
    ax.axvline(0, color="#90A4AE", linewidth=1.0)
    ax.axhline(1.0, color="#2E7D32", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.axhline(0.5, color="#78909C", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.plot(x, y_sigmoid, color="#2E7D32", linewidth=2.6, label="y = 1 / (1 + e^(-x))")
    pts_x = [-4.0, 0.0, 4.0]
    pts_y = [1.0 / (1.0 + np.exp(-v)) for v in pts_x]
    ax.scatter(pts_x, pts_y, color="#D32F2F", zorder=5, s=45)
    ax.annotate("(-4, 0.02)", (-4.0, pts_y[0]), textcoords="offset points", xytext=(8, 10), fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.annotate("(0, 0.50)", (0.0, 0.5), textcoords="offset points", xytext=(8, -14), fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.annotate("(4, 0.98)", (4.0, pts_y[2]), textcoords="offset points", xytext=(-44, -18), fontsize=8.5, fontweight="bold", color="#B71C1C")
    ax.set_title("③ Sigmoid (이진 분류 확률)\ny = 1 / (1 + e⁻ˣ)", fontsize=11.5, fontweight="bold", color="#1B5E20")
    ax.set_xlabel("입력 x")
    ax.set_ylabel("출력 y (확률 0 ~ 1)")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-0.12, 1.18)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.8)
    ax.text(
        -0.3, 0.14,
        "어떤 숫자든 0~1 사이 S자로 압축!\n→ 예/아니오(XOR) 확률 출력용",
        ha="center", fontsize=8.5, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F5E9", edgecolor="#A5D6A7"),
    )

    fig.suptitle(
        "6. Linear vs ReLU vs Sigmoid — 2차원 함수 그래프 한눈에 비교",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    path = os.path.join(out_dir, "06_linear_relu_sigmoid_2d.png")
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def main() -> int:
    _setup_style()
    out_dir = "diagrams"
    os.makedirs(out_dir, exist_ok=True)

    paths = [
        diagram_01_framework_architecture(out_dir),
        diagram_02_computational_graph(out_dir),
        diagram_03_gradient_checking(out_dir),
        diagram_04_weight_init_variance(out_dir),
        diagram_05_broadcasting_unbroadcast(out_dir),
        diagram_06_linear_relu_sigmoid_2d(out_dir),
    ]
    print("Generated Matplotlib diagrams:")
    for p in paths:
        print(f"  - {p} ({os.path.getsize(p):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
