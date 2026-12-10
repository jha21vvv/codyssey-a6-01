"""Gradient Checking verification script across all ops, layers, and MLPs."""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import numpy as np

from src.grad_check import check_gradients
from src.layer import CrossEntropyLoss, Linear, MSELoss, ReLU, Sequential, Sigmoid, Softmax
from src.tensor import Tensor


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def run_all_gradient_checks(eps: float = 1e-5, tol: float = 1e-7) -> List[Dict[str, Any]]:
    """Run gradient checking across arithmetic, broadcasting, layers, losses, and MLPs."""
    rng = np.random.default_rng(42)
    reports: List[Dict[str, Any]] = []

    # 1. Arithmetic & Broadcasting
    a = Tensor(rng.normal(0.5, 0.4, (3, 4)))
    b = Tensor(rng.normal(1.2, 0.3, (1, 4)))
    c = Tensor(rng.normal(2.0, 0.2, (3, 1)))

    def loss_arith() -> Tensor:
        return (((a + b) * c - a / (b + 3.0)) ** 2).mean()

    res_arith = check_gradients(loss_arith, [("a", a), ("b", b), ("c", c)], eps=eps, tol=tol)
    reports.append({"name": "Arithmetic & Broadcasting (+,-,*,/,**)", **res_arith})

    # 2. Linear Layer
    x_lin = Tensor(rng.normal(0.0, 1.0, (4, 5)))
    lin = Linear(5, 3, init="he", seed=10)
    y_lin = rng.normal(0.0, 1.0, (4, 3))
    mse = MSELoss()

    def loss_linear() -> Tensor:
        return mse(lin(x_lin), y_lin)

    res_lin = check_gradients(
        loss_linear,
        [("input", x_lin)] + lin.named_parameters("linear"),
        eps=eps,
        tol=tol,
    )
    reports.append({"name": "Linear + MSELoss", **res_lin})

    # 3. ReLU Layer (keep inputs away from 0 kink for smooth central diff)
    raw_relu = rng.choice([-1.0, 1.0], size=(4, 5)) * rng.uniform(0.3, 1.5, size=(4, 5))
    x_relu = Tensor(raw_relu)
    relu = ReLU()
    w_relu = Tensor(rng.normal(0.0, 1.0, (4, 5)), requires_grad=False)

    def loss_relu() -> Tensor:
        return (relu(x_relu) * w_relu).sum()

    res_relu = check_gradients(loss_relu, [("input", x_relu)], eps=eps, tol=tol)
    reports.append({"name": "ReLU Layer", **res_relu})

    # 4. Sigmoid Layer
    x_sig = Tensor(rng.normal(0.0, 1.0, (4, 5)))
    sig = Sigmoid()
    w_sig = Tensor(rng.normal(0.0, 1.0, (4, 5)), requires_grad=False)

    def loss_sig() -> Tensor:
        return (sig(x_sig) * w_sig).sum()

    res_sig = check_gradients(loss_sig, [("input", x_sig)], eps=eps, tol=tol)
    reports.append({"name": "Sigmoid Layer", **res_sig})

    # 5. Softmax Layer
    x_sm = Tensor(rng.normal(0.0, 1.0, (4, 5)))
    sm = Softmax(axis=-1)
    w_sm = Tensor(rng.normal(0.0, 1.0, (4, 5)), requires_grad=False)

    def loss_sm() -> Tensor:
        return (sm(x_sm) * w_sm).sum()

    res_sm = check_gradients(loss_sm, [("input", x_sm)], eps=eps, tol=tol)
    reports.append({"name": "Softmax Layer", **res_sm})

    # 6. CrossEntropyLoss + 2-Layer MLP (Linear -> Sigmoid -> Linear -> CE)
    x_mlp = Tensor(rng.normal(0.0, 0.8, (5, 4)))
    y_mlp = np.array([0, 2, 1, 2, 0], dtype=np.int64)
    mlp = Sequential(
        Linear(4, 6, init="xavier", seed=7),
        Sigmoid(),
        Linear(6, 3, init="xavier", seed=8),
    )
    ce = CrossEntropyLoss()

    def loss_mlp() -> Tensor:
        return ce(mlp(x_mlp), y_mlp)

    res_mlp = check_gradients(
        loss_mlp,
        [("input", x_mlp)] + mlp.named_parameters("mlp"),
        eps=eps,
        tol=tol,
    )
    reports.append({"name": "2-Layer MLP (Linear+Sigmoid+Linear+CE)", **res_mlp})

    # 7. 2-Layer ReLU MLP (inputs carefully away from ReLU kink)
    x_rmlp = Tensor(rng.uniform(0.4, 1.2, (4, 3)))
    rmlp = Sequential(
        Linear(3, 4, init="he", seed=99),
        ReLU(),
        Linear(4, 2, init="he", seed=100),
    )
    y_rmlp = np.array([1, 0, 1, 0], dtype=np.int64)

    def loss_rmlp() -> Tensor:
        return ce(rmlp(x_rmlp), y_rmlp)

    res_rmlp = check_gradients(
        loss_rmlp,
        [("input", x_rmlp)] + rmlp.named_parameters("relu_mlp"),
        eps=eps,
        tol=tol,
    )
    reports.append({"name": "2-Layer ReLU MLP (Linear+ReLU+Linear+CE)", **res_rmlp})

    return reports


def main() -> int:
    _configure_utf8()
    print("=" * 72)
    print("  Gradient Checking Verification Report (eps=1e-5, tolerance=1e-7)")
    print("=" * 72)

    reports = run_all_gradient_checks()
    overall_passed = True

    for item in reports:
        status = "PASS" if item["passed"] else "FAIL"
        overall_passed = overall_passed and item["passed"]
        print(f"\n[{status}] {item['name']} (max_err={item['max_error']:.3e})")
        for param_name, info in item["details"].items():
            p_status = "OK" if info["passed"] else "NG"
            print(
                f"   - {param_name:<24s} shape={str(info['shape']):<10s} "
                f"rel_err={info['relative_error']:.3e} [{p_status}]"
            )

    print("\n" + "=" * 72)
    print(f"  OVERALL RESULT: {'ALL PASSED (< 1e-7)' if overall_passed else 'FAILED'}")
    print("=" * 72)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
