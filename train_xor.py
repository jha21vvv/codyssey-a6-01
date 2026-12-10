"""XOR classification training script using the NumPy AutoGrad framework."""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import numpy as np

from src.data import make_xor_dataset
from src.layer import Linear, MSELoss, ReLU, Sequential, Sigmoid
from src.optimizer import Adam
from src.tensor import Tensor


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def train_xor(
    init_mode: str = "he",
    epochs: int = 100,
    lr: float = 0.05,
    hidden_dim: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a 2-layer MLP on XOR and return loss/accuracy history."""
    X_np, y_np = make_xor_dataset()
    model = Sequential(
        Linear(2, hidden_dim, init=init_mode, seed=seed),
        ReLU(),
        Linear(hidden_dim, 1, init=init_mode, seed=seed + 1),
        Sigmoid(),
    )
    criterion = MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)

    loss_history: List[float] = []
    acc_history: List[float] = []

    for _ in range(epochs):
        x_t = Tensor(X_np, requires_grad=False)
        preds = model(x_t)
        loss = criterion(preds, y_np)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred_labels = (preds.data >= 0.5).astype(np.float64)
        acc = float(np.mean(pred_labels == y_np))
        loss_history.append(loss.item())
        acc_history.append(acc)

    final_preds = model(Tensor(X_np, requires_grad=False)).data
    final_acc = float(np.mean((final_preds >= 0.5).astype(np.float64) == y_np))

    return {
        "init_mode": init_mode,
        "epochs": epochs,
        "initial_loss": loss_history[0],
        "loss_epoch_50": loss_history[min(49, len(loss_history) - 1)],
        "final_loss": loss_history[-1],
        "final_accuracy": final_acc,
        "loss_history": loss_history,
        "acc_history": acc_history,
        "predictions": final_preds.reshape(-1).tolist(),
    }


def main() -> int:
    _configure_utf8()
    result = train_xor(init_mode="he", epochs=100, lr=0.05, hidden_dim=16, seed=42)

    print("=" * 64)
    print("  XOR Training Verification (He Init + Adam, 100 Epochs)")
    print("=" * 64)
    for ep in [1, 20, 40, 60, 80, 100]:
        print(
            f"  Epoch {ep:3d} | Loss: {result['loss_history'][ep - 1]:.6f} "
            f"| Acc: {result['acc_history'][ep - 1] * 100:5.1f}%"
        )

    print("\n  Final Predictions:")
    X_np, y_np = make_xor_dataset()
    for x_row, y_true, y_pred in zip(X_np, y_np.reshape(-1), result["predictions"]):
        print(f"   Input {x_row.astype(int).tolist()} -> Pred: {y_pred:.4f} (Target: {int(y_true)})")

    passed = result["final_loss"] < 0.1 or result["final_accuracy"] >= 0.95
    print("\n  Status:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
