"""Unit tests for Layers, Initializers, Loss Functions, Optimizers, and GradCheck."""

from __future__ import annotations

import unittest

import numpy as np

from src.grad_check import check_gradients, numerical_gradient, relative_error
from src.layer import (
    CrossEntropyLoss,
    Linear,
    MSELoss,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    init_weights,
)
from src.optimizer import SGD, Adam
from src.tensor import Tensor


class TestLayersAndOptimizers(unittest.TestCase):
    """Verify layers, all 4 init modes, losses, SGD/Adam, and error handling."""

    def test_all_four_initializations(self) -> None:
        w_zero = init_weights(100, 50, mode="zero", seed=1)
        self.assertTrue(np.all(w_zero == 0.0))

        w_rand = init_weights(500, 500, mode="random", seed=1)
        self.assertAlmostEqual(float(np.std(w_rand)), 1.0, delta=0.05)

        w_he = init_weights(500, 500, mode="he", seed=1)
        expected_he = np.sqrt(2.0 / 500.0)
        self.assertAlmostEqual(float(np.std(w_he)), expected_he, delta=0.01)

        w_xavier = init_weights(500, 500, mode="xavier", seed=1)
        expected_xavier = np.sqrt(2.0 / 1000.0)
        self.assertAlmostEqual(float(np.std(w_xavier)), expected_xavier, delta=0.01)

    def test_invalid_init_and_dimensions_raise(self) -> None:
        with self.assertRaises(ValueError):
            init_weights(4, 3, mode="unknown")
        with self.assertRaises(ValueError):
            init_weights(0, 3, mode="he")
        with self.assertRaises(ValueError):
            init_weights(4, -2, mode="he")

    def test_all_layers_gradient_checking_under_1e7(self) -> None:
        rng = np.random.default_rng(123)
        x = Tensor(rng.normal(0.0, 0.7, (4, 5)))
        y_cls = np.array([0, 2, 1, 2], dtype=np.int64)
        model = Sequential(
            Linear(5, 6, init="xavier", seed=1),
            Sigmoid(),
            Linear(6, 3, init="xavier", seed=2),
        )
        ce = CrossEntropyLoss()

        res = check_gradients(
            lambda: ce(model(x), y_cls),
            [("x", x)] + model.named_parameters("net"),
            eps=1e-5,
            tol=1e-7,
        )
        self.assertTrue(res["passed"])
        self.assertLess(res["max_error"], 1e-7)

    def test_softmax_and_relu_layers_gradient_checking(self) -> None:
        x_sm = Tensor(np.array([[0.3, -0.5, 1.2], [-0.8, 0.4, 0.1]]))
        w = Tensor(np.array([[1.0, -0.5, 0.2], [0.3, 0.7, -1.1]]), requires_grad=False)
        sm = Softmax(axis=-1)
        res_sm = check_gradients(lambda: (sm(x_sm) * w).sum(), [("x_sm", x_sm)])
        self.assertTrue(res_sm["passed"])

        x_relu = Tensor(np.array([[0.5, -0.4, 1.2], [-1.3, 0.8, -0.2]]))
        relu = ReLU()
        res_relu = check_gradients(lambda: (relu(x_relu) * w).sum(), [("x_relu", x_relu)])
        self.assertTrue(res_relu["passed"])

    def test_cross_entropy_one_hot_and_invalid_shapes(self) -> None:
        logits = Tensor(np.array([[1.0, 2.0, 0.5], [0.1, -0.2, 0.3]]))
        one_hot = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        ce = CrossEntropyLoss()
        loss_oh = ce(logits, one_hot)
        loss_idx = ce(logits, np.array([1, 2]))
        self.assertAlmostEqual(loss_oh.item(), loss_idx.item(), places=12)

        with self.assertRaises(ValueError):
            ce(Tensor([1.0, 2.0]), np.array([0]))
        with self.assertRaises(ValueError):
            ce(logits, np.array([0, 1, 2]))

    def test_sgd_and_adam_reduce_quadratic_loss(self) -> None:
        for opt_cls, kwargs in [
            (SGD, {"lr": 0.1, "momentum": 0.0}),
            (SGD, {"lr": 0.1, "momentum": 0.8}),
            (Adam, {"lr": 0.25}),
        ]:
            param = Tensor([5.0, -3.0])
            opt = opt_cls([param], **kwargs)
            init_loss = ((param ** 2).sum()).item()
            for _ in range(40):
                loss = (param ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            final_loss = ((param ** 2).sum()).item()
            self.assertLess(final_loss, init_loss * 0.05)

    def test_optimizer_and_gradcheck_validation_errors(self) -> None:
        p = Tensor([1.0])
        with self.assertRaises(ValueError):
            SGD([p], lr=0.0)
        with self.assertRaises(ValueError):
            SGD([p], lr=0.01, momentum=1.0)
        with self.assertRaises(ValueError):
            Adam([p], lr=0.01, betas=(1.0, 0.999))
        with self.assertRaises(ValueError):
            Adam([p], lr=0.01, eps=0.0)
        with self.assertRaises(ValueError):
            numerical_gradient(lambda: p.sum(), p, eps=0.0)

        self.assertAlmostEqual(relative_error(np.zeros(3), np.zeros(3)), 0.0)

    def test_zero_init_symmetry_failure_on_xor(self) -> None:
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([[0.0], [1.0], [1.0], [0.0]])
        model = Sequential(
            Linear(2, 8, init="zero", seed=42),
            ReLU(),
            Linear(8, 1, init="zero", seed=43),
            Sigmoid(),
        )
        criterion = MSELoss()
        optimizer = Adam(model.parameters(), lr=0.05)

        losses = []
        for _ in range(50):
            loss = criterion(model(Tensor(X, requires_grad=False)), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        self.assertAlmostEqual(losses[0], 0.25, places=6)
        self.assertAlmostEqual(losses[-1], 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
