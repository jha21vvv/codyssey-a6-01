"""Unit tests for Tensor operations, broadcasting, and reverse-mode AutoGrad."""

from __future__ import annotations

import unittest

import numpy as np

from src.autograd import unbroadcast
from src.grad_check import check_gradients
from src.tensor import Tensor


class TestTensorAutograd(unittest.TestCase):
    """Verify forward/backward correctness, broadcasting, and edge cases."""

    def test_basic_arithmetic_scalar_and_vector(self) -> None:
        a = Tensor([2.0, -3.0, 4.0])
        b = Tensor([5.0, 2.0, -1.0])
        out = ((a + b) * (a - b) / Tensor([2.0, 4.0, 2.0])).sum()
        out.backward()

        res = check_gradients(
            lambda: ((a + b) * (a - b) / Tensor([2.0, 4.0, 2.0])).sum(),
            [("a", a), ("b", b)],
        )
        self.assertTrue(res["passed"], f"Max err: {res['max_error']}")

    def test_reverse_operators_with_python_scalars(self) -> None:
        x = Tensor([1.5, 2.5, 3.5])
        res = check_gradients(
            lambda: ((10.0 - x) + (3.0 * x) + (6.0 / x) + (2.0 + x)).sum(),
            [("x", x)],
        )
        self.assertTrue(res["passed"])

    def test_broadcasting_unbroadcast_gradients(self) -> None:
        x = Tensor(np.arange(1, 7, dtype=np.float64).reshape(2, 3))
        bias_row = Tensor(np.array([[0.5, -0.5, 1.0]]))
        bias_1d = Tensor(np.array([0.2, 0.3, 0.4]))
        scale_col = Tensor(np.array([[2.0], [3.0]]))

        res = check_gradients(
            lambda: (((x + bias_row + bias_1d) * scale_col) ** 2).mean(),
            [("x", x), ("bias_row", bias_row), ("bias_1d", bias_1d), ("scale_col", scale_col)],
        )
        self.assertTrue(res["passed"])
        self.assertEqual(bias_row.grad.shape, (1, 3))
        self.assertEqual(bias_1d.grad.shape, (3,))
        self.assertEqual(scale_col.grad.shape, (2, 1))

    def test_unbroadcast_scalar_target(self) -> None:
        g = np.ones((2, 3, 4), dtype=np.float64)
        reduced = unbroadcast(g, ())
        self.assertEqual(reduced.shape, ())
        self.assertAlmostEqual(float(reduced), 24.0)

    def test_shared_node_gradient_accumulation(self) -> None:
        x = Tensor([3.0])
        y = x * x + 2.0 * x
        y.backward()
        # d/dx (x^2 + 2x) = 2x + 2 = 8.0 at x=3
        np.testing.assert_allclose(x.grad, np.array([8.0]), rtol=1e-12)

    def test_matmul_2d_and_1d_gradients(self) -> None:
        rng = np.random.default_rng(1)
        a = Tensor(rng.normal(0.0, 1.0, (3, 4)))
        b = Tensor(rng.normal(0.0, 1.0, (4, 2)))
        res_2d = check_gradients(lambda: ((a @ b) ** 2).sum(), [("a", a), ("b", b)])
        self.assertTrue(res_2d["passed"])

        v1 = Tensor([1.0, 2.0, 3.0])
        v2 = Tensor([4.0, -5.0, 6.0])
        res_1d = check_gradients(lambda: (v1 @ v2) ** 2, [("v1", v1), ("v2", v2)])
        self.assertTrue(res_1d["passed"])

    def test_reshape_transpose_exp_log_sum_mean(self) -> None:
        x = Tensor(np.array([[1.2, 0.8, 1.5], [0.5, 2.0, 1.1]]))
        res = check_gradients(
            lambda: (x.reshape(3, 2).T.exp().log().sum(axis=1).mean()),
            [("x", x)],
        )
        self.assertTrue(res["passed"])

    def test_sigmoid_and_softmax_numerical_stability(self) -> None:
        extreme = Tensor(np.array([-1000.0, 0.0, 1000.0]))
        sig = extreme.sigmoid()
        self.assertFalse(np.any(np.isnan(sig.data)))
        self.assertFalse(np.any(np.isinf(sig.data)))
        np.testing.assert_allclose(sig.data, np.array([0.0, 0.5, 1.0]), atol=1e-12)

        logits = Tensor(np.array([[1000.0, 1001.0, 999.0]]))
        probs = logits.softmax(axis=-1)
        self.assertFalse(np.any(np.isnan(probs.data)))
        self.assertAlmostEqual(float(np.sum(probs.data)), 1.0, places=12)

    def test_backward_grad_shape_mismatch_raises(self) -> None:
        x = Tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            x.backward(grad=np.array([1.0, 2.0, 3.0]))

    def test_pow_invalid_exponent_type_raises(self) -> None:
        x = Tensor([1.0, 2.0])
        with self.assertRaises(TypeError):
            _ = x ** "2"  # type: ignore[operator]

    def test_requires_grad_false_skips_grad_update(self) -> None:
        x = Tensor([2.0, 3.0], requires_grad=False)
        w = Tensor([4.0, 5.0], requires_grad=True)
        loss = (x * w).sum()
        loss.backward()
        np.testing.assert_allclose(x.grad, np.zeros(2))
        np.testing.assert_allclose(w.grad, np.array([2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
