"""Unit tests for custom DataLoader, XOR dataset, and Mock-based MNIST UBYTE parser."""

from __future__ import annotations

import gzip
import os
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.data import (
    MNIST_FILES,
    DataLoader,
    download_mnist,
    load_mnist,
    make_xor_dataset,
    parse_idx_images,
    parse_idx_labels,
)


def _write_fake_idx_images(path: str, images: np.ndarray, magic: int = 2051) -> None:
    n, h, w = images.shape
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">IIII", magic, n, h, w))
        f.write(images.astype(np.uint8).tobytes())


def _write_fake_idx_labels(path: str, labels: np.ndarray, magic: int = 2049) -> None:
    n = labels.shape[0]
    with gzip.open(path, "wb") as f:
        f.write(struct.pack(">II", magic, n))
        f.write(labels.astype(np.uint8).tobytes())


class TestDataPipeline(unittest.TestCase):
    """Verify DataLoader, XOR generation, and offline Mock MNIST UBYTE parsing."""

    def test_dataloader_batching_shuffling_and_len(self) -> None:
        X = np.arange(20).reshape(10, 2)
        y = np.arange(10)
        loader = DataLoader(X, y, batch_size=3, shuffle=True, seed=7)
        self.assertEqual(len(loader), 4)

        batches = list(loader)
        self.assertEqual([b[0].shape[0] for b in batches], [3, 3, 3, 1])
        reconstructed_y = np.concatenate([b[1] for b in batches])
        np.testing.assert_array_equal(np.sort(reconstructed_y), y)

    def test_dataloader_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            DataLoader(np.zeros((0, 2)), np.zeros((0,)), batch_size=2)
        with self.assertRaises(ValueError):
            DataLoader(np.zeros((4, 2)), np.zeros((3,)), batch_size=2)
        with self.assertRaises(ValueError):
            DataLoader(np.zeros((4, 2)), np.zeros((4,)), batch_size=0)

    def test_make_xor_dataset(self) -> None:
        X, y = make_xor_dataset()
        self.assertEqual(X.shape, (4, 2))
        self.assertEqual(y.shape, (4, 1))
        X_rep, y_rep = make_xor_dataset(repeat=3)
        self.assertEqual(X_rep.shape, (12, 2))
        self.assertEqual(y_rep.shape, (12, 1))
        with self.assertRaises(ValueError):
            make_xor_dataset(repeat=0)

    def test_mnist_idx_parser_and_loader_with_mock_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_imgs = np.arange(2 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4)
            train_lbls = np.array([3, 7], dtype=np.uint8)
            test_imgs = np.full((1, 4, 4), 255, dtype=np.uint8)
            test_lbls = np.array([9], dtype=np.uint8)

            _write_fake_idx_images(os.path.join(tmpdir, MNIST_FILES["train_images"]), train_imgs)
            _write_fake_idx_labels(os.path.join(tmpdir, MNIST_FILES["train_labels"]), train_lbls)
            _write_fake_idx_images(os.path.join(tmpdir, MNIST_FILES["test_images"]), test_imgs)
            _write_fake_idx_labels(os.path.join(tmpdir, MNIST_FILES["test_labels"]), test_lbls)

            X_tr, y_tr, X_te, y_te = load_mnist(
                data_dir=tmpdir,
                normalize=True,
                flatten=True,
                auto_download=False,
            )
            self.assertEqual(X_tr.shape, (2, 16))
            self.assertEqual(y_tr.tolist(), [3, 7])
            self.assertEqual(X_te.shape, (1, 16))
            np.testing.assert_allclose(X_te, np.ones((1, 16)))
            self.assertEqual(y_te.tolist(), [9])

    def test_corrupted_idx_magic_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_img = os.path.join(tmpdir, "bad_img.gz")
            bad_lbl = os.path.join(tmpdir, "bad_lbl.gz")
            _write_fake_idx_images(bad_img, np.zeros((1, 2, 2), dtype=np.uint8), magic=9999)
            _write_fake_idx_labels(bad_lbl, np.zeros((1,), dtype=np.uint8), magic=8888)

            with self.assertRaises(ValueError):
                parse_idx_images(bad_img)
            with self.assertRaises(ValueError):
                parse_idx_labels(bad_lbl)

    def test_download_mnist_uses_urlretrieve_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("src.data.urllib.request.urlretrieve") as mock_fetch:
                download_mnist(data_dir=tmpdir, base_url="https://example.test/mnist")
                self.assertEqual(mock_fetch.call_count, 4)

    def test_load_mnist_missing_file_raises_when_no_autodownload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                load_mnist(data_dir=tmpdir, auto_download=False)


if __name__ == "__main__":
    unittest.main()
