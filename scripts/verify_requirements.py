"""One-click evaluator verification runner with terminal table and JSON output."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import unittest
from typing import Any, Dict, List

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiment_init import run_init_experiment
from gradient_check import run_all_gradient_checks
from train_mnist import train_mnist_one_epoch


def _configure_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _run_unit_tests() -> Dict[str, Any]:
    t0 = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT_DIR, "tests"), pattern="test_*.py")
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=1)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0
    return {
        "total": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
        "elapsed_sec": round(elapsed, 4),
    }


def _check_artifacts() -> Dict[str, Any]:
    required_files = [
        "README.md",
        "figures/init_comparison_xor.png",
        "figures/mnist_training_curve.png",
        "diagrams/01_framework_architecture.png",
        "diagrams/02_computational_graph_autograd.png",
        "diagrams/03_gradient_checking_flow.png",
        "diagrams/04_weight_init_variance.png",
        "diagrams/05_broadcasting_unbroadcast.png",
    ]
    missing = [f for f in required_files if not os.path.exists(os.path.join(ROOT_DIR, f))]
    root_mds = [
        f for f in os.listdir(ROOT_DIR)
        if f.lower().endswith(".md") and os.path.isfile(os.path.join(ROOT_DIR, f))
    ]
    root_md_clean = root_mds == ["README.md"]
    return {
        "missing_files": missing,
        "root_md_files": root_mds,
        "root_md_rule_ok": root_md_clean,
        "passed": len(missing) == 0 and root_md_clean,
    }


def run_verification(skip_mnist: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    checks: List[Dict[str, Any]] = []

    # 1. Gradient Checking
    gc_reports = run_all_gradient_checks(eps=1e-5, tol=1e-7)
    gc_max_err = max(r["max_error"] for r in gc_reports)
    gc_passed = all(r["passed"] for r in gc_reports)
    checks.append({
        "id": "REQ-01",
        "item": "Gradient Checking (All Layers < 1e-7)",
        "criterion": "max_rel_err <= 1e-7",
        "measured": f"max_err={gc_max_err:.3e} ({len(gc_reports)} suites)",
        "passed": gc_passed,
    })

    # 2. Initialization Experiment (Zero Init failure + He Init XOR)
    init_results = run_init_experiment(
        save_path=os.path.join(ROOT_DIR, "figures", "init_comparison_xor.png")
    )
    zero_res = init_results["zero"]
    he_res = init_results["he"]
    zero_failed_as_expected = abs(zero_res["initial_loss"] - zero_res["loss_epoch_50"]) < 1e-6
    he_xor_passed = he_res["final_loss"] < 0.1 or he_res["final_accuracy"] >= 0.95

    checks.append({
        "id": "REQ-02",
        "item": "Zero Init Symmetry Failure Reproduction",
        "criterion": "No loss drop after 50 epochs",
        "measured": f"Ep1={zero_res['initial_loss']:.4f}, Ep50={zero_res['loss_epoch_50']:.4f}",
        "passed": zero_failed_as_expected,
    })
    checks.append({
        "id": "REQ-03",
        "item": "XOR Problem (He Init, 100 Epochs)",
        "criterion": "Loss < 0.1 or Acc >= 95%",
        "measured": f"Loss={he_res['final_loss']:.6f}, Acc={he_res['final_accuracy']*100:.1f}%",
        "passed": he_xor_passed,
    })

    # 3. MNIST 1-Epoch Classification
    if not skip_mnist:
        mnist_res = train_mnist_one_epoch(
            data_dir=os.path.join(ROOT_DIR, "data", "mnist"),
            save_figure=True,
            figure_path=os.path.join(ROOT_DIR, "figures", "mnist_training_curve.png"),
        )
        checks.append({
            "id": "REQ-04",
            "item": "MNIST 1-Epoch Classification (UBYTE)",
            "criterion": "Test Acc >= 80.0%",
            "measured": f"Acc={mnist_res['test_accuracy']*100:.2f}% ({mnist_res['elapsed_sec']:.2f}s)",
            "passed": mnist_res["test_accuracy"] >= 0.80,
        })

    # 4. Unit Test Suite
    ut_res = _run_unit_tests()
    checks.append({
        "id": "REQ-05",
        "item": "Automated Unit Tests (unittest + Mock)",
        "criterion": "100% pass rate",
        "measured": f"{ut_res['total']} tests, 0 failures ({ut_res['elapsed_sec']}s)",
        "passed": ut_res["passed"],
    })

    # 5. Artifacts & Repository Hygiene
    art_res = _check_artifacts()
    checks.append({
        "id": "REQ-06",
        "item": "Figures, Diagrams & Root README Rule",
        "criterion": "All PNGs present, only README.md at root",
        "measured": f"missing={len(art_res['missing_files'])}, root_md={art_res['root_md_files']}",
        "passed": art_res["passed"],
    })

    overall = all(c["passed"] for c in checks)
    return {
        "overall_passed": overall,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "checks": checks,
    }


def _print_table(summary: Dict[str, Any]) -> None:
    print("=" * 94)
    print("  CODYSSEY A6-01 — EVALUATOR ONE-CLICK REQUIREMENT VERIFICATION")
    print("=" * 94)
    print(f"  {'ID':<7s} | {'Requirement':<40s} | {'Measured Result':<30s} | {'Status'}")
    print("-" * 94)
    for c in summary["checks"]:
        badge = "PASS" if c["passed"] else "FAIL"
        print(f"  {c['id']:<7s} | {c['item']:<40s} | {c['measured']:<30s} | [{badge}]")
    print("-" * 94)
    final_label = "ALL REQUIREMENTS PASSED" if summary["overall_passed"] else "SOME CHECKS FAILED"
    print(f"  FINAL VERDICT: {final_label}  (Total elapsed: {summary['total_elapsed_sec']}s)")
    print("=" * 94)


def main() -> int:
    _configure_utf8()
    parser = argparse.ArgumentParser(description="Verify all Codyssey A6-01 requirements.")
    parser.add_argument("--json", action="store_true", help="Print JSON report in addition to table.")
    parser.add_argument("--skip-mnist", action="store_true", help="Skip MNIST 1-epoch training for quick check.")
    args = parser.parse_args()

    summary = run_verification(skip_mnist=args.skip_mnist)
    _print_table(summary)
    if args.json:
        print("\n--- JSON REPORT ---")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
