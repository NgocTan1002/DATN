"""PREGATE-02-FIX2: kiểm tắt TF32 trên CUDA và tiêu chí D034 cho mọi họ XLS-R."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import evaluate_full_split as evaluate

PINNED = {"torch": "2.11.0+cu130", "cuda": "13.0", "transformers": "4.57.6", "numpy": "2.1.3"}


def _sigmoid(logit: float) -> float:
    return float(1.0 / (1.0 + math.exp(-logit)))


class ReproductionD034AllXLSRTests(unittest.TestCase):
    """Kiểm tiêu chí D034 áp cho X0, X1, X1R, X1-scale2 và giữ nguyên tiêu chí B0."""

    def test_saturated_float32_passes_and_unsaturated_fails_for_x0_x1_scale2(self) -> None:
        sat = float(np.float32(0.999999166))
        sat_logit = float(evaluate.shared.stable_logit([sat])[0])
        sat_raw = sat_logit + 0.069
        sat_record = {"file": "sat", "score": _sigmoid(sat_raw), "raw_logit": sat_raw}
        sat_ref = {"sat": {"score": sat}}

        unsat = float(np.float32(0.5))
        unsat_logit = float(evaluate.shared.stable_logit([unsat])[0])
        unsat_raw = unsat_logit + 0.2
        mixed_records = [
            sat_record,
            {"file": "unsat", "score": _sigmoid(unsat_raw), "raw_logit": unsat_raw},
        ]
        mixed_ref = {"sat": {"score": sat}, "unsat": {"score": unsat}}

        for family in ("X0", "X1", "X1R", "X1-scale2"):
            with self.subTest(family=family):
                passed = evaluate.reproduction([sat_record], sat_ref, 0.5, family)
                self.assertEqual(passed["criterion"], "D034")
                self.assertTrue(passed["passed"])
                self.assertGreater(passed["max_float32_gap_logit"], 0.05)
                self.assertEqual(passed["samples_over_0_05_without_gap"], 1)

                failed = evaluate.reproduction(mixed_records, mixed_ref, 0.5, family)
                self.assertEqual(failed["criterion"], "D034")
                self.assertFalse(failed["passed"])
                self.assertGreater(failed["max_excess_over_tolerance"], 0.0)

    def test_b0_families_keep_probability_criterion(self) -> None:
        ref = {"a": {"score": 0.3}}
        for family in ("B0-v2", "B0-v2-scale2"):
            with self.subTest(family=family):
                ok = evaluate.reproduction([{"file": "a", "score": 0.3 + 5e-6, "raw_logit": 0.0}], ref, 0.5, family)
                self.assertNotIn("criterion", ok)
                self.assertTrue(ok["passed"])
                self.assertLessEqual(ok["max_abs_probability_difference"], 1e-5)

                bad = evaluate.reproduction([{"file": "a", "score": 0.3 + 2e-5, "raw_logit": 0.0}], ref, 0.5, family)
                self.assertFalse(bad["passed"])

    def test_decision_flip_outside_0_05_margin_fails_even_inside_float32_gap(self) -> None:
        sat = float(np.float32(0.999999166))
        sat_logit = float(evaluate.shared.stable_logit([sat])[0])
        threshold = _sigmoid(sat_logit - 0.06)
        new_logit = sat_logit - 0.07
        result = evaluate.reproduction(
            [{"file": "a", "score": _sigmoid(new_logit), "raw_logit": new_logit}],
            {"a": {"score": sat}},
            threshold,
            "X1",
        )
        self.assertEqual(result["criterion"], "D034")
        self.assertLessEqual(result["max_excess_over_tolerance"], 0.0)
        self.assertEqual(result["decision_flips"], 1)
        self.assertEqual(result["flips_outside_0_05_margin"], 1)
        self.assertFalse(result["passed"])

    def test_non_float32_reference_raises_with_family_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "X1.*float32"):
            evaluate.reproduction(
                [{"file": "a", "score": 0.1, "raw_logit": -2.197}],
                {"a": {"score": 0.1}},
                0.5,
                "X1",
            )


class TF32ControlTests(unittest.TestCase):
    """Kiểm tắt TF32 và trường tf32 trả về từ check_device."""

    def setUp(self) -> None:
        self._orig_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
        self._orig_cudnn = bool(torch.backends.cudnn.allow_tf32)

    def tearDown(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = self._orig_matmul
        torch.backends.cudnn.allow_tf32 = self._orig_cudnn

    def test_disable_tf32_sets_both_flags_false(self) -> None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        state = evaluate.disable_tf32()
        self.assertEqual(state, {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False})
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_check_device_reports_tf32_for_cpu_and_disables_for_cuda(self) -> None:
        cpu_env = evaluate.check_device("cpu", {"B0-v2"}, versions=PINNED)
        self.assertIn("tf32", cpu_env)
        self.assertEqual(set(cpu_env["tf32"]), {"cuda_matmul_allow_tf32", "cudnn_allow_tf32"})
        self.assertIsInstance(cpu_env["tf32"]["cuda_matmul_allow_tf32"], bool)
        self.assertIsInstance(cpu_env["tf32"]["cudnn_allow_tf32"], bool)

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with patch.object(evaluate, "load_colab_pinned_versions", return_value=PINNED):
            cuda_env = evaluate.check_device(
                "cuda",
                {"X1"},
                pinned=PINNED,
                versions=PINNED,
                cuda_available=True,
                gpu_name="NVIDIA L4",
            )
        self.assertEqual(cuda_env["tf32"], {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False})
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)


if __name__ == "__main__":
    unittest.main()
