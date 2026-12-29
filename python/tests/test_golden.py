# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Golden parity and binary safety tests across all 6 tiny-sleep models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import unittest

import numpy as np

from tiny_sleep import ModelId, load_manifest, load_weights, predict, unpack

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
GOLDEN_PATH = REPO_ROOT / "fixtures" / "golden_replay.json"


class GoldenParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = json.loads(GOLDEN_PATH.read_text())
        cls.manifest = load_manifest(MODELS_DIR)

    def test_all_six_model_digests_and_unpack_checks(self) -> None:
        for model_id in ModelId:
            key = model_id.value
            blob = (MODELS_DIR / f"{key}.bin").read_bytes()
            actual_sha = hashlib.sha256(blob).hexdigest()
            self.assertEqual(actual_sha, self.golden["modelSha256"][key], msg=key)
            self.assertEqual(actual_sha, self.manifest["models"][key]["sha256"], msg=key)

            tensors = load_weights(model_id, models_dir=MODELS_DIR)
            check = self.golden["unpackChecks"][key]
            self.assertEqual(len(tensors), check["tensorCount"], msg=key)
            self.assertEqual(sum(t.size for t in tensors), check["totalValues"], msg=key)
            self.assertEqual([list(t.shape) for t in tensors], check["shapes"], msg=key)

            for idx, tensor in enumerate(tensors):
                self.assertAlmostEqual(
                    float(tensor.sum(dtype=np.float64)),
                    check["tensorSums"][idx],
                    places=4,
                    msg=f"{key} tensor {idx} sum",
                )
                self.assertAlmostEqual(
                    float(tensor.ravel()[0]),
                    check["firstValues"][idx],
                    places=4,
                    msg=f"{key} tensor {idx} first",
                )
                self.assertAlmostEqual(
                    float(tensor.ravel()[-1]),
                    check["lastValues"][idx],
                    places=4,
                    msg=f"{key} tensor {idx} last",
                )

    def test_golden_replay_parity_all_six_models(self) -> None:
        seen_models: set[str] = set()
        for case in self.golden["cases"]:
            model_key = case["model"]
            seen_models.add(model_key)
            result = predict(model_key, case, models_dir=MODELS_DIR)
            self.assertEqual(result.stages, case["expectedStages"], msg=case["id"])
            self.assertEqual(result.counts, case["expectedCounts"], msg=case["id"])
            if "expectedCropStart" in case:
                self.assertEqual(result.crop_start, case["expectedCropStart"], msg=case["id"])
                self.assertEqual(result.crop_end, case["expectedCropEnd"], msg=case["id"])

        self.assertEqual(seen_models, {m.value for m in ModelId})

    def test_unpack_rejects_malformed_blobs(self) -> None:
        with self.assertRaises(ValueError):
            unpack(b"BAD!")
        with self.assertRaises(ValueError):
            unpack(b"SLP1" + bytes([0]))
        with self.assertRaises(ValueError):
            unpack(b"SLP1" + struct.pack("<BH", 1, 0))
        with self.assertRaises(ValueError):
            unpack(b"SLP1" + struct.pack("<BH", 1, 4) + b"\x00\x00")
        with self.assertRaises(ValueError):
            unpack(b"SLQ1" + struct.pack("<BHHH", 0x83, 2, 2, 2) + b"\x00" * 4)


if __name__ == "__main__":
    unittest.main()
