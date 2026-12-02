import unittest
import numpy as np
import torch
import tempfile
from pathlib import Path

from scratch.photo_compare import average_precision, suggestion_thresholds
from scratch.photo_resize import resize_split
from scratch.photo_tags import LABELS, PhotoTagCNN
from scratch.photo_train import select_f1_thresholds


class PhotoValidationTests(unittest.TestCase):
    def test_tied_scores_do_not_receive_artificial_perfect_ranking(self):
        result = average_precision(np.array([[0.5], [0.5]]), np.array([[1], [0]]))
        self.assertAlmostEqual(result['mean_average_precision'], 0.5)

    def test_unsupported_labels_cannot_be_suggested(self):
        probabilities = np.full((10, len(LABELS)), 0.9)
        targets = np.zeros_like(probabilities)
        thresholds, evidence = suggestion_thresholds(probabilities, targets)
        self.assertTrue(all(threshold > 1 for threshold in thresholds))
        self.assertTrue(all(item is None for item in evidence))

    def test_validation_evidence_is_required_for_suggestions(self):
        probabilities = np.full((20, len(LABELS)), 0.1)
        targets = np.zeros_like(probabilities)
        probabilities[:12, 0] = 0.8
        targets[:12, 0] = 1
        thresholds, evidence = suggestion_thresholds(probabilities, targets)
        self.assertLessEqual(thresholds[0], 0.8)
        self.assertEqual(evidence[0]['validation_precision'], 1)
        self.assertEqual(evidence[0]['tp'], 12)

    def test_f1_thresholds_are_selected_from_the_supplied_validation_split(self):
        probabilities = np.zeros((4, len(LABELS)))
        targets = np.zeros_like(probabilities)
        probabilities[:, 0] = [0.9, 0.8, 0.4, 0.1]
        targets[:2, 0] = 1
        thresholds = select_f1_thresholds(probabilities, targets)
        self.assertGreater(thresholds[0], 0.4)
        self.assertLessEqual(thresholds[0], 0.8)
        self.assertEqual(thresholds[1], 0.95)

    def test_residual_v3_accepts_128_pixel_inputs(self):
        model = PhotoTagCNN(classes=len(LABELS), width=32, architecture='residual_v3', input_size=128).eval()
        with torch.inference_mode():
            output = model(torch.zeros(2, 3, 128, 128))
        self.assertEqual(tuple(output.shape), (2, len(LABELS)))
        parameters = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(parameters, 1_000_000)
        self.assertLess(parameters, 3_000_000)

    def test_legacy_constructor_remains_checkpoint_compatible(self):
        original = PhotoTagCNN(classes=len(LABELS), width=16)
        restored = PhotoTagCNN(classes=len(LABELS), width=16)
        restored.load_state_dict(original.state_dict(), strict=True)

    def test_baseline_view_keeps_ids_and_changes_only_resolution(self):
        source = np.zeros((3, 3, 128, 128), dtype=np.uint8)
        source[1] = 127
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'val-64.npy'
            resize_split(source, destination, 64, 2)
            result = np.load(destination)
        self.assertEqual(result.shape, (3, 3, 64, 64))
        self.assertTrue((result[1] == 127).all())


if __name__ == '__main__':
    unittest.main()
