import unittest

import torch

from scratch.emotion import emotion_hint
from scratch.train import select_emotion_thresholds


class EmotionDecisionTests(unittest.TestCase):
    def test_old_checkpoint_defaults_to_point_five_thresholds(self):
        hint = emotion_hint([0.51, 0.49], ["joy", "fear"])
        self.assertEqual(hint["labels"], ["joy"])
        self.assertFalse(hint["uncertain"])

    def test_returns_top_two_labels_above_their_thresholds(self):
        hint = emotion_hint([0.71, 0.64, 0.20], ["joy", "surprise", "neutral"], [0.6, 0.5, 0.1])
        self.assertEqual(hint["label"], "joy")
        self.assertEqual(hint["labels"], ["joy", "surprise"])
        self.assertFalse(hint["uncertain"])

    def test_rejects_when_no_label_reaches_its_threshold(self):
        hint = emotion_hint([0.49, 0.39], ["joy", "fear"], [0.5, 0.4])
        self.assertIsNone(hint["label"])
        self.assertEqual(hint["labels"], [])
        self.assertTrue(hint["uncertain"])

    def test_validation_thresholds_can_differ_by_label(self):
        probabilities = torch.tensor([[0.9, 0.4], [0.8, 0.3], [0.7, 0.2], [0.1, 0.1]])
        targets = torch.tensor([[1, 1], [1, 1], [0, 0], [0, 0]], dtype=torch.bool)
        thresholds = select_emotion_thresholds(probabilities, targets)
        self.assertGreater(thresholds[0], thresholds[1])


if __name__ == "__main__":
    unittest.main()
