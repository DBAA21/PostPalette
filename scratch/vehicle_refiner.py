"""A randomly initialized vehicle head on this team's frozen PhotoTag features.

Four independent logits preserve genuine co-occurrence (a car and bus may both
be present); this is not a forced single-choice vehicle classifier.
"""
import numpy as np
import torch
from torch import nn

LABELS = ("car", "truck", "bus", "train")


class VehicleRefiner(nn.Module):
    def __init__(self, features=384, hidden=128, strategy='mlp', width=32):
        super().__init__()
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.strategy=strategy
        if strategy=='cnn':
            from .photo_tags import PhotoTagCNN
            self.cnn=PhotoTagCNN(classes=len(LABELS),width=width,architecture='residual_v3',input_size=128)
        elif strategy=='mlp':
            self.network = nn.Sequential(nn.Linear(features, hidden), nn.SiLU(), nn.Dropout(.2), nn.Linear(hidden, len(LABELS)))
        else:raise ValueError('Unsupported vehicle refinement strategy')

    def forward(self, features):
        if self.strategy=='cnn':return self.cnn(features)
        return self.network((features - self.mean) / self.scale.clamp_min(.05))


def thresholds(probabilities, targets, minimum_precision=.8, minimum_correct=10):
    selected, evidence = [], []
    for column in range(len(LABELS)):
        options = []
        for value in np.arange(.05, .981, .01):
            mask = probabilities[:, column] >= value
            correct = int((mask & (targets[:, column] > .5)).sum())
            precision = correct / max(int(mask.sum()), 1)
            if correct >= minimum_correct and precision >= minimum_precision:
                options.append((correct, precision, float(value), int(mask.sum())))
        if options:
            correct, precision, value, count = max(options)
            selected.append(value)
            evidence.append({"correct": correct, "predictions": count, "precision": precision})
        else:
            selected.append(1.1)
            evidence.append(None)
    return selected, evidence


def metrics(probabilities, target, gates):
    from .photo_compare import average_precision
    predicted = probabilities >= np.asarray(gates)
    true = target > .5
    correct = int((predicted & true).sum())
    count = int(predicted.sum())
    # Explicit false subtype suggestions on photos containing exactly one of the four types.
    single = true.sum(1) == 1
    confused = (predicted & ~true).any(1) & single
    supported=target.sum(0)>0
    per_class={label: average_precision(probabilities[:, i:i+1], target[:, i:i+1])["mean_average_precision"]
               if supported[i] else None for i,label in enumerate(LABELS)}
    return {"macro_ap": float(np.mean([value for value in per_class.values() if value is not None])) if supported.any() else 0.,
            "per_class_ap": per_class,
            "suggestion_precision": correct / max(count, 1),
            "suggestion_recall": correct / max(int(true.sum()), 1),
            "suggestions": count, "correct": correct,
            "single_type_images": int(single.sum()), "wrong_subtype_images": int(confused.sum()),
            "wrong_subtype_rate": int(confused.sum()) / max(int(single.sum()), 1),
            "single_type_top1_accuracy": float((probabilities[single].argmax(1)==true[single].argmax(1)).mean()) if single.any() else None}
