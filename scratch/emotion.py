"""Turn calibrated multi-label emotion probabilities into a product hint."""


def emotion_hint(probabilities, labels, thresholds=None, max_labels=2):
    probabilities = [float(value) for value in probabilities]
    labels = list(labels)
    thresholds = list(thresholds or [0.5] * len(labels))
    if not (len(probabilities) == len(labels) == len(thresholds)):
        raise ValueError("probabilities, labels, and thresholds must have equal lengths")
    if max_labels < 1:
        raise ValueError("max_labels must be positive")

    ranked = sorted(range(len(labels)), key=lambda index: probabilities[index], reverse=True)
    selected = [index for index in ranked if probabilities[index] >= thresholds[index]][:max_labels]
    scores = dict(zip(labels, probabilities))
    if not selected:
        return {"label": None, "labels": [], "score": None, "scores": scores, "uncertain": True}
    return {
        "label": labels[selected[0]],
        "labels": [labels[index] for index in selected],
        "score": probabilities[selected[0]],
        "scores": scores,
        "uncertain": False,
    }
