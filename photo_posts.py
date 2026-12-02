"""Uploaded photos -> scratch CNN tags -> user confirmation -> text-only Qwen."""

from functools import cache

from models import ModelError, inference_lock, rewrite_post
from scratch.config import ARTIFACTS
from scratch.photo_tags import LABELS, LEGACY_SIZE, NAMES, PhotoTagCNN, decode_photo
from scratch.daily_activity import NAMES as ACTIVITY_NAMES
from vehicle_refinement import refine_objects, broad_vehicle

FACT_NAMES = {**NAMES, 'vehicle': 'vehicle (exact type uncertain)'}


def photo_status():
    path = ARTIFACTS / "photo_tags/best.pt"
    native_size = LEGACY_SIZE
    architecture = None
    if path.is_file():
        try:
            import torch
            record = torch.load(path, map_location="cpu", weights_only=True)
            native_size = int(record.get("config", {}).get("input_size", LEGACY_SIZE))
            architecture = record.get("config", {}).get("architecture", "legacy")
        except (ImportError, KeyError, OSError, RuntimeError, ValueError, TypeError):
            pass
    return {"ready": path.is_file(),
            "labels": [{"id": key, "name": NAMES[key]} for key in LABELS]
                      + ([{'id':'vehicle','name':'Vehicle (type uncertain)'}] if (ARTIFACTS/'vehicle_group/policy.json').exists() else []),
            "device": "cpu", "native_size": native_size, "architecture": architecture}


@cache
def photo_model():
    import torch
    path = ARTIFACTS / "photo_tags/best.pt"
    if not path.is_file():
        raise ModelError("The photo CNN is not trained yet. Download or train photo_tags as described in the README; no pretrained vision model is used instead.")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (record.get("task") != "photo_tags" or record.get("initialization") != "random"
            or record.get("labels") != list(LABELS) or record.get("step", 0) < 1):
        raise ModelError("The photo model has an incompatible training record or 80-class label set.")
    model = PhotoTagCNN(**record["config"]).cpu().eval()
    model.load_state_dict(record["model"], strict=True)
    return model, record


def recognize_photo(content):
    # Validate before loading a checkpoint so malformed uploads receive the right error.
    legacy_pixels = decode_photo(content, LEGACY_SIZE)
    import torch
    with inference_lock, torch.inference_mode():
        torch.set_num_threads(4)
        model, record = photo_model()
        native_size = int(record.get("config", {}).get("input_size", LEGACY_SIZE))
        pixels = legacy_pixels if native_size == LEGACY_SIZE else decode_photo(content, native_size)
        batch = torch.from_numpy(pixels)[None].float() / 255
        features = model.encode(batch)
        probabilities = model.head(features).sigmoid()[0]
        gates = record.get('suggestion_thresholds', [max(0.6, value) for value in record['thresholds']])
        refined_labels = []
        if model.architecture == 'residual_v3':
            probabilities, gates, refined_labels = refine_objects(features, probabilities, gates, batch)
        probabilities = probabilities.tolist()
        counts = record["manifest"]["splits"]
        predictions = []
        for i, key in enumerate(LABELS):
            low_support = counts["train"]["positive_counts"][key] < 100 or counts["val"]["positive_counts"][key] < 5
            threshold = gates[i]
            predictions.append({"id": key, "name": NAMES[key], "score": probabilities[i],
                                "suggested": probabilities[i] >= threshold and not low_support,
                                "auto_supported": threshold <= 1 and not low_support,
                                "low_support": low_support, "threshold": float(threshold),
                                "refined": key in refined_labels})
        group=broad_vehicle(predictions)
        if group is not None:predictions.append(group)
        predictions.sort(key=lambda item: -item["score"])
        # Avoid filling the writing prompt with a long uncertain list.
        selected = 0
        for item in predictions:
            if item["suggested"]:
                selected += 1
                item["suggested"] = selected <= 5
        return {"predictions": predictions, "step": record["step"], "device": "cpu", "native_size": native_size,
                "architecture": record.get("config", {}).get("architecture", "legacy"), "refined_labels": refined_labels,
                "notice": "This experimental CNN only predicts whether each of 80 object classes appears. It does not identify relationships, places, counts or activities. Scores are not calibrated; confirm each item."}


def write_photo_post(labels, context, style, confirmed, activity=None, activity_confirmed=False):
    if type(activity_confirmed) is not bool:
        raise ValueError("activity_confirmed must be a boolean.")
    if activity is not None and (not isinstance(activity,str) or activity not in ACTIVITY_NAMES):
        raise ValueError("Choose a supported daily activity.")
    if activity is not None and activity_confirmed is not True:
        raise ValueError("Review and confirm the daily activity first.")
    if activity is None and activity_confirmed:
        raise ValueError("Choose an activity before confirming.")
    if (not isinstance(labels, list) or not 0 <= len(labels) <= 20
            or any(not isinstance(key, str) or key not in FACT_NAMES for key in labels)):
        raise ValueError("Confirm at most 20 photo object labels.")
    if not isinstance(context, str) or len(context) > 500:
        raise ValueError("Additional context must be 500 characters or fewer.")
    if not labels and activity is None and not context.strip():
        raise ValueError("Confirm at least one object, daily activity or note.")
    if confirmed is not True:
        raise ValueError("Review and confirm the photo clues first.")
    if not isinstance(style, str) or style not in ("expand", "humor", "concise"):
        raise ValueError("Choose a valid post style.")
    labels = list(dict.fromkeys(labels))
    facts = "Visible in the photo: " + ", ".join(FACT_NAMES[key] for key in labels) + ". " if labels else ""
    if activity is not None:
        facts += "The user confirmed the main activity in the photo: " + ACTIVITY_NAMES[activity] + ". This does not establish how many people there are or how they are related. "
    if context.strip():
        facts += "User note: " + context.strip()
    result = rewrite_post(facts, style, photo=True)
    result["confirmed_labels"] = labels
    result["confirmed_activity"] = activity
    result["notice"] = "Qwen wrote these only from the activity, labels and note you confirmed; it never saw the photo. Check for facts you did not provide."
    return result
