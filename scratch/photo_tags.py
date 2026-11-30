"""Scratch photo tagging and shared, nonlearned image preprocessing."""

from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch import nn

NAMES = {
    "person": "person", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle", "airplane": "airplane",
    "bus": "bus", "train": "train", "truck": "truck", "boat": "boat", "traffic light": "traffic light",
    "fire hydrant": "fire hydrant", "stop sign": "stop sign", "parking meter": "parking meter", "bench": "bench",
    "bird": "bird", "cat": "cat", "dog": "dog", "horse": "horse", "sheep": "sheep", "cow": "cow",
    "elephant": "elephant", "bear": "bear", "zebra": "zebra", "giraffe": "giraffe", "backpack": "backpack",
    "umbrella": "umbrella", "handbag": "handbag", "tie": "tie", "suitcase": "suitcase", "frisbee": "frisbee",
    "skis": "skis", "snowboard": "snowboard", "sports ball": "sports ball", "kite": "kite",
    "baseball bat": "baseball bat", "baseball glove": "baseball glove", "skateboard": "skateboard", "surfboard": "surfboard",
    "tennis racket": "tennis racket", "bottle": "bottle", "wine glass": "wine glass", "cup": "cup", "fork": "fork",
    "knife": "knife", "spoon": "spoon", "bowl": "bowl", "banana": "banana", "apple": "apple", "sandwich": "sandwich",
    "orange": "orange", "broccoli": "broccoli", "carrot": "carrot", "hot dog": "hot dog", "pizza": "pizza",
    "donut": "donut", "cake": "cake", "chair": "chair", "couch": "couch", "potted plant": "potted plant",
    "bed": "bed", "dining table": "dining table", "toilet": "toilet", "tv": "TV", "laptop": "laptop",
    "mouse": "mouse", "remote": "remote", "keyboard": "keyboard", "cell phone": "cell phone", "microwave": "microwave",
    "oven": "oven", "toaster": "toaster", "sink": "sink", "refrigerator": "refrigerator", "book": "book",
    "clock": "clock", "vase": "vase", "scissors": "scissors", "teddy bear": "teddy bear", "hair drier": "hair drier",
    "toothbrush": "toothbrush",
}
GROUPS = {key: (name, [key]) for key, name in NAMES.items()}
LABELS = tuple(GROUPS)
MAX_UPLOAD = 8 * 1024 * 1024


def decode_photo(content):
    if not content or len(content) > MAX_UPLOAD:
        raise ValueError("Choose a photo no larger than 8 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as source:
                if source.format not in ("JPEG", "PNG", "WEBP"):
                    raise ValueError("Only JPEG, PNG and WebP photos are supported.")
                if source.width * source.height > 20_000_000 or min(source.size) < 16:
                    raise ValueError("The photo must be at least 16×16 pixels and at most 20 megapixels.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Use a still photo; animations are not supported.")
                image = ImageOps.exif_transpose(source).convert("RGBA")
                background = Image.new("RGBA", image.size, (127, 127, 127, 255))
                image = Image.alpha_composite(background, image).convert("RGB")
                image = ImageOps.pad(image, (64, 64), method=Image.Resampling.LANCZOS, color=(127, 127, 127))
                return np.asarray(image).transpose(2, 0, 1).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("The photo cannot be read or is too large. Try another still JPEG/PNG/WebP.") from error


class PhotoTagCNN(nn.Module):
    """All convolutions, normalization and output weights are randomly initialized."""
    def __init__(self, classes=len(LABELS), width=16):
        super().__init__()
        blocks = []
        previous = 3
        for channels in (width, width * 2, width * 4, width * 6):
            blocks.extend([nn.Conv2d(previous, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(), nn.MaxPool2d(2)])
            previous = channels
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.15), nn.Linear(previous, classes))

    def forward(self, images):
        return self.head(self.features(images))
