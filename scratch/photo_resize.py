"""Create a smaller evaluation view from an existing prepared COCO array."""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from .config import DATA


def resize_split(source, destination, target_size, batch_size):
    output = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.uint8,
        shape=(len(source), 3, target_size, target_size),
    )
    for offset in range(0, len(source), batch_size):
        batch = torch.from_numpy(np.array(source[offset:offset + batch_size], copy=True)).float()
        resized = F.interpolate(batch, size=(target_size, target_size), mode="bilinear",
                                align_corners=False, antialias=True).round().clamp(0, 255).byte().numpy()
        output[offset:offset + len(resized)] = resized
        if offset % (batch_size * 50) == 0:
            print(f"{destination.name}: {min(offset + len(resized), len(source))}/{len(source)}", flush=True)
    output.flush()
    del output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-size", type=int, default=128)
    parser.add_argument("--target-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("val", "test"))
    args = parser.parse_args()
    if not 32 <= args.target_size < args.source_size <= 512 or args.batch_size < 1:
        parser.error("Require 32 <= target size < source size <= 512 and a positive batch size")
    directory = DATA / "coco"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if int(manifest["size"]) != args.source_size:
        raise ValueError("The active COCO manifest does not match the requested source size")
    for split in dict.fromkeys(args.splits):
        source = np.load(directory / f"{split}-{args.source_size}.npy", mmap_mode="r")
        if source.shape[1:] != (3, args.source_size, args.source_size):
            raise ValueError(f"Unexpected source shape for {split}: {source.shape}")
        resize_split(source, directory / f"{split}-{args.target_size}.npy", args.target_size, args.batch_size)
    print(f"Prepared {args.target_size}px arrays from the same image IDs as the {args.source_size}px candidate data.", flush=True)


if __name__ == "__main__":
    main()
