"""Scratch multilabel CNN training, per-batch resume, held-out evaluation."""

import argparse
import copy
import json
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import ARTIFACTS, DATA
from .photo_tags import LABELS, PhotoTagCNN
from .train import save_checkpoint, save_json


def scores(probabilities, target, thresholds):
    prediction = probabilities >= np.asarray(thresholds)
    truth = target > 0.5
    tp = (prediction & truth).sum(0)
    fp = (prediction & ~truth).sum(0)
    fn = (~prediction & truth).sum(0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"macro_f1": float(f1.mean()), "micro_f1": float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)),
            "per_label": {key: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                "positives": int(truth[:, i].sum()), "threshold": float(thresholds[i])} for i, key in enumerate(LABELS)}}


def select_f1_thresholds(probabilities, target):
    thresholds = []
    for i in range(len(LABELS)):
        if target[:, i].sum() == 0:
            thresholds.append(0.95)
            continue
        choices = np.arange(0.1, 0.901, 0.025)
        predicted = probabilities[:, i, None] >= choices
        truth = target[:, i, None] > 0.5
        tp = (predicted & truth).sum(0)
        fp = (predicted & ~truth).sum(0)
        fn = (~predicted & truth).sum(0)
        quality = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        thresholds.append(float(choices[int(np.argmax(quality))]))
    return thresholds


@torch.inference_mode()
def predict(model, images, batch_size=64, amp=False):
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for offset in range(0, len(images), batch_size):
        batch = torch.from_numpy(np.array(images[offset:offset + batch_size], copy=True)).to(device).float() / 255
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            outputs.append(model(batch).sigmoid().float().cpu().numpy())
    model.train()
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--run", default="photo_tags")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--architecture", choices=("auto", "legacy", "residual_v3"), default="auto")
    parser.add_argument("--width", type=int)
    parser.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--balanced-probability", type=float, default=None)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cudnn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cosine", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int)
    args = parser.parse_args()
    if min(args.steps, args.minutes, args.batch_size, args.threads, args.validation_interval) <= 0:
        parser.error("Training limits must be positive")
    if args.width is not None and args.width < 8:
        parser.error("Width must be at least 8")
    if args.checkpoint_interval is not None and args.checkpoint_interval < 1:
        parser.error("Checkpoint interval must be positive")
    if args.balanced_probability is not None and not 0 <= args.balanced_probability <= 1:
        parser.error("Balanced probability must be between zero and one")
    if args.ema_decay is not None and not 0 <= args.ema_decay < 1:
        parser.error("EMA decay must be at least zero and less than one")
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is not available")
        # cuDNN is opt-in because an earlier Windows display-driver run was unstable.
        torch.backends.cudnn.enabled = args.cudnn
        torch.backends.cudnn.benchmark = args.cudnn
    rng = random.Random(2026)
    manifest = json.loads((DATA / "photo_tags/manifest.json").read_text(encoding="utf-8"))
    if manifest["labels"] != list(LABELS):
        raise ValueError("Labels changed; prepare data again")
    if not args.run.replace('_', '').isalnum():
        parser.error("Run name must be alphanumeric/underscore")
    directory = ARTIFACTS / args.run
    directory.mkdir(parents=True, exist_ok=True)
    record = None
    if args.resume or args.evaluate:
        record = torch.load(directory / ("best.pt" if args.evaluate else "last.pt"), map_location="cpu", weights_only=True)
        if record["data_hash"] != manifest["data_hash"]:
            raise ValueError("Dataset changed")
        config = record["config"]
        input_size = int(config.get("input_size", 64))
    else:
        input_size = int(manifest.get("input_size", 64))
        architecture = args.architecture
        if architecture == "auto":
            architecture = "residual_v3" if input_size >= 128 else "legacy"
        width = args.width or (32 if architecture == "residual_v3" else 16)
        config = {"classes": len(LABELS), "width": width, "architecture": architecture,
                  "input_size": input_size}
    image_paths = {split: DATA / f"coco/{split}-{input_size}.npy" for split in ("train", "val", "test")}
    missing = [str(path) for path in image_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Prepared PhotoTag arrays are missing: " + ", ".join(missing))
    images = {split: np.load(path, mmap_mode="r") for split, path in image_paths.items()}
    labels = {split: np.load(DATA / f"photo_tags/{split}-labels.npy") for split in images}
    for split in images:
        assert len(images[split]) == len(labels[split])
        assert images[split].shape[1:] == (3, input_size, input_size)
    for option in ('balanced', 'ema', 'cosine'):
        if getattr(args, option) is None:
            fallback = config.get("architecture") == "residual_v3" if option in ('ema', 'cosine') else False
            setattr(args, option, record.get('training_options', {}).get(option, fallback) if record else fallback)
    if args.balanced_probability is None:
        args.balanced_probability = record.get('training_options', {}).get('balanced_probability', 0.25) if record else 0.25
    if args.ema_decay is None:
        default_decay = 0.995 if config.get("architecture") == "residual_v3" else 0.99
        args.ema_decay = record.get('training_options', {}).get('ema_decay', default_decay) if record else default_decay
    if args.checkpoint_interval is None:
        default_interval = 25 if config.get("architecture") == "residual_v3" else 1
        args.checkpoint_interval = record.get('training_options', {}).get('checkpoint_interval', default_interval) if record else default_interval
    model = PhotoTagCNN(**config).to(device)
    default_lr = 0.0003 if config.get("architecture") == "residual_v3" else 0.001
    base_lr = args.learning_rate or (record.get('training_options', {}).get('base_learning_rate') if record else None) or default_lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    step, best, history, elapsed_before = 0, -1, [], 0
    if record:
        model.load_state_dict(record.get("train_model", record["model"]))
        optimizer.load_state_dict(record["optimizer"])
        if record.get("scaler") and amp_enabled:
            scaler.load_state_dict(record["scaler"])
        rng.setstate(record["rng"])
        torch.set_rng_state(record["torch_rng"])
        if device.type == "cuda" and record.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(record["cuda_rng"])
        step, best, history = record["step"], record["best_val"], record["history"]
        elapsed_before = record.get("seconds", 0)
        if args.learning_rate is not None:
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate
    averaged = copy.deepcopy(model).eval()
    if record:
        averaged.load_state_dict(record['model'])
    if args.evaluate:
        probabilities = predict(averaged, images["test"], amp=amp_enabled)
        result = scores(probabilities, labels["test"], record["thresholds"])
        result.update({"split": "test", "step": step, "images": len(images["test"]),
                       "warning": "Object presence on COCO, not activities, caption correctness or user-photo accuracy."})
        save_json(directory / "test_metrics.json", result)
        print(json.dumps(result), flush=True)
        return
    positive = labels["train"].sum(0)
    label_indices = [np.flatnonzero(labels['train'][:, i]).tolist() for i in range(len(LABELS))]
    weight_limit = 4 if config.get("architecture") == "residual_v3" else 6
    pos_weight = torch.tensor(np.sqrt((len(labels["train"]) - positive) / np.maximum(positive, 1)).clip(1, weight_limit), dtype=torch.float32, device=device)
    thresholds = record["thresholds"] if record else [0.5] * len(LABELS)
    started = time.monotonic()
    print(f"{device} scratch photo CNN, {sum(p.numel() for p in model.parameters())} parameters; starting step {step}", flush=True)
    try:
        while step < args.steps and time.monotonic() - started < args.minutes * 60:
            if (directory / "STOP").exists():
                break
            indices = []
            for _ in range(args.batch_size):
                pool = label_indices[rng.randrange(len(LABELS))]
                indices.append(rng.choice(pool) if args.balanced and rng.random() < args.balanced_probability and pool else rng.randrange(len(images['train'])))
            batch = torch.from_numpy(np.array(images["train"][indices], copy=True)).to(device).float() / 255
            # Entire-photo horizontal flip; no crop that could remove positive objects.
            flip = torch.rand(len(batch), device=device) < 0.5
            batch[flip] = batch[flip].flip(-1)
            if config.get("architecture") == "residual_v3":
                brightness = 0.85 + 0.30 * torch.rand(len(batch), 1, 1, 1, device=device)
                contrast = 0.85 + 0.30 * torch.rand(len(batch), 1, 1, 1, device=device)
                mean = batch.mean((2, 3), keepdim=True)
                batch = ((batch - mean) * contrast + mean) * brightness
                noisy = (torch.rand(len(batch), 1, 1, 1, device=device) < 0.15).float()
                batch = (batch + noisy * torch.randn_like(batch) * 0.015).clamp(0, 1)
            target = torch.from_numpy(labels["train"][indices]).to(device)
            if args.cosine:
                next_step = step + 1
                if next_step <= args.warmup_steps:
                    factor = next_step / max(args.warmup_steps, 1)
                else:
                    progress = min(1.0, (next_step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1))
                    factor = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * factor
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss = F.binary_cross_entropy_with_logits(model(batch), target, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            scaler.step(optimizer)
            scaler.update()
            if args.ema:
                with torch.no_grad():
                    for target_param, param in zip(averaged.parameters(), model.parameters()):
                        target_param.lerp_(param, 1 - args.ema_decay)
                    for target_buffer, buffer in zip(averaged.buffers(), model.buffers()):
                        if target_buffer.is_floating_point():
                            target_buffer.lerp_(buffer, 1 - args.ema_decay)
                        else:
                            target_buffer.copy_(buffer)
            else:
                averaged.load_state_dict(model.state_dict())
            step += 1
            improved = False
            if step % args.validation_interval == 0 or step == 1:
                probabilities = predict(averaged, images["val"], amp=amp_enabled)
                thresholds = select_f1_thresholds(probabilities, labels["val"])
                validation = scores(probabilities, labels["val"], thresholds)
                improved = validation["macro_f1"] > best
                best = max(best, validation["macro_f1"])
                history.append({"step": step, "loss": float(loss.detach()), "learning_rate": optimizer.param_groups[0]["lr"],
                                "val_macro_f1": validation["macro_f1"], "val_micro_f1": validation["micro_f1"]})
                print(json.dumps(history[-1]), flush=True)
            record = {"task": "photo_tags", "initialization": "random", "step": step,
                      "config": config, "labels": list(LABELS), "model": averaged.state_dict(), "train_model": model.state_dict(),
                      "training_options": {"balanced": args.balanced, "balanced_probability": args.balanced_probability,
                                           "ema": args.ema, "ema_decay": args.ema_decay,
                                           "amp": amp_enabled, "cudnn": args.cudnn,
                                           "cosine": args.cosine, "base_learning_rate": base_lr,
                                           "warmup_steps": args.warmup_steps,
                                           "checkpoint_interval": args.checkpoint_interval},
                      "optimizer": optimizer.state_dict(), "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                      "scaler": scaler.state_dict() if amp_enabled else None,
                      "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                      "thresholds": thresholds, "best_val": best, "history": history,
                      "data_hash": manifest["data_hash"], "seconds": elapsed_before + time.monotonic() - started,
                      "dataset": "COCO official instance presence (80 classes)", "manifest": manifest, "device": str(device)}
            if improved or step % args.checkpoint_interval == 0:
                save_checkpoint(directory / "last.pt", record)
            if improved:
                save_checkpoint(directory / "best.pt", record)
    except KeyboardInterrupt:
        pass
    if record is not None:
        save_checkpoint(directory / "last.pt", record)
    save_json(directory / "history.json", history)
    print(f"Stopped; last saved step {step}. Validation-selected best.pt is used for inference.", flush=True)


if __name__ == "__main__":
    main()
