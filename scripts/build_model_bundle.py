"""Build allowlisted Release assets; validate every checkpoint on CPU only.

Run after committing the matching source:
    python scripts/build_model_bundle.py --include-experiments
Only best.pt is distributed. last.pt and original datasets stay local.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scratch.config import ARTIFACTS, CATEGORIES, EMOTIONS
from scratch.daily_activity import ActivityCNN
from scratch.networks import create_network
from scratch.people_networks import ImageClassifier, PersonPoseNet
from scratch.experiments.photo_diffusion import PhotoUNet
from scratch.photo_tags import PhotoTagCNN
from scratch.prompt_model import PromptWriter
from scratch.vehicle_refiner import VehicleRefiner

CURRENT = ("emotion", "cnn", "vae", "gan", "prompt", "photo_tags", "person_pose", "expression", "daily_activity")
EXPERIMENTS = ("action", "scene")


def validate(task, payload):
    record = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    assert record["task"] == task and record["initialization"] == "random", task
    assert record.get("step", record.get("trained_updates", 0)) > 0, task
    if task in ("emotion", "cnn", "vae", "gan"):
        assert record["labels"] == list(EMOTIONS if task == "emotion" else CATEGORIES)
        model = create_network(task, record["config"])
    elif task == "prompt":
        model = PromptWriter(**record["config"])
    elif task == "photo_tags":
        model = PhotoTagCNN(**record["config"])
    elif task == "person_pose":
        model = PersonPoseNet()
    elif task in ("action", "expression"):
        model = ImageClassifier(**record["config"])
    elif task == "daily_activity":
        model = ActivityCNN(**record["config"])
    elif task == "vehicle_refiner":
        assert record['base_sha256'] == sha256((ARTIFACTS/'photo_tags/best.pt').read_bytes()).hexdigest()
        model = VehicleRefiner(**record['config'])
    else:
        model = PhotoUNet(**record["config"])
    model.cpu().eval().load_state_dict(record["ema"] if task == "scene" else record["model"], strict=True)
    with torch.inference_mode():
        if task == "emotion":
            output = model(torch.ones((1, 96), dtype=torch.long))
        elif task == "cnn":
            output = model(torch.zeros(1, 1, 28, 28))
        elif task in ("vae", "gan"):
            noise, label = torch.zeros(1, model.latent), torch.zeros(1, dtype=torch.long)
            output = model.generate(noise, label) if task == "gan" else model.decode(noise, label)
        elif task == "prompt":
            output = model(torch.tensor([[4, 3, 0, 0]]), torch.tensor([[2, 4, 3]]))
        elif task == "scene":
            config = record["config"]
            tokens = (torch.zeros(1, config["length"], config["feature_dim"]) if config.get("feature_dim")
                      else torch.ones(1, config["length"], dtype=torch.long))
            output = model(torch.zeros(1, 3, record["size"], record["size"]), torch.ones(1), tokens)
        elif task == "vehicle_refiner":
            output = model(torch.zeros(1,3,128,128) if record['config'].get('strategy')=='cnn'
                           else torch.zeros(1,record['config']['features']))
        else:
            size = {"photo_tags": int(record.get("config", {}).get("input_size", 64)),
                    "expression": 48, "action": 128}.get(task, record.get("size", 160))
            output = model(torch.zeros(1, 1 if task == "expression" else 3, size, size))
        for value in output if isinstance(output, tuple) else (output,):
            assert torch.isfinite(value).all(), task
    metadata = {key: record.get(key) for key in ("task", "initialization", "config", "size", "labels", "epoch", "step", "trained_updates", "data_hash")}
    metadata["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    if task == 'vehicle_refiner': metadata['base_sha256'] = record['base_sha256']
    return metadata, record.get("history", [])


def build(tasks, filename, commit, tag, experimental=False):
    files, models = {}, {}
    for task in tasks:
        directory = ARTIFACTS / task
        payload = (directory / "best.pt").read_bytes()
        metadata, checkpoint_history = validate(task, payload)
        files[f"artifacts/{task}/best.pt"] = payload
        models[task] = metadata
        # Small public training records only; never logs, user images or configs containing secrets.
        for name in ("history.json", "test_metrics.json", "calibration.json", "selection.json", "validation_summary.json", "activated.json", "activation_audit.json"):
            path = directory / name
            if not path.exists():
                continue
            content = path.read_bytes()
            try:
                json.loads(content)
            except (ValueError, UnicodeDecodeError):
                if name != "history.json":
                    raise
                content = json.dumps(checkpoint_history, ensure_ascii=False, indent=2).encode("utf-8")
                metadata["history_source"] = "checkpoint history; invalid standalone history excluded"
            files[f"artifacts/{task}/{name}"] = content
        if task in ("vae", "gan"):
            files[f"artifacts/{task}/samples.png"] = (directory / "samples.png").read_bytes()
        print(f"Validated on CPU: {task}", flush=True)
    if not experimental:
        group = ARTIFACTS/'vehicle_group'
        if (group/'policy.json').exists():
            for name in ('policy.json','test_metrics.json','candidate.json'):
                content=(group/name).read_bytes();json.loads(content)
                files[f'artifacts/vehicle_group/{name}']=content
    manifest = {"tag": tag, "source_commit": commit, "source_repository": "https://github.com/TiantongZhang1/PostPalette",
                "experimental": experimental, "models": models,
                "validation": "weights_only CPU load, strict state_dict, finite forward output, per-file SHA-256 and ZIP CRC",
                "files": [{"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()} for name, data in files.items()]}
    notes = f"""PostPalette {tag} — {'historical experiments bundle (optional)' if experimental else 'current feature models bundle'}
Source commit: {commit}
Models: {', '.join(tasks)}

Extract only artifacts/ into the project root that contains server.py. Back up any existing weights with the same names first.
macOS / Linux: unzip -o {filename} 'artifacts/*' -d .
PowerShell: Expand-Archive -LiteralPath .\\{filename} -DestinationPath . -Force
Expected path example: artifacts/{tasks[0]}/best.pt (no extra artifacts/ level).
Install dependencies as described in README.txt, then run server.py.
Restart a running server to clear its cached models.

Contents: the original best.pt files (with their training metadata), training/evaluation records and any VAE/GAN sample sheets.
MODEL_MANIFEST.json lists checksums for every model and file; the .sha256 next to the ZIP checks the whole archive.
Only best.pt is published, not last.pt or the raw datasets; resuming training still needs last.pt and the same data split.
Not included: .env, API keys, Qwen weights, local caches or uploaded photos. Qwen downloads on first use.
GPT scene images need your own OPENAI_API_KEY; nothing else needs it. Course approval for external image generation must be confirmed separately.
Review model outputs by hand; the metrics do not measure image quality or real-world reliability.
"""
    if experimental:
        notes += "\nThe old action model (Stanford40) is no longer in the default pipeline; scene is a paused early diffusion experiment with no quality guarantee.\nNormal use only needs the current feature bundle; do not replace daily_activity with this experiments bundle.\n"
    files["MODEL_INSTALL.txt"] = notes.encode("utf-8")
    manifest["files"].append({"path": "MODEL_INSTALL.txt", "bytes": len(files["MODEL_INSTALL.txt"]), "sha256": sha256(files["MODEL_INSTALL.txt"]).hexdigest()})
    files["MODEL_MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    output = ARTIFACTS / "releases"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / filename
    if archive.exists():
        raise FileExistsError(f"Refusing to replace an existing bundle: {archive}")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == set(files)
        for entry in manifest["files"]:
            assert sha256(bundle.read(entry["path"])).hexdigest() == entry["sha256"]
    digest = sha256(archive.read_bytes()).hexdigest()
    (output / (filename + ".sha256")).write_text(digest + "  " + filename + "\n", encoding="ascii")
    (output / (filename + ".manifest.json")).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"archive": filename, "bytes": archive.stat().st_size, "sha256": digest, "models": list(models), "source_commit": commit}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="models-v2")
    parser.add_argument("--include-experiments", action="store_true")
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        parser.error("tag must contain only letters, numbers and hyphens")
    torch.set_num_threads(4)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tasks = CURRENT + (("vehicle_refiner",) if (ARTIFACTS/'vehicle_refiner/activated.json').exists() else ())
    build(tasks, f"postpalette-{args.tag}.zip", commit, args.tag)
    if args.include_experiments:
        build(EXPERIMENTS, f"postpalette-experiments-{args.tag.removeprefix('models-')}.zip", commit, args.tag, True)


if __name__ == "__main__":
    main()
