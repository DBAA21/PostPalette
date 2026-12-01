# Paused: COCO text-conditioned scene diffusion experiment

This directory holds a text-conditioned COCO scene diffusion model trained from scratch (a randomly
initialized RGB U-Net plus text conditioning). The experiment is paused, and the web app's main path
does not call any code here.

Why it is paused:
- On the development machine (Windows / Blackwell GPU), training and sampling repeatedly hit CUDA / cuDNN
  execution errors and display-driver resets, so local GPU workloads were paused.
- The native output is only 64×64, an initial 1–2 hours of training cannot guarantee that complex
  descriptions are followed, and early samples had obvious noise artifacts.
- The group switched to generating scene images with the external GPT Image API (see `image_api.py` in
  the repository root); the old `/api/scene` endpoint has been removed.

The main path (`server.py`, `models.py`, `scratch/prompt_model.py`, and emotion / cnn / vae inference)
does not import any module in this directory.

The only indirect link: `data/coco/{train,val,test}.json`, produced by `coco_prepare.py`, is the input
data for training the GRU prompt model (`scratch/prompt_train.py`). It is not needed for inference only.
To prepare that data again, run:

    python -m scratch.experiments.coco_prepare --train-images 20000 --val-images 500 --test-images 500

| File | Purpose |
|---|---|
| `coco_prepare.py` | Download COCO 2017 annotations and images; split train/val/test |
| `coco_features.py` | Precompute language features of the descriptions with Qwen |
| `photo_diffusion.py` | U-Net architecture, noise schedule, DDPM sampling |
| `coco_train.py` | Diffusion model training |
| `run_scene_training.py` | Segmented training launcher (works around the cuDNN errors above) |
| `coco_evaluate.py` | Test-set evaluation |

The original training commands and parameters are recorded in the "Historical experiment (paused)"
section (section 6) at the end of `README.txt` in the repository root.
All module paths in those commands changed from `scratch.coco_*` to `scratch.experiments.coco_*`.
