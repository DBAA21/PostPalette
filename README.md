<div align="center">

# ✦ PostPalette

**Turn a social post — or a photo — into meme picks, polished drafts and hand-drawn-style doodles.**
A local web workspace with a Chrome extension entry point. Everything except optional scene images runs on your CPU.

[![Offline tests](https://github.com/TiantongZhang1/PostPalette/actions/workflows/tests.yml/badge.svg)](https://github.com/TiantongZhang1/PostPalette/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20inference-EE4C2C?logo=pytorch&logoColor=white)
![Models](https://img.shields.io/badge/self--trained%20models-9-5936b8)

<img src="docs/images/hero.png" alt="PostPalette workspace: post editor on the left, image workspace on the right" width="900">

</div>

---

## What it does

| | Feature | How |
|---|---|---|
| 🎭 | **Meme recommendations** | Picks 3 templates from a live Imgflip catalog (100+ templates, cached offline), writes a short caption and suggests a doodle category. "Refresh memes" never repeats a template within a round. |
| 💬 | **Emotion-aware ranking** | A self-trained Transformer encoder returns up to two emotion groups using per-class thresholds selected on the validation split; if none pass, the hint is marked uncertain. |
| ✍️ | **Polish your post** | Rewrites the post three ways — expand, humor or concise — with a local Qwen model, and finds similar example posts. |
| 📷 | **Start from a photo** | One click analyzes objects (80 classes), the main activity, and people with visible expressions. The object pipeline supports the 128×128 residual V3 CNN and legacy 64×64 checkpoints. |
| 🖍️ | **Doodle stickers** | A self-trained conditional VAE or GAN draws 16 candidates in one of six categories; a CNN picks the most recognizable one. Download as a cover or a transparent sticker. |
| 🖼️ | **Scene images (optional)** | A self-trained GRU drafts an image prompt from the post; you edit it, then send it to the OpenAI GPT Image API. |
| 🧩 | **Chrome extension** | Select text on any page, click the icon, and the workspace opens with that text. |

Chinese posts work too: Qwen translates them for the models, and rewrites of a Chinese post stay in Chinese. The interface is in English.

## How it works

```mermaid
flowchart LR
    subgraph Input
        P[Post text]
        X[Chrome extension<br/>selected text]
        F[Photo]
    end
    X --> P
    P --> E[Emotion encoder<br/><i>self-trained</i>]
    P --> Q[Qwen 2.5 1.5B<br/><i>local LLM</i>]
    E --> Q
    C[(Imgflip catalog)] --> Q
    Q --> M[3 memes + caption<br/>+ doodle category]
    Q --> R[3 rewrites]
    P --> G[GRU prompt writer<br/><i>self-trained</i>] --> O[GPT Image API<br/><i>optional, paid</i>]
    K[Category + seed] --> V[VAE or GAN<br/>16 candidates] --> N[Doodle CNN<br/>picks the best] --> S[PNG sticker]
    F --> T[Object CNN · Activity CNN<br/>People + expression nets]
    T --> U{You review<br/>and confirm}
    U --> Q
```

The server (`server.py`) only listens on `127.0.0.1`, accepts requests from its own page, and never sends your post to Imgflip. Only the optional GPT Image step leaves your machine.

## A closer look

<table>
<tr>
<td width="50%" valign="top">

**Doodles from the two generators** — same seed, six categories.
VAE strokes are softer; GAN strokes are sharper but less consistent.

<img src="docs/images/doodles.png" alt="VAE and GAN doodles for smiley face, cat, coffee cup, sun, flower and birthday cake">

**Three rewrites in one click** (humor style)

<img src="docs/images/rewrite.png" alt="Three humorous rewrites of a post about a cat knocking over coffee" width="380">

</td>
<td width="50%" valign="top">

**Image workspace** — a GAN cat as a transparent sticker

<img src="docs/images/doodle-workspace.png" alt="Image workspace showing a conditional GAN cat doodle on a transparent background" width="380">

</td>
</tr>
</table>

## The models

Every non-LLM network below was trained from random initialization by the team; Qwen is the only pretrained model loaded locally.

| Model | Task | Params | Data | Test result |
|---|---|---:|---|---|
| Emotion encoder | 8 emotion groups, multi-label | 1.81 M | GoEmotions | macro F1 0.567 with validation thresholds |
| Doodle CNN | 6-class doodle classifier | 0.17 M | Quick, Draw! | accuracy 0.964 |
| Conditional VAE | Doodle generator | 1.10 M | Quick, Draw! | normalized loss 0.264 |
| Conditional GAN | Doodle generator (ACGAN) | 0.73 M | Quick, Draw! | best validation recognizability 0.834 |
| Prompt GRU | Post → image-prompt draft (attention + copy) | 1.15 M | COCO captions | perplexity 2.33 |
| Object CNN V3 | 80 COCO object classes, multi-label | 1.97 M | COCO | macro F1 0.321 |
| Activity CNN | 8 everyday activities + other | 1.23 M | Human Action Recognition + COCO | accuracy 0.647 |
| Person / pose net | People boxes + 17 keypoints | 0.60 M | COCO | F1 0.434 at IoU ≥ 0.5 |
| Expression CNN | 7 visible-expression classes | 0.47 M | FER-2013 | accuracy 0.527 |
| **Qwen2.5-1.5B-Instruct** | Translation, ranking, captions, rewrites | 1.5 B | pretrained | — |

These are small models with clear limits; the numbers come from each model's held-out test split. See [README.txt](README.txt) for training setups, data splits and per-class results.

The [models-v3 release](https://github.com/TiantongZhang1/PostPalette/releases/tag/models-v3) contains the calibrated Emotion checkpoint and 128×128 PhotoTag V3 checkpoint used for the results above. The source remains backward-compatible with models-v2 checkpoints; weights are not stored in Git.

## Quick start

**1. Install** (Python 3.12 recommended; 3.14 also works)

```bash
git clone https://github.com/TiantongZhang1/PostPalette.git && cd PostPalette
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**2. Get the trained weights** — they are published as a [Release asset](https://github.com/TiantongZhang1/PostPalette/releases/tag/models-v3), not in git.

```bash
curl -LO https://github.com/TiantongZhang1/PostPalette/releases/download/models-v3/postpalette-models-v3.zip
shasum -a 256 postpalette-models-v3.zip   # 3504c35fe33878f0f0bd82dd4f18febd35d7b9f422f1e6d960513071703b96c8
unzip -o postpalette-models-v3.zip 'artifacts/*' -d .
```

**3. Run**

```bash
.venv/bin/python server.py
```

Open <http://127.0.0.1:8765/>. The first meme or rewrite request downloads Qwen (~3 GB) and takes a little longer.

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
(Get-FileHash .\postpalette-models-v3.zip -Algorithm SHA256).Hash
Expand-Archive -LiteralPath .\postpalette-models-v3.zip -DestinationPath .\models-v3-tmp -Force
Copy-Item -Path .\models-v3-tmp\artifacts -Destination . -Recurse -Force
Remove-Item -Recurse -Force .\models-v3-tmp
.\.venv\Scripts\python.exe server.py
```
</details>

<details>
<summary><b>Optional: GPT scene images</b></summary>

```bash
cp .env.example .env    # then set OPENAI_API_KEY in .env and restart the server
```

The key stays on the server and is never sent to the browser. Requests are billed by OpenAI per use. Every other feature works without it.
</details>

<details>
<summary><b>Chrome extension</b></summary>

Keep the server on port 8765, open `chrome://extensions/`, turn on **Developer mode**, click **Load unpacked** and choose the `extension/` folder. Select text on any page and click the PostPalette icon.
</details>

If a model is missing, the page says which file is absent and disables only that feature; meme recommendations fall back to Qwen-only ranking when the emotion weights are not installed.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

107 offline tests cover the model wrappers, calibrated Emotion decisions, PhotoTag V3 compatibility, every API route, the meme catalog, photo analysis, rewriting and the GPT Image adapter (including that API keys never reach logs or responses). Trained models, Qwen, Imgflip and OpenAI are all mocked, so the suite needs no weights and no network. GitHub Actions runs it on every push and pull request.

## Project layout

```
server.py            local HTTP server and API routes
models.py            Qwen + self-trained model loading and inference
memes.py             Imgflip catalog, caching and shortlisting
photo_*.py, people_analysis.py, activity_posts.py
                     photo analysis and photo-to-post writing
references.py        TF-IDF search over example posts
image_api.py         OpenAI GPT Image adapter (server-side key)
dist/                web page (plain HTML/CSS/JS, no build step)
extension/           Chrome extension
scratch/             model definitions, data preparation and training scripts
scratch/experiments/ paused COCO scene-diffusion experiment
tests/               offline test suite
```

## Limitations and responsible use

- **Review everything.** Qwen can add details you never wrote, and the photo models misidentify objects, activities and expressions. The page asks you to confirm photo clues before any writing happens.
- **Expressions are not emotions.** The expression model labels what a face looks like, not how a person feels; the app never infers relationships between people.
- **Doodles are 28×28.** Upscaling adds no detail, and the CNN's category score is not a measure of drawing quality.
- **Meme images are third-party content.** The app links to Imgflip sources; dataset licenses do not cover those images.
- **External image generation** has not been confirmed as allowed for course credit, and its output is not counted as a self-trained result.

## Data and credits

[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Apache-2.0) ·
[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0) ·
[COCO](https://cocodataset.org/) ·
[Stanford 40 Actions](https://vision.stanford.edu/Datasets/40actions.html) ·
[FER-2013](https://huggingface.co/datasets/Jeneral/fer-2013) ·
[Human Action Recognition](https://huggingface.co/datasets/Bingsu/Human_Action_Recognition) ·
[Imgflip API](https://imgflip.com/api) ·
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0)

Built as a team course project. Full setup notes, API reference, training commands and experiment records are in **[README.txt](README.txt)**.
