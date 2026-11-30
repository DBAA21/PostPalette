# PostPalette

A web app that turns a post or a photo into writing drafts, meme recommendations and illustrations, with a Chrome extension entry point.

**[Download the latest model weights (models-v2)](https://github.com/TiantongZhang1/PostPalette/releases/tag/models-v2)** · [Full setup, data and experiment notes](README.txt)

## Quick start for teammates

1. Download the latest `main` source of this repository and open the folder that contains `server.py`.
2. Download [postpalette-models-v2.zip](https://github.com/TiantongZhang1/PostPalette/releases/download/models-v2/postpalette-models-v2.zip).
3. Put the model ZIP in the source root. Extract only `artifacts/`, which should give paths such as `artifacts/emotion/best.pt` directly. Back up your own models first if you already have some.

macOS / Linux:

```bash
unzip -o postpalette-models-v2.zip 'artifacts/*' -d .
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python server.py
```

Windows (PowerShell):

```powershell
Expand-Archive -LiteralPath .\postpalette-models-v2.zip -DestinationPath .\models-v2-tmp -Force
Copy-Item -Path .\models-v2-tmp\artifacts -Destination . -Recurse -Force
Remove-Item -Recurse -Force .\models-v2-tmp
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

Open <http://127.0.0.1:8765/>. Local inference runs on the CPU; the first use of the local Qwen model needs an internet connection to download it.

The model bundle contains the **9 self-trained models** that the current features need: emotion Transformer, doodle CNN, conditional VAE, conditional GAN, prompt GRU, 80-class photo object CNN, person/keypoint network, expression CNN and daily-activity CNN. It also includes calibration files, training records, existing test metrics and VAE/GAN samples, so no retraining is needed.

There are no `.pt` files in the GitHub file list because the weights are published as **Release assets**. Downloading the source ZIP or running `git clone` does not include them. The [SHA-256 checksum file](https://github.com/TiantongZhang1/PostPalette/releases/download/models-v2/postpalette-models-v2.zip.sha256) can be used to check the download.

## Current features

- Meme matching for posts: the full popular-template directory, a bundled 100-template snapshot, de-duplication of recent results, "Refresh memes", and source and image links.
- Editable drafts in three styles (expand, humor, concise); retrieval of local example posts.
- Upload a photo to analyze objects, the main activity, people and visible expressions in one pass, then write a post after reviewing the clues.
- Self-trained VAE/GAN generate six doodle sticker categories, and a CNN picks among the candidates.
- A self-trained GRU writes a prompt draft; scene images can optionally be generated with the external GPT Image API.

The page is in English, but Chinese posts are still accepted: Qwen translates them for the models, and rewrites of a Chinese post stay in Chinese.

External image generation requires copying `.env.example` to `.env` and filling in your own `OPENAI_API_KEY`; it is billed by API usage. Other features do not need this key. Keys, personal `.env` files, the Qwen cache and training data are not in the repository or the model bundle.

## Research notes and limitations

All non-LLM local networks are trained from random initialization. Photo recognition and person counting still make clear mistakes, so model output must be checked by a person. Expression categories do not represent real inner emotions, and doodle classification accuracy is not the same as generation quality. Course permission for the external GPT Image API has not been confirmed, and its output is not counted as a self-trained result.

The old Stanford40 action model and the paused COCO diffusion model are in `postpalette-experiments-v2.zip` on the same Release, for reviewing past experiments; everyday use does not need it.

Both bundles publish only `best.pt`; continuing training from the latest batch also needs a local `last.pt` and the same data split. Evaluation, training commands and data sources are in [README.txt](README.txt).
