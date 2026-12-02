PostPalette · Meme recommendations, a self-trained prompt writer and GPT scene images for social posts

Recommends Imgflip memes for a social post (with "Refresh memes"), writes an editable English image prompt, and calls GPT Image to generate a scene image.
It can also rewrite a post with the local Qwen model, find similar reference posts, write a post starting from a photo, or generate six categories of doodle stickers with self-trained VAE/GAN + CNN. The service listens only on 127.0.0.1:8765 and comes with a Chrome extension entry point.
The page is in English, but Chinese posts are still accepted: Qwen translates them for the models, and rewrites of a Chinese post stay in Chinese.


======================================================================
1. Current usage
======================================================================

1. Install (first time)
----------------------------------------------------------------------
The development machine uses Python 3.12; on macOS, Python 3.14 has also been verified to install and pass the offline tests.
All local inference is pinned to the CPU. No GPU is needed, and you do not need the CUDA build of PyTorch.

macOS / Linux (terminal):
   cd PostPalette
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt

Windows (PowerShell):
   cd PostPalette
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The first time you recommend memes or translate Chinese, Qwen/Qwen2.5-1.5B-Instruct (about 3 GB) is downloaded from Hugging Face
and cached in .model-cache/.

2. Download the group's trained models (models-v3, no retraining needed)
----------------------------------------------------------------------
The GitHub source does not include artifacts/. These large files are excluded on purpose; the training results are not missing.
Neither git clone nor the source ZIP downloads the weights. All self-trained models for the current features are published separately on GitHub Releases:
   Release page: https://github.com/TiantongZhang1/PostPalette/releases/tag/models-v3
   Model bundle: https://github.com/TiantongZhang1/PostPalette/releases/download/models-v3/postpalette-models-v3.zip
   Checksum:     https://github.com/TiantongZhang1/PostPalette/releases/download/models-v3/postpalette-models-v3.zip.sha256
v3 ZIP SHA-256: 3504c35fe33878f0f0bd82dd4f18febd35d7b9f422f1e6d960513071703b96c8

Download the ZIP into the project root that contains server.py. If you already have your own trained weights with the same names, back them up first; the commands below overwrite them.
Extract only the artifacts/ part, so MODEL_INSTALL.txt and MODEL_MANIFEST.json from the bundle do not end up in the project root:

macOS / Linux:
   shasum -a 256 postpalette-models-v3.zip      # the output should match the SHA-256 above
   unzip -o postpalette-models-v3.zip 'artifacts/*' -d .
(The .sha256 file uses Windows line endings, so shasum -c on macOS reports that the file cannot be found. Compare the printed hash directly instead.)

Windows (PowerShell):
   (Get-FileHash .\postpalette-models-v3.zip -Algorithm SHA256).Hash   # should match the SHA-256 above (case-insensitive)
   Expand-Archive -LiteralPath .\postpalette-models-v3.zip -DestinationPath .\models-v3-tmp -Force
   Copy-Item -Path .\models-v3-tmp\artifacts -Destination . -Recurse -Force
   Remove-Item -Recurse -Force .\models-v3-tmp

After extraction you get the 9 current models at artifacts/<task>/best.pt. Do not nest another artifacts/ folder:
   emotion          Emotion Transformer Encoder              python -m scratch.train emotion
   cnn              Doodle filter CNN                        python -m scratch.train cnn
   vae              Conditional VAE doodle generator         python -m scratch.train vae
   gan              Conditional GAN doodle generator         python -m scratch.train gan
   prompt           Prompt-draft GRU encoder-decoder         python -m scratch.prompt_train
   photo_tags       80-class photo object tag CNN            python -m scratch.photo_train
   person_pose      Person boxes and 17 keypoints            python -m scratch.person_train
   expression       Visible-expression CNN                   python -m scratch.people_train expression
   daily_activity   Whole-photo daily-activity CNN (with calibration.json)   python -m scratch.activity_train
The bundle also contains training records, test metrics, the daily-activity model-selection record, VAE/GAN samples and a per-file SHA-256 manifest.
The old action model and paused scene model remain in postpalette-experiments-v2.zip on the models-v2 release page. That download is optional and not part of the current default features.
Only the original best.pt files are published (the optimizer state and metadata already in those checkpoints are kept); continuing from the latest batch also needs a local last.pt and the same data split.
The old models-v1 bundle contains only the first 4 doodle/text models (no gan and no photo models) and does not cover all features of this version.
The ZIP, .sha256, .manifest.json, MODEL_INSTALL.txt and MODEL_MANIFEST.json are in .gitignore,
so they will not be committed even if they are left in the root by mistake.

On load, the code checks the task name, random-initialization flag, training steps, label order and vocabulary recorded in each checkpoint,
and accepts only files produced by this project's training scripts. Restart the service after adding or replacing weights to clear the in-process model cache.
The bundle does not contain Qwen weights (downloaded automatically on first use), a GPT image API key, raw data, local caches or user-uploaded images.
Model metrics and quality limits are in sections 3 and 5 and in the bundle notes; in particular, CNN classification accuracy is not a measure of sticker generation quality.

What each feature needs:
   Recommend memes             Qwen only; with emotion weights it also uses the emotion hint, and without them it degrades to Qwen only
   Build prompt from post      prompt weights (Chinese posts also need Qwen for translation)
   GPT scene image             OPENAI_API_KEY (see section 4)
   Doodle sticker              cnn, plus the vae or gan weights for the selected doodle model
   Polish your post            Qwen only
   Find similar references     no model (TF-IDF lexical retrieval)
   Start from a photo          photo_tags, daily_activity, person_pose, expression; if one model is unavailable, the other results are still shown

3. Configure GPT Image (optional)
----------------------------------------------------------------------
macOS / Linux:   cp .env.example .env
Windows:         Copy-Item .env.example .env
Edit .env on your machine and fill in OPENAI_API_KEY. Detailed instructions and verification steps are in section 4.
The service also starts without it; only the generate button for "GPT scene image" is disabled.

4. Start
----------------------------------------------------------------------
macOS / Linux:   .venv/bin/python server.py
Windows:         .\.venv\Scripts\python.exe server.py

Open http://127.0.0.1:8765/ in a browser and stop the service with Ctrl+C. You can choose another port with --port,
but the Chrome extension always connects to 8765.

5. Page status
----------------------------------------------------------------------
On load the page reads GET /api/health, disables features that cannot work, and writes the reason under the button:
   - The badge in the top-right corner shows "Local service connected", "Some models are not trained", "Missing model dependencies" or "Start the local service".
     It shows "Some models are not trained" when any self-trained weight is missing.
   - Missing prompt weights: "Build prompt from post" is disabled.
   - Missing cnn weights or the weights of the selected doodle model (VAE / GAN): "Generate image" is disabled in doodle mode; this is re-checked when you switch models.
   - OPENAI_API_KEY not configured: "Generate image" is disabled in "GPT scene image" mode.
   - Missing emotion weights: "Use emotion model" is unchecked and disabled automatically; recommendations still work.
When a recommendation is degraded (the emotion model was not used, or Qwen did not return a valid doodle category), the status bar lists the reasons in yellow.
The photo area shows the availability of its own models based on /api/health; see "Photo workflow integration" in section 3.

6. How to use
----------------------------------------------------------------------
Meme recommendations: type a post or click "Try an example", then click "Recommend memes". You get three Imgflip memes, a doodle category and an English caption;
   "Refresh memes" avoids templates already shown in this round. See "Meme library expansion" in section 3.
Polish your post: in "Polish your post", choose expand, humor or concise and click "Generate 3 versions"; "Find similar references" searches the bundled examples.
Start from a photo: open "Start from a photo", upload a photo → analyze → review the clues → confirm once → three editable drafts.
Scene image:
   1) Set the generator to "GPT scene image" and click "Build prompt from post". This does not call the paid API.
      Chinese posts are first translated by the local Qwen model, which can be slow; English posts go straight to the self-trained GRU.
   2) Check the model draft and the editable prompt. You can also type a prompt by hand for comparison; manual text does not count as self-trained model output.
   3) Click "Generate image". Only now is the current prompt sent to OpenAI, billed by usage; the output is a 1024×1024 PNG.
Doodle sticker: set the generator to "Doodle sticker", choose "Conditional VAE" or "Conditional GAN" under "Doodle model", then pick a category, color, seed and
   "Cover" or "Transparent sticker", generate and click "Download PNG". Both models generate 16 candidates and the CNN picks one by its score for the target category;
   the same seed is reproducible within one model, and switching models gives a different image.
   The VAE output is 28×28 and is scaled up and laid out at 512×512. The caption is copied separately and is not written into the PNG.

7. Chrome extension
----------------------------------------------------------------------
Keep the service running on the default port 8765. Turn on Developer mode at chrome://extensions/,
click "Load unpacked" and select the extension/ folder.
Select post text on a normal web page, then click the PostPalette icon; the workspace opens with the selected text.
Special pages such as browser settings do not let extensions read the selection; paste the text into the workspace instead.

8. Offline tests
----------------------------------------------------------------------
macOS / Linux:   .venv/bin/python -m unittest discover -s tests -v
Windows:         .\.venv\Scripts\python.exe -m unittest discover -s tests -v
All tests run offline. Self-trained models, Qwen, Imgflip and OpenAI calls are replaced with mocks, so no weights or API key are needed.
   tests/test_models.py          normal, missing-weight degrade and invalid-category paths of suggest / generate_prompt / generate_image
   tests/test_routes.py          HTTP behavior and input validation of /api/image, /api/suggest and /api/prompt
   tests/test_image_pipeline.py  GPT Image integration, no secrets in logs, routing and Origin checks
   tests/test_gan.py, test_memes.py, test_writing.py, test_photo_*.py, test_people.py, test_daily_activity.py
                                 GAN, meme library, rewriting and reference retrieval, photo and person analysis
GitHub Actions (.github/workflows/tests.yml) runs the same tests on every push and pull request.
It installs the CPU build of PyTorch, downloads no weights and calls no external API.
Passing tests does not mean real image generation has been verified; see section 4.


======================================================================
2. API
======================================================================

GET  /api/health      Whether dependencies are installed, whether doodle/text weights exist (checkpoints), whether the image API is configured,
                      and the availability of photo_tags, people_models and daily_activity; never returns secrets.
POST /api/suggest     {"post": "...", "use_sentiment": true}
                      Optional "exclude_ids" (up to 120 template IDs, used by "Refresh memes").
                      Returns memes (with template id), category (may be null), caption, sentiment, catalog (library status), plus
                      emotion_requested, emotion_used, degraded and notices (reasons for degrading).
POST /api/prompt      {"post": "..."}  Returns the model draft, the assembled prompt, the training step and whether translation was used.
POST /api/gpt-image   {"prompt": "..."}  Returns a PNG. This is the only external image-generation entry point.
POST /api/image       {"category", "color", "mode", "seed", "generator": "vae"|"gan"}  Returns a self-trained doodle PNG.
POST /api/rewrite     {"post": "...", "style": "expand|humor|concise"}  Returns three versions rewritten by Qwen.
POST /api/references  {"post": "..."}  Returns the top three lexically matching reference examples; no model and no network.
POST /api/photo-analyze  Raw photo bytes (image/jpeg|png|webp, ≤8 MB); returns activity, object and person analysis in one call.
POST /api/photo-tags, /api/photo-activity, /api/photo-people  Same input; each returns one part (kept for old clients and tests).
POST /api/photo-post  {"labels", "context", "style", "confirmed": true, "activity", "activity_confirmed"}
                      Writes three post drafts from the text clues the user confirmed; does not accept images.
Only requests from the local workspace are accepted (Host and Origin are checked).
Paid image requests are never retried automatically; the service handles one image request at a time.
When a model or external service fails, the API returns 503 with an explanation and the terminal logs diagnostics (image API logs have secrets removed).


======================================================================
3. Modules and course topics
======================================================================

The current version uses "a pretrained LLM (Qwen) + models trained from scratch by the group + an external image API".
The text and doodle part has five self-trained models: emotion Encoder, CNN, conditional VAE, conditional GAN and prompt GRU;
the photo part has four more self-trained models for object tags, person keypoints, visible expressions and daily activities (see "Photo models" below).
Having preparation code and data does not mean a model has been trained; check /api/health to see whether the weights exist.

- Transformer Encoder (emotion): a randomly initialized two-layer Encoder with a training-set vocabulary and random word embeddings,
  trained on eight merged GoEmotions emotion groups with a multi-label BCE loss.
- Prompt draft (scratch/prompt_model.py): random word embeddings + GRU Encoder/Decoder + dot-product attention + a copy-probability mixture.
  No pretrained text encoder, word embeddings or other non-LLM weights are loaded.
- Traditional GenAI (VAE): a randomly initialized conditional VAE trained on six QuickDraw image categories,
  using a BCE reconstruction loss and KL regularization to learn a latent space that can be sampled per category.
- Traditional GenAI (GAN): a randomly initialized conditional GAN (ACGAN) trained on the same six-category QuickDraw data
  and the same split. The discriminator has two output heads (real/fake and the six classes); the generator uses a label-flipped adversarial loss plus a classification loss.
  It is a second doodle model selectable on the page, not a controlled experiment for comparing it with the VAE.
- CNN (doodle filter): an independently, randomly initialized convolutional classifier that recognizes the six doodle categories. The VAE and GAN each generate 16 candidates,
  and the CNN ranks them by the target-category score and picks one. All three share a fixed data split.
- LLM: Qwen/Qwen2.5-1.5B-Instruct, the only model on the machine that loads external pretrained weights.
  It handles Chinese translation, meme candidate ranking, doodle category choice, short captions, post rewriting and writing from photo clues.
- External image API: scene images call OpenAI GPT Image; this use must be disclosed clearly.

Course boundary: GPT image generation is integrated because the group currently chose it; the course materials list LLMs such as ChatGPT but do not explicitly allow image capabilities.
This README therefore does not claim that the instructor approved external image generation, and API output is not counted as a from-scratch image-model result.

Emotion multi-label decision update
----------------------------------------------------------------------
GoEmotions examples may have more than one label, while the old application exposed only the single highest score.
The training/evaluation path now chooses one threshold for each of the eight emotion groups using only the validation split and stores those thresholds in the checkpoint.
Inference returns at most the two highest-scoring labels that pass their own thresholds. If no label passes, the hint is marked uncertain; an old checkpoint without thresholds still uses 0.5 for every class.
The model architecture, vocabulary and weights are unchanged. On the same epoch-8 weights and 5421-example independent test split, changing only the decision rule moved macro F1 from 0.548626 to 0.566510 and micro F1 from 0.598926 to 0.609687.
This is a multi-label F1 improvement, not an accuracy or weight improvement. The best epoch and thresholds use the same validation split, so validation overfitting remains possible; the test split is not used to select checkpoints or thresholds.

PhotoTag V3
----------------------------------------------------------------------
The new object model is a randomly initialized 128×128 residual CNN with GroupNorm, SiLU, four residual stages and combined global average/max pooling (1,968,368 parameters). It loads no pretrained vision weights.
The application reads the architecture and input size from the checkpoint. Existing checkpoints without these fields continue through the legacy 64×64 path.
Training supports AMP, EMA, warmup plus cosine decay, dynamic input size, a separate run directory and conservative class-balanced sampling. V3 automatic suggestions require at least 10 validation true positives and validation precision of at least 0.80; unsupported classes remain manual-only.
The first V3 run used 19972/2000/2000 COCO images at 128×128 and selected step 13500 on validation. On the same independent 2000-image test split, macro F1 moved from 0.273903 to 0.320907, micro F1 from 0.339875 to 0.410751, and 80-class mAP from 0.237626 to 0.302828.
At the validation-selected suggestion rule, test suggestion precision was 0.800310 and recall was 0.172219. These results do not make the model reliable for every photo; every suggested object still requires review.
Example preparation and training commands for the reorganized source tree:
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_prepare --train-images 20000 --val-images 2000 --test-images 2000 --size 128 --workers 12
   .\.venv\Scripts\python.exe -m scratch.photo_prepare
   .\.venv\Scripts\python.exe -m scratch.photo_train --run photo_tags_v3 --architecture residual_v3 --device cuda --batch-size 32 --steps 20000 --balanced --ema --no-cudnn
   .\.venv\Scripts\python.exe -m scratch.photo_compare --baseline-run photo_tags --candidate-run photo_tags_v3
The models-v3 bundle contains the calibrated Emotion checkpoint and 128×128 residual_v3 PhotoTag checkpoint used for these results. The source still accepts the legacy models-v2 checkpoints, but those reproduce the older decision rule and 64×64 object model.

What the prompt model was actually trained on
scratch/prompt_train.py: denoising sequence generation on human COCO 2017 captions on the CPU; 0–20% of words are dropped at random,
some inputs get conversational prefixes such as "today I saw", and the target is the full original caption. Training labels are not synthesized by an LLM.
It reuses the train/val/test captions of the existing 20000/500/500 photos, split in isolation by image ID.
The vocabulary comes only from training captions; validation token NLL selects best.pt; an independent test set reports NLL/perplexity.
The training goal is caption denoising, not human-labeled "social post → best image prompt" data.
So there is a distribution gap for conversational, abstract posts and complex new scenes, and the model may repeat, drop words or make things up.
The model reads at most the first 39 words. The final prompt explicitly keeps the full English post as the factual basis; the model draft is for reference only.
Decoding stops early when a three-word combination repeats, to avoid loops; this is an explicit decoding rule, not a new training result.
The style instructions and facts-first rule in the final prompt are assembled by the program and are not claimed to be learned by the model.
This model is a new research module and does not replace the retained VAE/CNN experiments for the course.

Meme sources
https://imgflip.com/api
The full public popular-template directory, the history cache and the bundled snapshot are merged for recommendation; after usage annotations and topic-word retrieval, Qwen ranks them.
If the directory request fails, the last cache or the bundled snapshot is used; thumbnails still need the internet. Post content is never sent to Imgflip.
Images show their source links; the dataset licenses are not the same as the licenses of third-party meme images.


The feature notes below come from teammates' development records (2026-11-25 to 27), translated without changing their content. Commands are written for Windows; on macOS / Linux replace .\.venv\Scripts\python.exe with .venv/bin/python.

Meme library expansion (2026-11-27)
The old version picked 8 templates out of 22. This version lets the full Imgflip popular directory into recommendations,
and ships the metadata of the 100 templates fetched this time (content/meme_catalog.json), with usage and keyword annotations.
Each time, the current popular directory is fetched online and cached in memory for 10 minutes after a success; after a failure it retries after 1 minute.
The history of popular directories is saved in .model-cache/memes/catalog.json, merged with the bundled directory and de-duplicated, keeping at most 500 templates.
Offline, it uses the last successful cache, then the bundled directory, and only then the basic 22 templates. The images themselves still need the internet.
Lexical/topic-expansion retrieval keeps 18 relevant candidates, adds 6 exploration candidates, and the local Qwen ranks them and returns 3.
Exploration candidates come from the next tier and are not guaranteed to be relevant; the user still has to judge, and there is no human relevance evaluation metric yet.
"Refresh memes" excludes templates already seen or excluded in this round by template ID; when fewer than 3 candidates remain, it suggests starting a new round.
The browser stores only the last 18 template IDs and later recommendations avoid them; post content is not stored, and clearing site storage resets it.
POST /api/suggest gained an optional exclude_ids (up to 120 numeric-string IDs) and returns the catalog status and each template's ID.
The page shows the library size and online/cached status; refreshing does not change an edited caption or a generated image.
This is popular-template retrieval, not a web-wide image search; the current sources are mainly Western memes, and no Chinese meme library is connected.
No new pretrained vision model is used and no retraining is needed. Requests for the public directory do not include user posts.

Photo workflow integration (2026-11-27, current interface)
The flow is now: add a photo → analyze the photo → review the writing clues → confirm once → three editable drafts.
A single "Analyze photo" button calls /api/photo-analyze; after one upload, activity, objects and people are analyzed in turn on the local machine.
Each module handles its own failures; if one model is unavailable, the other results are kept and you can still add notes by hand and continue writing.
The main activity and selected objects are shown together; the full list of 80 object labels is under "Add or change objects", where you can search, add and remove.
Candidate scores, person boxes, poses and visible expressions are under "Recognition details and people candidates". Person descriptions are not used for writing by default;
after checking them, the user can click to add them to the same notes box, or type the number of people, place, activity and other facts they confirmed.
All clues are confirmed once. After changing the activity, objects or notes, the old confirmation and old photo drafts are cleared automatically.
You can write with only manual notes; you do not have to force an uncertain activity or object just to pass the form.
Photo drafts appear in the photo area and can be edited, copied, or sent with "Use this version" into the original post, meme recommendation and image flows.
Photo drafts are written in English.
This subsection describes the interface/API integration itself; the separately trained PhotoTag V3 update is documented above. The other photo models, data sources and course boundary remain as recorded.
The old /api/photo-tags, /api/photo-activity and /api/photo-people endpoints are kept for standalone tests and old clients.
The new photo interface script is dist/photo.js and the main app is dist/app.js; both are served by server.py without a build step.

Post rewriting and reference retrieval (2026-11-25)
Under the post box, choose expand, humor or concise in "Polish your post" and click "Generate 3 versions".
The local Qwen model handles Chinese and English directly and returns three editable versions on the CPU (a Chinese post is rewritten in Chinese); it calls no paid API and adds no training.
The model is told to keep the facts, but this is not a guarantee of factual consistency; people, places, numbers and other details must be checked.
Clicking "Use this version" replaces the current post and clears old recommendations, images and prompts, so old results do not stay attached to new text.
"Restore previous text" keeps only the content before the most recent replacement on this page and never writes the post to disk.

"Find similar references" searches 24 AI-written examples in content/reference_posts.json.
These are project examples, not real user posts; they do not come from internet search and are not claimed to be the teammates' original data.
It uses TF-IDF cosine similarity over consecutive two/three-character Chinese fragments (CJK Unified Ideographs) and English words.
Chinese and English keywords are indexed together; this is lexical retrieval, with no pretrained embeddings, Sentence-BERT or self-trained semantic model.
The page shows the matched words, the source note and the score; when there are not enough lexical matches it returns nothing and does not invent sources.
This is a small retrieval baseline for validating the flow and does not represent open-domain semantic retrieval quality.
You can add licensed reference texts to the JSON, keeping a unique id, topic, text, keywords and matching source information, and restart the service to rebuild the index.
The single example source label in the file currently applies only to AI examples; before adding other sources, update the per-entry source fields and display logic.
POST /api/rewrite {"post":"...","style":"expand|humor|concise"} returns three versions and a model note.
POST /api/references {"post":"..."} returns the top three lexical matches and a note about the reference library; this endpoint has no model dependency and no network access.
Course mapping: rewriting is an allowed LLM application; TF-IDF is a retrieval baseline and is not counted as a new neural-network course topic.


======================================================================
4. GPT Image verification (for teammates)
======================================================================

So far GPT Image has only been tested offline with mocks and has never been called with a real key. A teammate with API credit should verify it once with the steps below.

1. Settings
----------------------------------------------------------------------
Three variables, in the .env file in the project root (copied from .env.example):
   OPENAI_API_KEY=sk-...                 required
   POSTPALETTE_IMAGE_MODEL=gpt-image-1.5 optional, default gpt-image-1.5, must start with gpt-image-
   POSTPALETTE_IMAGE_QUALITY=medium      optional, low / medium / high / auto, default medium
The service reads only these three variable names from .env and ignores other lines.
If a system environment variable with the same name already exists, it wins; the value in .env does not override it.
Restart the service after changing them.

.env is ignored by .gitignore (only .env.example goes into Git). Do not commit .env,
do not send the key in chat, screenshots or teammates' archives, and do not type it into the web page.
Before committing, you can run git status to confirm .env is not in the list of files to commit.

2. Confirm the key was read
----------------------------------------------------------------------
After starting the service, run:
   curl -s http://127.0.0.1:8765/api/health
The response should contain "image_api": {"configured": true, "model": "...", "quality": "..."}.
The endpoint only reports whether a key is configured; it never returns the key itself.
The "GPT scene image" area of the page also shows "Image API configured · model · quality", and the generate button becomes available.

3. A minimal-cost real call
----------------------------------------------------------------------
API requests are billed by usage, separately from a ChatGPT subscription. To keep the cost as low as possible:
   - Set POSTPALETTE_IMAGE_QUALITY=low in .env and restart the service (the size is fixed at 1024×1024).
   - Send only one request with a short hand-written prompt; there is no need to run Qwen or the self-trained models first.

macOS / Linux:
   curl -s -X POST http://127.0.0.1:8765/api/gpt-image \
        -H "Content-Type: application/json" \
        -d '{"prompt":"a red apple on a white table"}' -o gpt-test.png
   file gpt-test.png        # on success it shows PNG image data, 1024 x 1024
Windows (PowerShell):
   Invoke-WebRequest -Method Post -Uri http://127.0.0.1:8765/api/gpt-image `
        -ContentType "application/json" -Body '{"prompt":"a red apple on a white table"}' -OutFile gpt-test.png
You can also type a prompt on the web page and click "Generate image" once.

On failure the response is a JSON error message, and the terminal running the service prints one diagnostic line, for example:
   Inference failed (/api/gpt-image): OpenAI HTTP 403 request_id=req_... type=... code=... message=...
The key and any fragment starting with sk- in the log are replaced with [REDACTED].
After a timeout, check the OpenAI usage page to see whether the request was processed before deciding to retry, to avoid being billed twice.

4. Behavior and alternatives when the model is not available to your account
----------------------------------------------------------------------
When gpt-image-1.5 is not available, the page shows one of these errors:
   403  "This API project has no access to the image model. Check account permissions or organization verification."
        GPT Image models usually require the OpenAI organization to complete Organization verification first.
   404  "The image model is unavailable. Check the configured model name."
   400  "The image request was rejected. Adjust the description or check the model settings." (an unaccepted model name or parameter can also give 400)
See the message field in the terminal log for the exact reason.
Alternative: change POSTPALETTE_IMAGE_MODEL in .env to gpt-image-1, restart the service and try again.
If the cheaper gpt-image-1-mini is listed for your account, you can use that too.
Go by the models currently listed in the OpenAI console.

5. Report the result
----------------------------------------------------------------------
After verifying, send the result to [owner: to be filled in], including:
   - the date, the model name and the quality used
   - success or failure; on failure, the Inference failed line from the terminal (already redacted, safe to paste)
   - on success, the generated gpt-test.png and the cost of this request shown on the OpenAI usage page
Do not attach .env or the key to the report.


======================================================================
5. Training and data (reference only, not needed to run the app)
======================================================================

The commands below download data or train models; use them only when you need to produce the artifacts/ weights again.
Commands are written for Windows; on macOS / Linux replace .\.venv\Scripts\python.exe with .venv/bin/python.

Emotion / CNN / VAE
----------------------------------------------------------------------
Prepare data and check only, without training:
   .\.venv\Scripts\python.exe -m scratch.prepare
   .\.venv\Scripts\python.exe -m scratch.check
prepare does not import PyTorch or load models. check only runs CPU forward passes and data checks; it does no backpropagation and does not update weights.
The preparation script downloads GoEmotions and six QuickDraw categories, taking the first 8000 samples per category.
Data is in data/ and training output in artifacts/; neither is committed to Git.
If the data is already prepared, just run check; running prepare again rebuilds the data with the same rules.

The commands below actually start training:
   .\.venv\Scripts\python.exe -m scratch.train cnn --epochs 12
   .\.venv\Scripts\python.exe -m scratch.train vae --epochs 40
   .\.venv\Scripts\python.exe -m scratch.train emotion --epochs 15
The GAN needs a trained CNN first, because it selects checkpoints by how often the CNN recognizes the target category on the validation set:
   .\.venv\Scripts\python.exe -m scratch.train gan --epochs 40
Run them in order. The default device for emotion/cnn/vae is CUDA; add --device cpu to train on the CPU.
The default device for gan is the CPU; the model has only about 730,000 parameters, one epoch takes about 18 seconds on this machine, and no GPU is needed.
The default learning rate for gan is 2e-4 (a common value for DCGAN/ACGAN), unlike 0.001 for the other three tasks;
pass --lr to override it; the checkpoint records the value actually used.
gan does not support --evaluate: the generator has no meaningful test-set loss, and we should not invent a metric just for uniformity that could be quoted wrongly.
Look at artifacts/gan/samples.png and the per-epoch validation recognizability in artifacts/gan/history.json instead.
That recognizability only says whether the CNN recognizes the category; it does not measure appearance or say whether the GAN is better or worse than the VAE;
the GAN selects checkpoints by this metric and the VAE by validation loss, so their selection criteria differ by design.
The CNN only runs forward passes during GAN training and takes no part in the generator's backpropagation.
The epoch counts above are a starting configuration; quality and time need to be evaluated after the first training run.
Resume example:
   .\.venv\Scripts\python.exe -m scratch.train vae --epochs 60 --resume
Resuming keeps the original data, seed, learning rate and batch size. last.pt stores the last complete epoch,
and best.pt is selected on the validation set. If training stops mid-epoch, it resumes from the last complete epoch.
Every new training run starts from random weights; the text vocabulary is built only from the training set and no external word embeddings are loaded.

Evaluate after training (these commands do not update weights):
   .\.venv\Scripts\python.exe -m scratch.train cnn --evaluate
   .\.venv\Scripts\python.exe -m scratch.train vae --evaluate
   .\.venv\Scripts\python.exe -m scratch.train emotion --evaluate
The test set is not used for training or model selection. Results are written to each task's test_metrics.json.
emotion reports macro/micro F1 and per-class F1; CNN reports accuracy and macro F1;
VAE reports per-image BCE, KL and the normalized total loss. VAE evaluation reconstructs from the latent mean,
which checks reconstruction rather than fully evaluating generation quality. history.json stores per-epoch training/validation metrics and timing.
The VAE's samples.png shows prior samples with a fixed random seed, one row per data category.
The CNN class confidence only measures how strongly a category is recognized; appearance needs a separate human evaluation.

First training results on this machine (2026-11-21)
CNN trained for 12 epochs; on 4800 test images, accuracy 0.963958 and macro F1 0.964001.
The emotion Encoder trained for 15 epochs; epoch 8 was selected by validation macro F1; on 5421 test items,
macro F1 0.548626 and micro F1 0.598926. It overfits later in training, and emotion predictions still make mistakes.
The conditional VAE trained for 40 epochs; the normalized reconstruction plus KL loss on the test set is 0.263622,
with per-image BCE 179.712589 and KL 26.966696. These numbers are not accuracy.
The samples are in artifacts/vae/samples.png and still show blur, deformation and category confusion.
All three models are randomly initialized by scratch/networks.py; trained weights and raw records are saved in artifacts/.

First conditional GAN training results (2026-11-25, CPU)
729096 trainable parameters (552897 on the generator side, 176199 on the discriminator side); 40 epochs in about 723 seconds,
about 18 seconds per epoch on average, batch size 128, lr 2e-4, seed 2026. Training ran in two segments with one resume in between.
Validation recognizability was 0.4192 at epoch 1, 0.8104 at epoch 10, and peaked at 0.8335 at epoch 16;
it then fluctuated between 0.7840 and 0.8290 and was 0.7840 at epoch 40. best.pt is therefore from epoch 16.
Recognizability is computed with the trained CNN on the validation set and measures whether the CNN recognizes the target category;
it does not measure appearance and is not a comparison with the VAE, because the two use different selection criteria.
GAN loss does not relate monotonically to generation quality, so checkpoints are selected with this metric rather than the loss.
The samples are in artifacts/gan/samples.png, six rows for the six categories, with clear variation within each row
and no mode collapse; cat ears, cup handles and flower stems are mostly formed, but lines are still scratchy and details are unstable.

Prompt GRU
----------------------------------------------------------------------
The training data data/coco/{train,val,test}.json is produced by the COCO preparation script (which moved with the COCO experiment to
scratch/experiments/; see section 6). With these three JSON files you can train directly, without downloading photos or generating Qwen features:
   .\.venv\Scripts\python.exe -m scratch.prompt_train --steps 3000 --minutes 10
Resume:
   .\.venv\Scripts\python.exe -m scratch.prompt_train --resume --steps 6000 --minutes 10
Evaluate:
   .\.venv\Scripts\python.exe -m scratch.prompt_train --evaluate
artifacts/prompt/last.pt is updated atomically every batch, saving the model, optimizer and random state; best.pt is selected on the validation set.
Create the file artifacts/prompt/STOP to pause after the current batch, and delete it before resuming.
Restart the service after replacing the weights. Lower NLL does not prove better images; an independent human comparison is needed:
fix the same API model, quality and style, and compare "image directly from the original post" with "image from the self-trained prompt".
Use real posts not used for training or tuning, generate several times, and rate how well people, actions and places match, and any unsupported details.

Initial results on this machine (2026-11-22, CPU)
1146241 parameters, 1200 steps; 100007 training captions and 2501 independent test captions.
Validation NLL at step 1200 is 0.907317; test NLL 0.846904, perplexity 2.332414.
Test results are in artifacts/prompt/test_metrics.json. Weights are not committed to Git and are provided in the models-v3 bundle (see section 1.2).
An English barbecue scene description is mostly copied through; the conversational example "Today I went to the beach ..."
once produced "the to the beach with friends friends friends.", which shows the conversational rewriting ability is still weak.
This version is a runnable experimental baseline and cannot be claimed to be better than using the original post directly. The page keeps the original post and the draft for checking.

Photo models (teammates' development records, translated without changing their content)
----------------------------------------------------------------------
New: write posts with the help of an uploaded photo (2026-11-26)
Recognition improvement experiment: the baseline weights are kept and photo_tags_improved is run separately.
Training continues from the group's self-trained baseline, without loading external pretrained vision weights:
   .\.venv\Scripts\python.exe -m scratch.photo_train --run photo_tags_improved --resume --device cuda --batch-size 32 --learning-rate 0.00015 --balanced --ema --steps 16000 --minutes 10
This command needs the group's baseline checkpoint at artifacts/photo_tags_improved/last.pt first.
--balanced gives half of the sampling chances to positive samples of a random class and keeps ordinary random sampling for the other half.
--ema keeps an exponential moving average with 0.99 decay for parameters and floating-point statistics, used for validation and inference; the raw training weights are saved separately for resuming.
Compare/install: .\.venv\Scripts\python.exe -m scratch.photo_compare --promote
Replacement is decided only by validation macro F1, and the original baseline is backed up to artifacts/photo_tags_baseline.
The new auto-suggestion thresholds are chosen only on the validation set: at least 5 correct suggestions and precision ≥0.7, preferring higher recall.
This is an empirical rule on a limited validation set and does not guarantee the same precision on user photos; unsupported classes are never auto-checked.
The report also records the independent test-set F1, mAP and the actual auto-suggestion precision/recall; see comparison.json.
The test set is used only for the final report, not for model selection or threshold tuning. 80 classes are still supported, and manual correction is always available.
Improvement results: trained to step 16000, the validation set selected step 13500, and val macro F1 rose from 0.309848 to 0.348583.
On the same 500 test photos: macro F1 0.241992 → 0.268075; micro F1 0.344377 → 0.374310.
mAP over the 79 classes with positive samples: 0.243107 → 0.274530 (classes without positive samples are excluded from the AP average).
The old page's actual auto-check policy had precision/recall 0.47125/0.24901;
the new model with validation thresholds has 0.61085/0.17107; precision went up but recall went down, so it is not better in every respect.
Auto-suggestions still have to be checked one by one. The limits of the 64×64 input and small network remain, especially for small objects and rare classes.
The current best.pt is the improved weight; the old version is in artifacts/photo_tags_baseline, and the full comparison is in
artifacts/photo_tags_improved/comparison.json. The first-round historical results are kept below for comparison.

Under the post box, open "Start from a photo" and choose a still JPEG/PNG/WebP (at most 8 MB and 20 million pixels),
click to recognize, check or edit the object labels, add background such as the activity and relationships, then generate three editable post versions.
All 80 official COCO object classes are supported and can be filtered by name; this is not a guarantee of accuracy on 80 classes.
The new model is the randomly initialized RGB CNN in scratch/photo_tags.py, independent of the original six-class doodle CNN.
No pretrained ResNet, CLIP, vision encoder or external image-understanding API is used.
Labels come from the official human annotations in instances_train2017/val2017; they are not guessed from captions or generated by an LLM.
It reuses the existing COCO images and the 20000/500/500 split; the model input is 64×64 and cannot reliably recognize all small objects.
It only classifies whether objects are present (multi-label); it does not detect positions, counts, identities, friendships, activities such as barbecues or travel, or places.
Human confirmation is a required step; information beyond the labels is added by the user. Qwen only receives the confirmed text and never sees the image.
Images are uploaded only to the local machine and processed in memory; they are not written to files or sent to external services.
The post is replaced only when you click "Use this version" on the page; after that you can continue with meme recommendations, rewriting and images.

Prepare labels (no new download is needed if you already have the COCO images and annotations_trainval2017.zip):
   .\.venv\Scripts\python.exe -m scratch.photo_prepare
CPU training:
   .\.venv\Scripts\python.exe -m scratch.photo_train --steps 5000 --minutes 10
With the user's permission, a small-batch GPU run is possible (this path disables cuDNN on this machine to avoid the earlier driver problems):
   .\.venv\Scripts\python.exe -m scratch.photo_train --resume --device cuda --batch-size 32 --steps 10000 --minutes 5
--resume needs an existing last.pt; drop it for the first training run. Training/evaluation defaults to the CPU.
artifacts/photo_tags/last.pt is saved atomically every batch, and best.pt is saved by validation macro F1.
Create artifacts/photo_tags/STOP to stop after the current batch is saved, and delete STOP before resuming.
Checkpoints contain the model, optimizer, data fingerprint and CPU/optional CUDA random states, and support resuming across CPU and GPU.
Evaluate: .\.venv\Scripts\python.exe -m scratch.photo_train --evaluate
The 80 per-class thresholds are chosen only on the validation set; the test set separately reports macro/micro F1 and per-class precision/recall.
With the old weights, a suggested label had to reach max(0.6, validation threshold); the new weights use the validation suggestion thresholds above, at most five. Classes with fewer than 100 training positives or fewer than 5 validation positives
are marked as low-sample and are not auto-checked; these are conservative interaction rules, not confidence calibration or an accuracy guarantee.
Model quality still needs to be evaluated on real user photos. The old model Release v1 does not include this new photo model.
First-round results on this machine: 5000 steps completed, step 3900 selected on validation; on 500 independent test photos,
80-class macro F1=0.241992 and micro F1=0.344377, which shows the overall ability is still weak and is not the same as accuracy.
The test set includes some classes with no or very few positives; per-class results are in artifacts/photo_tags/test_metrics.json.
The page uses more conservative suggestion thresholds, so the auto-checked results are not the same configuration as the F1 above at validation thresholds.
On the first fixed test photo, the model suggested a surfboard but missed the person, who had to be added by the user; this cannot be treated as mature automatic photo-based writing.
The browser flow was verified end to end: upload, recognition, label filtering/adding, background notes, generating three versions and using a version.
One of Qwen's candidates turned "resting at the beach" into "a beach vacation", which has no factual basis; this shows confirmed labels do not
remove the language model's factual drift, and candidates still need human review and cannot be used for automatic publishing.
photo_tags in GET /api/health returns the 80-class catalog and whether the weights exist.
POST /api/photo-tags accepts raw image bytes with Content-Type image/jpeg, image/png or image/webp.
POST /api/photo-post accepts labels, context, style and confirmed:true; it does not accept images.
Restart the service after training or updating weights to clear the cache. Local inference is pinned to the CPU; the GPU is used only for explicitly started training.

Daily-activity writing aid (2026-11-26)
First-round results on this machine: the final choice is a randomly initialized BatchNorm CNN (1233017 parameters); the best checkpoint is batch 8200 and the last resumable state is batch 8580.
On 1401 independent test images: nine-way classification (eight activities + other) accuracy=0.646681, macro F1=0.571414.
On only the 667 photos belonging to the eight supported activities: top-1 accuracy=0.604198, eight-class macro F1=0.550783.
It made a clear suggestion for 284/1401 photos (20.27% coverage), of which 219 were correct (77.11% suggestion precision). The rest are left as uncertain; not every photo can be judged automatically.
The auto-suggestion thresholds were chosen on the validation set; suggestions are currently enabled for eating, running, cycling, clapping and hugging; drinking, sitting and using a laptop are not auto-suggested for now but can still be confirmed manually.
The 80% validation target was not fully reached on the test set; the thresholds were not lowered or raised using the test results. The old 40-class model uses a different task and test set, so their accuracy is not compared directly.
Both configurations were compared on the validation set only, and the selection process is saved in selection.json; the GroupNorm comparison weights/logs are kept in groupnorm_baseline/.
8 test photos fixed in advance by label all passed a check through the real binary API; all results are kept in artifacts/daily_activity/demo/api_results.json, including misclassified samples and samples with no suggestion.

Photo → self-trained whole-image activity CNN → user review/edit → the local Qwen writes three post versions.
Eight supported activities: eating, drinking, running, cycling, clapping, sitting, using a laptop, hugging.
This classifies the main activity of the whole photo; it is not per-person action detection and cannot infer the number of people, relationships or mood from the activity.
The old Stanford40 per-person action classifier is disabled in default inference; its weights and evaluation are kept as an experiment record.
The old person-counting/expression features are integrated into the unified analysis and shown under "Recognition details and people candidates"; they still need human review.

Training data: https://huggingface.co/datasets/Bingsu/Human_Action_Recognition
Only the labeled official HF train split (12600 images) is downloaded; that repository's test labels are all placeholder 0 and are not used for training or evaluation.
The 8 activities above are taken from the 15 original activities, and the other 7 are merged into other; photos from the original COCO split with no identifiable person annotations are added as negatives.
Preprocessing: 160×160 aspect-preserving resize with gray padding, keeping the whole photo; inference does not depend on person boxes or keypoints.
Similarity groups are built with dHash64 Hamming distance ≤4 (including horizontal mirrors), keeping the highest-resolution image in each group; groups with conflicting activity labels are dropped.
Then an 80/10/10 split stratified by the original 15 classes is made; COCO negatives keep the existing train/val/test boundaries and exclude similar photos.
The actual train/val/test on this machine: 10729/1401/1401 images; each of the eight supported activities has about 663–671 training images.
Similar-hash de-duplication cannot guarantee isolation by person identity or original website source, so the metrics still carry a data-bias risk.
Cross-split pixels after the unified preprocessing were also audited: 0 identical photos; 9 cross-source near-hash hits, all checked pair by pair and found to be different photos (collisions caused by shared portrait padding/backgrounds).
The data manifest records the source revision, original Parquet SHA256, sample sources, groups and split records.

The model is a small randomly initialized residual CNN; no external vision weights are downloaded or loaded.
Training samples the eight activities evenly and gives other negatives about 30% of the sampling; it uses light position/scale/flip/color augmentation, label smoothing and EMA.
Validation macro F1 selects best.pt; for the BatchNorm configuration, normalization statistics matching the averaged weights are recomputed on a fixed set of 512 training images before validation.
The first round also kept a GroupNorm + all-class balanced sampling configuration as a validation comparison; only the chosen configuration was tested independently.
Internally there are 9 classes: 8 activities + other. other is only a training negative and does not cover all unknown photos.
On the validation set, a single logit offset for other is first chosen from fixed candidate values to compensate for the difference between the sampling and the actual negative ratio.
Then a suggestion threshold is chosen for each supported activity: at least 12 suggestions, empirical precision ≥0.8, and a gap ≥0.15 between the first and second class.
Classes that do not meet these conditions are not auto-suggested; this is not confidence calibration and does not guarantee 80% correctness on user photos.
Automatic analysis is enabled only when training, the independent test, the threshold record and best.pt correspond; otherwise you can still choose an activity manually to write.
The activity must be checked and confirmed by the user, and the API also validates this. When only an activity is confirmed, no objects are required; the activity clue given to Qwen does not add the number of people or relationships automatically; the LLM draft may still add details that were not provided and must be checked.
Photos are sent only to the local /api/photo-activity; Qwen receives the confirmed activity name/objects/background, never the image.
With very few clues, Qwen may write only a short descriptive sentence; the user still needs to polish it or add background, and a natural draft without factual drift is not guaranteed.

Prepare/train/evaluate:
   .\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
   .\.venv\Scripts\python.exe -m scratch.activity_prepare
   .\.venv\Scripts\python.exe -m scratch.activity_train --device cpu --minutes 20 --steps 9000 --batch-size 24
   .\.venv\Scripts\python.exe -m scratch.activity_train --evaluate --device cpu
This machine currently defaults to the CPU; the GPU had execution failures before, so this round does not retry the GPU automatically.
This round first compared two configurations and then gave the still-improving BatchNorm configuration about 20 more minutes of CPU training.
artifacts/daily_activity/last.pt is updated atomically every batch, saving the model, EMA, optimizer, learning-rate state, random state and training record.
Add --resume if weights already exist; create artifacts/daily_activity/STOP to pause after a complete batch, and remove STOP before resuming.
Evaluation writes artifacts/daily_activity/test_metrics.json and calibration.json. Thresholds are chosen only on the validation set; the test set is not used for tuning.
The old models-v1 bundle does not include the new daily-activity weights. Inference needs only the matching best.pt, calibration.json and test_metrics.json; resuming also needs last.pt and data with the same split.
The web app is still started with python server.py.

New person-analysis experiment (2026-11-26)
Goal: person candidate boxes / person count → 17 body keypoints → per-person action and visible-expression candidates → human review → post.
Unlike the old 80-class object-presence classifier, the count comes from individually boxed instances; the person class score is not treated as a count.
PersonPoseNet: a randomly initialized residual CNN + two-layer feature fusion + outputs for a center heatmap, boxes, 17-point coordinates and visibility.
Multiple people go through peak filtering and IoU NMS; the detection threshold is chosen only on the validation set, and at most 10 candidates are shown at once.
"Two people in one frame" does not mean friends, a couple or a group photo; it only reports a possible group photo and asks the user to confirm, without inferring identities or relationships.
Basic raised-hand/upright/bent-knee poses are geometric rules on predicted keypoints, not claimed to be extra trained action labels.
Action and expression use independently, randomly initialized residual CNNs with EMA weights; no pretrained vision weights are loaded.
COCO: 30000 training + 1000 validation + 1000 test images prepared; original images re-fetched and resized to 192×192 with padding.
80% of training samples contain people, sampled in buckets of 1/2/3/4/5+ people, and 20% contain no people; the natural distribution of validation/test is unchanged.
Official non-crowd person boxes and keypoints are used; people whose short side is <5 pixels at the input size are excluded from the targets, and crowd regions are ignored.
So the output is the number of distinguishable person candidates, not an exact count of a crowd. Images with crowd are excluded from the count error in evaluation.
Stanford40: the official 40 daily actions with person boxes. The official train/test split is used, with 20% of each training class held out for validation;
the main person box plus 15% context is cropped to 128×128, and exact-pixel de-duplication gives priority to the test set.
FER2013: the auto-converted Parquet of Hugging Face Jeneral/fer-2013; only bytes and labels are read, with no dataset scripts or pickle executed.
Exact-pixel de-duplication with test-set priority, and 2500 training items held out for validation. There are no identity labels, so isolation by identity cannot be claimed.
The seven expression classes are appearance categories of the dataset, not verifiable real inner emotions.
Actual splits on this machine (train/val/test): action 3200/800/5532; expression 24442/2500/7092.
The first person model trained for 20000 batches, with batch 19500 selected on validation; 1000 independent test photos.
IoU≥0.5: precision=0.588595, recall=0.344048, F1=0.434260.
On test photos without crowd, exact count rate=0.575130 and count MAE=0.831088;
of these, 93 photos contain two people, with an exact count rate of only 0.311828, so it still cannot reliably recognize every two-person photo.
PCK@0.2 for matched people=0.827220, only for matched people; it is not the pose success rate over whole images.
The main current failure is missed detections; the overall count rate includes many photos without people and cannot stand in for two-person/multi-person results.
The first action model selected batch 6600 on validation; on 5532 official cropped test person images,
top-1 accuracy=0.182574, top-3 accuracy=0.357737, macro F1=0.174779.
Action recognition is currently very weak; only a few high-scoring candidates are worth referring to, and "the model gave three candidates" cannot be treated as reliable recognition.
The first expression model trained for 7220 batches, with batch 7200 selected on validation; on 7092 independent cropped test faces,
accuracy=0.526650 and macro F1=0.480517. The smile class F1 is 0.756360; the other classes are still clearly confused.
These are results on already-cropped FER faces and are not the success rate of expression analysis for each person in full photos.
Expression classification is attempted only when detection/keypoint checks pass, both eyes/nose are visible enough and the estimated face region is large enough.
When the top action or expression score is below 0.7, or less than 0.2 above the second, it is shown as uncertain; these thresholds are not confidence calibration.
The expression input region is estimated from body keypoints, not a reliable face detector, so it may still be cropped wrongly and must be checked by a person.

Sources and data preparation:
https://cocodataset.org/#download
https://vision.stanford.edu/Datasets/40actions.html
https://huggingface.co/datasets/Jeneral/fer-2013
The detection-datasets/coco and Stanford40 mirrors on HF were also reviewed; the current person/action images come from the original official sources.
   .\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
   .\.venv\Scripts\python.exe -m scratch.people_prepare expression
   .\.venv\Scripts\python.exe -m scratch.people_prepare action
   .\.venv\Scripts\python.exe -m scratch.people_prepare people --train 30000 --val 1000 --test 1000 --size 192
The three preparation tasks are independent, and image downloads can reuse the local cache. Annotation files, actual download counts and failure records are saved in each manifest.
Training entry points (serial, atomic save every batch, resumable; after this round's GPU errors the default is the CPU):
   .\.venv\Scripts\python.exe -m scratch.people_train expression --minutes 15 --device cpu
   .\.venv\Scripts\python.exe -m scratch.people_train action --minutes 25 --batch-size 16 --device cpu
   .\.venv\Scripts\python.exe -m scratch.person_train --minutes 50 --batch-size 8 --device cpu
These are first-training examples; if weights already exist you must add --resume, and the program will not overwrite existing training progress.
Add --resume to the same task to restore the model, optimizer and CPU/CUDA random states from last.pt; best.pt is selected on the validation set.
This round's action GPU training hit CUBLAS_STATUS_EXECUTION_FAILED after saved batch 2195;
the GPU flow was stopped and not retried repeatedly. It then switched to the CPU, first resuming action for 10 minutes and then training the person model for up to 50 minutes:
   .\.venv\Scripts\python.exe -m scratch.people_recover
people_recover is this round's recovery script; it needs an existing action last.pt and the complete person data before starting, and is not a general entry point for a first install.
The original GPU error log and recovery state are in artifacts/people_pipeline/. This round did not retry the GPU; scratch.people_run is the old GPU flow and must not be used to resume on this machine.
artifacts/people_pipeline/STOP pauses the whole new flow; once paused, STOP must be deleted explicitly before resuming.
Create artifacts/expression/STOP, artifacts/action/STOP or artifacts/person_pose/STOP to pause the corresponding training.
These modules are fully independent of the old photo_tags checkpoint; neither the old model nor the four-model Release v1 includes the new person-analysis weights.
Independent test: for each training command above, drop --minutes/--batch-size and add --evaluate --device cpu.
Detection reports precision/recall/F1 at IoU≥0.5, count MAE/exact count rate, and PCK@0.2 for matched people.
These are not the official COCO AP/OKS metrics and are not directly comparable with official leaderboard numbers.
In the UI, "Analyze people, actions and visible expressions" sends data only to the local /api/photo-people and calls no external image-understanding API.
Person-analysis drafts are added to the post background only after the user edits/checks and confirms them; Qwen still receives only text.
When the person model's validation F1 is below 0.35, the API refuses to output a count automatically; the existence of a training checkpoint does not mean the quality is acceptable.
The fixed API demo is in artifacts/people_demo/: before looking at model output, the first test-set photo with two people and visible face keypoints was chosen by annotation (COCO ID 91500).
This round detected both people correctly, but the top actions were reading and using a computer, which do not match the game-controller activity in the photo, and both were marked uncertain; the expressions were also uncertain.
This one correctly counted sample does not represent overall results on two-person photos. analysis.json keeps the actual API output; manual_facts_writing.json is a writing check on human-reviewed clues and cannot be treated as automatic visual output.

Data sources and processing records
----------------------------------------------------------------------
GoEmotions (Google Research, Apache-2.0)
https://github.com/google-research/google-research/tree/master/goemotions
The official train/dev/test boundaries are kept; exact duplicate normalized texts are removed, with test/validation kept first.
The 28 original labels are merged into eight groups according to scratch/config.py, keeping multiple labels.
This label merge is a project design choice, so metrics for the eight-group task cannot be compared directly with the original 28-class leaderboard.
Emotion outputs are model scores rather than calibrated probabilities. Per-class decision thresholds are selected only on the validation split as described above.

Quick, Draw! (Google Creative Lab, CC BY 4.0)
https://github.com/googlecreativelab/quickdraw-dataset
https://creativecommons.org/licenses/by/4.0/
The first 8000 images per category are streamed from the official 28×28 bitmaps, exact duplicate bitmaps are removed globally,
and each category is shuffled and split 80/10/10 into train/val/test. This is prefix sampling and does not cover the full data distribution.
The category order is smiley face, cat, coffee cup, sun, flower, birthday cake.
Each manifest.json records the source URL, a hash of the downloaded content, the sample count, the time and the split rule.
Trained weights record the data fingerprint, random-initialization flag, training steps, configuration and validation history.
Neither dataset has post-to-meme relevance labels; meme relevance needs a separate human evaluation set.

Sharing the project
----------------------------------------------------------------------
When sharing the source, exclude .env, .venv, .model-cache, data, artifacts and __pycache__.
To reproduce, the team downloads the models-v3 bundle directly (see section 1.2); there is no need to prepare data or train again.
Other pretrained weights left in an old .model-cache are not used by the current code.


======================================================================
6. Historical experiment (paused): COCO text-conditioned scene diffusion
======================================================================

This part is paused. It is not the image-generation path of the current web app, and the main code does not call it. The code is in scratch/experiments/,
and the reasons for pausing are in scratch/experiments/README.md. The old /api/scene endpoint has been removed; the original models, data and checkpoints were not deleted.
All module paths changed from scratch.coco_* to scratch.experiments.coco_*.

The scene model takes the full text description directly, aiming to learn combinations of people, objects, actions and settings.
It uses human COCO 2017 photo captions. The RGB U-Net, language-feature projection and two-layer conditioning Encoder are all randomly initialized,
and by default the rule-permitted pretrained Qwen provides the language features. No pretrained CLIP, VAE, vision backbone or super-resolution model is used.
Qwen only provides language features of the descriptions and does not generate images or image-model weights.

Prepare COCO data (also the training data source of the prompt GRU):
First put the official annotations_trainval2017.zip in data/coco/.
Official download page https://cocodataset.org/#download
Valid HTTPS annotation URL:
https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_prepare --train-images 20000 --val-images 500 --test-images 500
Images are downloaded from the same official S3 storage, keeping each image's source and license ID.
The training subset comes from train2017. Validation and test are non-overlapping subsets of val2017,
not the official unlabeled COCO test2017. Images are resized with the full composition preserved and gray padding, without a pretrained preprocessor.

Time-limited GPU training:
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_features --batch-size 64
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_train --width 64 --batch-size 32 --steps 100000 --hours 1.5
The first line only runs the permitted Qwen to precompute language features and does not train Qwen; the second trains the image diffusion network from scratch.
--text-mode scratch runs a comparison with fully self-trained language conditioning; the default is --text-mode qwen.
On the development machine, switching from sampling back to training in the same process caused cuDNN execution errors,
so the segmented launcher is recommended on this machine: it ends the process every 1000 batches and starts the next segment from a full checkpoint:
   .\.venv\Scripts\python.exe -m scratch.experiments.run_scene_training --minutes 90 --batch-size 96
--minutes is a cumulative training budget that subtracts the training time already recorded in the checkpoint; it stops automatically when the budget is reached.
last.pt is still saved every minibatch, and sample images and validation results are saved at the end of each segment.
This machine also disables fused/Flash attention and uses the standard math SDP and deterministic cuDNN convolutions.
Training and sampling run serially to reduce CUDA execution errors in this Windows/Blackwell environment.
--hours limits this training loop's duration; saving, validation and sampling may take a little extra time.
To resume, add --resume and use the same data and model configuration.
Scene training defaults to --checkpoint-every 1: after each minibatch, artifacts/scene/last.pt is updated atomically,
saving the model, EMA, AdamW optimizer, step and the Python/NumPy/PyTorch CPU/CUDA random states.
Each batch's loss is recorded in artifacts/scene/batches.jsonl; every batch updates the same checkpoint file.
--save-every controls the interval for validation, best.pt and sample images, 500 batches by default; it can be changed to 1000.
Saving the full state every batch adds I/O time. To write less often later, set --checkpoint-every 50 explicitly.
Ctrl+C exits normally after saving the current batch and also saves a set of samples.
You can also create the file artifacts/scene/STOP to request a pause. Delete this STOP file before resuming.
Example of training one short segment at a time:
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_train --width 64 --batch-size 32 --session-batches 1000 --steps 100000 --hours 1.5
Then train the next segment:
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_train --resume --session-batches 1000 --steps 100000 --hours 1.5
Resuming keeps the batch size in the checkpoint by default, and the seed stays the same. Passing a new batch size explicitly adjusts GPU memory use;
later batches are sampled at the new size, and the existing weights and optimizer are kept. Non-deterministic GPU operators may cause tiny numerical differences.
This model is for experiments only; an initial 1–2 hours of training cannot guarantee generality, realism or correctly following complex descriptions.
The native images are 64×64; enlarging them in the interface does not add real detail.
Training output is in artifacts/scene/, and the EMA model is used for sampling.
The four prompts sampled periodically are saved in sample_prompts.json and use the same initial noise to compare the effect of the text.
Early fast DDIM sampling had obvious noise artifacts; full 1000-step DDPM sampling is now the default.
Random sample images record sampler metadata per image; generation takes longer than the old fast sampling.
After training:
   .\.venv\Scripts\python.exe -m scratch.experiments.coco_evaluate
The test set records the denoising error for matched/mismatched text and the text sensitivity under fixed noise.
These metrics cannot prove that images look good or are semantically correct; the samples must also be checked by a person.
