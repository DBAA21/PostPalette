const byId = (id) => document.getElementById(id);
const post = byId("post");
const caption = byId("caption");
const category = byId("category");
const seed = byId("seed");
const color = byId("color");
const status = byId("status");
const art = byId("art");
const download = byId("download");
const sentiment = byId("sentiment");
const useSentiment = byId("use-sentiment");
const connection = byId("connection");
const generator = byId("generator");
const doodleModel = byId("doodle-model");
const scenePrompt = byId("scene-prompt");
const modes = [...document.querySelectorAll('input[name="format"]')];
const controls = [post, caption, category, seed, color, generator, doodleModel, scenePrompt, useSentiment, ...modes, byId("sample"), byId("analyze"), byId("refresh-memes"), byId("generate"), byId("build-prompt"), byId("rewrite-style"), byId("rewrite-post"), byId("find-references"), byId("restore-post"), byId("photo-file"), byId("photo-context"), byId("photo-style"), byId("photo-analyze"), byId("photo-write"), byId("photo-confirm"), byId("activity-choice"), byId("photo-filter"), byId("use-people")];
const doodleModelNames = { vae: "Conditional VAE", gan: "Conditional GAN" };
const sentimentLabels = {
  joy: "joy", sadness: "sadness", anger: "anger", fear: "fear",
  surprise: "surprise", affection: "affection", neutral: "neutral", other: "other",
};
let imageUrl = null;
let health = null;
// Controls that /api/health says cannot work; run() must not re-enable them.
const blocked = new Set();
let previousPost = null;
let appBusy = false;
let seenMemeIds = [];
let displayedMemeIds = [];
let memeTotal = 0;
let memeRemaining = 0;
let memePost = "";
let recentMemeIds = [];
try {
  const saved = JSON.parse(localStorage.getItem("postpalette-recent-memes") || "[]");
  if (Array.isArray(saved)) recentMemeIds = [...new Set(saved.filter((id) => typeof id === "string" && /^[0-9]{1,20}$/.test(id)))].slice(-18);
} catch { /* Recommendations also work when browser storage is unavailable. */ }

function syncMemeControls() {
  byId("refresh-memes").disabled = appBusy || !displayedMemeIds.length
    || memePost !== post.value.trim() || memeRemaining < 3 || seenMemeIds.length > 117;
}

function say(message, error = false) {
  status.textContent = message;
  status.dataset.state = error === "warn" ? "warn" : error ? "error" : "";
}

function block(control, reasonId, reason) {
  if (reason) blocked.add(control);
  else blocked.delete(control);
  control.disabled = Boolean(reason);
  control.title = reason;
  byId(reasonId).textContent = reason;
}

function missingWeights(tasks) {
  const absent = tasks.filter((task) => !health.checkpoints[task]);
  return absent.length
    ? "Missing model weights " + absent.map((task) => "artifacts/" + task + "/best.pt").join(", ") + ". Add them and restart the service."
    : "";
}

function applyAvailability() {
  if (!health) return;
  const dependencies = health.missing.length
    ? "Missing local dependencies " + health.missing.join(", ") + ". Install them as described in the README and restart the service."
    : "";
  const emotion = dependencies || (health.checkpoints.emotion ? ""
    : "Missing emotion model weights artifacts/emotion/best.pt; recommendations will use Qwen only.");
  if (emotion) useSentiment.checked = false;
  block(useSentiment, "emotion-reason", emotion);
  block(byId("analyze"), "analyze-reason", dependencies);
  block(byId("build-prompt"), "build-reason", dependencies || missingWeights(["prompt"]));
  block(byId("generate"), "generate-reason", generator.value === "scene"
    ? (health.image_api.configured ? "" : "OPENAI_API_KEY is not configured: set it in the project .env and restart the service.")
    : dependencies || missingWeights([doodleModel.value, "cnn"]));
}

function clearImage() {
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  art.removeAttribute("src");
  art.hidden = true;
  byId("placeholder").hidden = false;
  download.disabled = true;
}

function resetForPost() {
  byId("count").textContent = post.value.length + " / 1000";
  byId("memes").replaceChildren();
  seenMemeIds = [];
  displayedMemeIds = [];
  memePost = "";
  byId("meme-info").textContent = "Matches memes from the full popular catalog and skips templates you saw recently.";
  syncMemeControls();
  sentiment.textContent = "Recommendations come from Imgflip. You can open the source or copy the image link.";
  caption.value = "";
  scenePrompt.value = "";
  byId("prompt-info").textContent = "Write a post on the left first, then build and review the prompt.";
  byId("prompt-details").hidden = true;
  byId("prompt-draft").textContent = "";
  byId("rewrite-results").replaceChildren();
  byId("reference-results").replaceChildren();
  byId("reference-info").textContent = "The reference library holds 24 AI-written project examples, not real user posts or live web search; matching is by word overlap.";
  clearImage();
  say("");
}

async function request(path, data) {
  if (location.protocol === "file:") {
    throw new Error("Run python server.py, then open http://127.0.0.1:8765/.");
  }
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": data instanceof Blob ? data.type : "application/json" },
      body: data instanceof Blob ? data : JSON.stringify(data),
    });
  } catch {
    throw new Error("Lost connection to the local service. Check that the server terminal is still running.");
  }
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.error || "Request failed. Check the server terminal.");
  }
  return response;
}

async function run(message, action) {
  appBusy = true;
  controls.forEach((control) => { control.disabled = true; });
  byId("photo-tags").querySelectorAll("input").forEach((input) => { input.disabled = true; });
  say(message);
  try {
    await action();
  } catch (error) {
    say(error.message, true);
  } finally {
    appBusy = false;
    controls.forEach((control) => { control.disabled = blocked.has(control); });
    byId("photo-tags").querySelectorAll("input").forEach((input) => { input.disabled = false; });
    photoWorkflow.syncReview();
    syncMemeControls();
  }
}

function requirePost() {
  if (post.value.trim()) return true;
  say("Enter a post first, or click \"Try an example\".", true);
  post.focus();
  return false;
}

function textAction(label, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "link";
  button.textContent = label;
  button.addEventListener("click", action);
  return button;
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    say("Text copied.");
  } catch {
    say("The browser blocked copying. Select the text and copy it manually.", true);
  }
}

function showVersions(result, containerId = "rewrite-results") {
    byId(containerId).replaceChildren();
    result.versions.forEach((version, index) => {
      const card = document.createElement("article");
      card.className = "text-result";
      const heading = document.createElement("h4");
      heading.textContent = "Version " + (index + 1);
      const editor = document.createElement("textarea");
      editor.maxLength = 1000;
      editor.value = version;
      editor.setAttribute("aria-label", "Edit rewrite version " + (index + 1));
      const actions = document.createElement("div");
      actions.className = "text-actions";
      actions.append(textAction("Use this version", () => {
        if (post.disabled) { say("Please wait for the current action to finish.", true); return; }
        if (!editor.value.trim()) { say("The rewrite cannot be empty.", true); return; }
        previousPost = post.value;
        post.value = editor.value;
        byId("restore-post").hidden = false;
        resetForPost();
        post.focus();
        say("Post replaced. You can recommend memes or build an image prompt next, or restore the previous text.");
      }), textAction("Copy", () => copyText(editor.value)));
      card.append(heading, editor, actions);
      byId(containerId).append(card);
    });
    say(result.notice);
}

byId("rewrite-post").addEventListener("click", () => {
  if (!requirePost()) return;
  run("Generating three rewrites locally; the first CPU load may take a while…", async () => {
    const response = await request("/api/rewrite", { post: post.value, style: byId("rewrite-style").value });
    showVersions(await response.json());
  });
});

byId("restore-post").addEventListener("click", () => {
  if (previousPost === null) return;
  post.value = previousPost;
  previousPost = null;
  byId("restore-post").hidden = true;
  resetForPost();
  say("Previous text restored.");
});

byId("find-references").addEventListener("click", () => {
  if (!requirePost()) return;
  run("Searching local reference examples…", async () => {
    const response = await request("/api/references", { post: post.value });
    const result = await response.json();
    byId("reference-results").replaceChildren();
    byId("reference-info").textContent = result.corpus_description + " " + result.corpus_count + " entries; scores measure word overlap, not the probability of being correct.";
    for (const match of result.matches) {
      const card = document.createElement("article");
      card.className = "text-result";
      const heading = document.createElement("h4");
      heading.textContent = match.topic + " · match score " + match.score.toFixed(3);
      const text = document.createElement("p");
      text.textContent = match.text;
      const source = document.createElement("p");
      source.className = "hint";
      source.textContent = match.source + "; matched terms: " + match.matched_terms.join(", ");
      card.append(heading, text, source, textAction("Copy reference text", () => copyText(match.text)));
      byId("reference-results").append(card);
    }
    say(result.matches.length ? "Found " + result.matches.length + " local reference(s), for wording ideas only." : "No sufficiently related examples in the local library. Try other keywords; no web search is performed.");
  });
});

function showMemes(memes) {
  byId("memes").replaceChildren(...memes.map((meme) => {
    const card = document.createElement("article");
    card.className = "meme";
    const link = document.createElement("a");
    link.href = meme.source_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const image = document.createElement("img");
    image.alt = "";
    image.src = meme.image_url;
    image.loading = "lazy";
    image.addEventListener("error", () => { image.hidden = true; });
    link.append(image, meme.name);
    const button = document.createElement("button");
    button.className = "link";
    button.type = "button";
    button.textContent = "Copy image link";
    button.setAttribute("aria-label", "Copy the image link for " + meme.name);
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(meme.image_url);
        say("Copied the image link for " + meme.name + ".");
      } catch {
        say("The browser blocked copying. Click the meme title to open the source.", true);
      }
    });
    card.append(link, button);
    return card;
  }));
}

function mode() {
  return modes.find((input) => input.checked).value;
}

async function checkConnection() {
  try {
    if (location.protocol === "file:") throw new Error();
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error();
    health = await response.json();
    const { missing, checkpoints, image_api: imageApi, photo_tags: photoTags, people_models: peopleModels, daily_activity: dailyActivity } = health;
    photoWorkflow.configure(photoTags, dailyActivity, peopleModels);
    applyAvailability();
    byId("api-status").textContent = imageApi.configured
      ? "Image API configured · " + imageApi.model + " · " + imageApi.quality
      : "Image API not configured: set OPENAI_API_KEY in the project .env and restart the service.";
    const untrained = Object.entries(checkpoints).filter(([, ready]) => !ready).map(([name]) => name);
    connection.textContent = missing.length ? "Missing model dependencies" : untrained.length ? "Some models are not trained" : "Local service connected";
    connection.dataset.state = missing.length || untrained.length ? "error" : "";
    connection.title = missing.length ? missing.join(", ") : "Untrained models: " + untrained.join(", ");
    if (!missing.length && untrained.length) {
      say("Models without weights: " + untrained.join(", ") + ". Other trained features still work.");
    }
  } catch {
    connection.textContent = "Start the local service";
    connection.dataset.state = "error";
  }
}

post.addEventListener("input", resetForPost);
byId("sample").addEventListener("click", () => {
    post.value = "My cat knocked my coffee off the desk in the middle of a Zoom meeting.";
  resetForPost();
  post.focus();
});
function recommendMemes(refresh = false) {
  if (!requirePost()) return;
  if (refresh && memePost !== post.value.trim()) return;
  // Only template IDs are stored, never post content. Each browser has its own history.
  const exclusions = refresh ? seenMemeIds : recentMemeIds;
  run(refresh ? "Looking for memes not shown in this round…" : "Matching the full meme library; the first run may need to load Qwen…", async () => {
    const response = await request("/api/suggest", { post: post.value, use_sentiment: useSentiment.checked, exclude_ids: exclusions });
    const result = await response.json();
    showMemes(result.memes);
    displayedMemeIds = result.memes.map((meme) => meme.id);
    seenMemeIds = [...new Set([...exclusions, ...displayedMemeIds])];
    recentMemeIds = [...new Set([...recentMemeIds.filter((id) => !displayedMemeIds.includes(id)), ...displayedMemeIds])].slice(-18);
    try { localStorage.setItem("postpalette-recent-memes", JSON.stringify(recentMemeIds)); } catch { /* optional */ }
    memePost = post.value.trim();
    memeTotal = result.catalog.total;
    memeRemaining = result.catalog.remaining;
    const source = { live: "live catalog", cached: "last good cache; live update unavailable", bundled: "bundled catalog; live update unavailable", fallback: "basic fallback catalog" }[result.catalog.mode] || "template catalog";
    byId("meme-info").textContent = "Library: " + memeTotal + " memes · " + source + "."
      + (memeRemaining < 3 || seenMemeIds.length > 117 ? " This round is finished; click \"Recommend memes\" to start a new one." : " Refreshing skips templates already excluded or shown in this round.");
    if (!refresh) {
      caption.value = result.caption;
      if (result.category) category.value = result.category;
      clearImage();
    }
    const emotionResult = result.sentiment;
    const emotionNames = emotionResult && !emotionResult.uncertain
      ? (emotionResult.labels?.length ? emotionResult.labels : [emotionResult.label])
        .map((label) => sentimentLabels[label] || label)
      : [];
    sentiment.textContent = emotionResult?.uncertain
      ? "Emotion model: uncertain (no label passed its validation-selected threshold)."
      : emotionResult
        ? "Emotion model: " + emotionNames.join(" + ")
          + " (top model score " + Math.round(emotionResult.score * 100) + "%)"
        : result.emotion_requested && !result.emotion_used
        ? "Emotion model not used (weights missing); recommended with Qwen only."
        : "Emotion hint was not used for this recommendation.";
    const notices = result.notices || [];
    if (result.degraded && notices.length) {
      say((refresh ? "Switched to 3 memes not shown yet" : "Recommended 3 memes from the expanded library") + " (degraded result): " + notices.join(" "), "warn");
    } else {
      say(refresh ? "Switched to 3 memes not shown yet." : "Recommended 3 memes from the expanded library and picked a doodle category and caption.");
    }
  });
}
byId("analyze").addEventListener("click", () => recommendMemes());
byId("refresh-memes").addEventListener("click", () => recommendMemes(true));

for (const control of [category, seed, color, doodleModel, ...modes]) {
  control.addEventListener(control === seed ? "input" : "change", () => {
    byId("preview").classList.toggle("sticker", mode() === "sticker");
    clearImage();
    say("");
  });
}

doodleModel.addEventListener("change", applyAvailability);
generator.addEventListener("change", () => {
  byId("scene-options").hidden = generator.value !== "scene";
  byId("doodle-options").hidden = generator.value === "scene";
  byId("seed-options").hidden = generator.value === "scene";
  byId("preview").classList.toggle("sticker", generator.value !== "scene" && mode() === "sticker");
  applyAvailability();
  clearImage();
  say("");
});
scenePrompt.addEventListener("input", clearImage);

byId("build-prompt").addEventListener("click", () => {
  if (!post.value.trim()) {
    say("Enter a post first.", true);
    post.focus();
    return;
  }
  run("Building the prompt with the self-trained model; Chinese posts are translated locally first, and the first load may be slow…", async () => {
    const response = await request("/api/prompt", { post: post.value });
    const result = await response.json();
    scenePrompt.value = result.prompt;
    byId("prompt-draft").textContent = result.draft || "The model did not produce a usable draft. Please edit the prompt.";
    byId("prompt-details").hidden = false;
    byId("prompt-info").textContent = "Self-trained model, step " + result.step
      + (result.translated ? " · translated by local Qwen" : "") + ". " + result.warning;
    clearImage();
    say("Prompt ready. Review it, then click \"Generate image\".");
  });
});

byId("generate").addEventListener("click", () => {
  if (generator.value === "scene") {
    const description = scenePrompt.value.trim();
    if (!description) {
      say("Click \"Build prompt from post\" first, or describe the scene yourself.", true);
      scenePrompt.focus();
      return;
    }
    clearImage();
    run("Calling the GPT image API; this usually takes a while. Please do not submit again…", async () => {
      const response = await request("/api/gpt-image", { prompt: description });
      imageUrl = URL.createObjectURL(await response.blob());
      art.src = imageUrl;
      art.hidden = false;
      byId("placeholder").hidden = true;
      download.disabled = false;
      say("Scene image generated · " + response.headers.get("X-Image-Model") + " · 1024×1024.");
    });
    return;
  }
  if (!seed.reportValidity()) return;
  const sticker = mode() === "sticker";
  clearImage();
  run("Generating doodles and picking the candidate with the best category score…", async () => {
    const response = await request("/api/image", {
      category: category.value, color: color.value, mode: mode(), seed: seed.value === "" ? null : seed.valueAsNumber,
      generator: doodleModel.value,
    });
    imageUrl = URL.createObjectURL(await response.blob());
    art.src = imageUrl;
    art.hidden = false;
    byId("placeholder").hidden = true;
    download.disabled = false;
    const score = Math.round(Number(response.headers.get("X-Category-Score")) * 100);
    say((sticker ? "Transparent sticker generated." : "Cover image generated.") + " " + (doodleModelNames[doodleModel.value] || doodleModel.value)
      + ", seed " + response.headers.get("X-Image-Seed") + ", category score " + score + "%.");
  });
});

byId("copy-caption").addEventListener("click", async () => {
  if (!caption.value.trim()) {
    say("Generate or type a caption first.", true);
    return;
  }
  try {
    await navigator.clipboard.writeText(caption.value);
    say("Caption copied.");
  } catch {
    caption.focus();
    caption.select();
    say("Caption selected. Press Ctrl+C or ⌘C to copy.");
  }
});

download.addEventListener("click", () => {
  if (!imageUrl) return;
  const link = document.createElement("a");
  link.download = generator.value === "scene" ? "postpalette-scene.png"
    : mode() === "sticker" ? "postpalette-sticker.png" : "postpalette-cover.png";
  link.href = imageUrl;
  link.click();
});

const importedPost = new URLSearchParams(location.hash.slice(1)).get("post");
if (importedPost) {
  post.value = importedPost.slice(0, 1000);
  history.replaceState(null, "", location.pathname + location.search);
}
resetForPost();
document.addEventListener("DOMContentLoaded", checkConnection);
