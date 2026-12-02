/* One photo workflow: analyze once, review once, then write from confirmed text. */
const photoWorkflow = (() => {
  let catalog = [];
  let photoUrl = null;
  let peopleDraft = "";
  let manualActivities = [];
  const names = { activity: "Activity", objects: "Objects", people: "People" };
  const feedback = (message, error = false) => {
    byId("photo-feedback").textContent = message;
    byId("photo-feedback").dataset.state = error ? "error" : "";
  };
  const selectedLabels = () => [...byId("photo-tags").querySelectorAll("input:checked")].map((input) => input.value);

  function syncReview() {
    const labels = selectedLabels();
    const activity = byId("activity-choice");
    const context = byId("photo-context").value.trim();
    const parts = [];
    if (activity.value) parts.push(activity.selectedOptions[0].textContent);
    if (labels.length) parts.push(labels.length + (labels.length === 1 ? " object" : " objects"));
    if (context) parts.push("notes");
    const valid = parts.length > 0 && labels.length <= 20;
    byId("photo-review-summary").textContent = labels.length > 20 ? "Select at most 20 objects; please remove extra tags."
      : parts.length ? "Will be used for writing: " + parts.join(" · ") : "Choose an activity or objects, or write some notes.";
    byId("photo-write").disabled = appBusy || !valid || !byId("photo-confirm").checked;
    byId("photo-tags-empty").hidden = labels.length > 0;
    byId("use-people").disabled = appBusy || !peopleDraft || byId("photo-context").value.includes(peopleDraft);
  }

  function invalidate() {
    byId("photo-confirm").checked = false;
    byId("photo-drafts").replaceChildren();
    syncReview();
  }

  function filterLabels() {
    const query = byId("photo-filter").value.trim().toLowerCase();
    for (const label of byId("photo-other-tags").querySelectorAll("label")) {
      label.hidden = !label.textContent.toLowerCase().includes(query) && !label.querySelector("input").value.includes(query);
    }
  }

  function positionLabel(label) {
    const input = label.querySelector("input");
    label.hidden = false;
    byId(input.checked ? "photo-selected-tags" : label.dataset.candidate ? "photo-candidate-tags" : "photo-other-tags").append(label);
  }

  function showLabels(labels) {
    byId("photo-selected-tags").replaceChildren();
    byId("photo-other-tags").replaceChildren();
    byId("photo-candidate-tags").replaceChildren();
    const candidates = new Set(labels.filter((tag) => !tag.suggested && Number.isFinite(tag.score)).slice(0, 6).map((tag) => tag.id));
    byId("photo-candidates-note").hidden = !candidates.size;
    for (const tag of labels) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox"; input.value = tag.id; input.checked = Boolean(tag.suggested);
      if (candidates.has(tag.id)) label.dataset.candidate = "true";
      label.append(input, tag.name + (Number.isFinite(tag.score) ? " · " + tag.score.toFixed(2) : ""));
      if (tag.score !== undefined) label.title = "Model score " + Math.round(tag.score * 100) + ", not a probability of being correct";
      positionLabel(label);
    }
    filterLabels(); syncReview();
  }

  function activityNote(result) {
    byId("activity-choice").value = result?.accepted ? result.suggestion : "";
    byId("activity-note").textContent = result?.accepted
      ? "Activity candidate filled in. Please check or change it."
      : "Activity is uncertain. Choose one manually or describe it in the notes.";
    if (manualActivities.length && !result?.accepted) {
      byId("activity-note").textContent += " " + manualActivities.join(", ") + " must currently be chosen manually.";
    }
    byId("activity-details").textContent = result
      ? result.candidates.map((c) => c.name + " " + Math.round(c.score * 100)).join(", ") + ". Scores are not probabilities of being correct."
      : "Activity analysis is unavailable.";
  }

  function showPeople(result) {
    peopleDraft = "";
    byId("people-results").replaceChildren();
    byId("people-overlay").hidden = true;
    byId("use-people").hidden = true;
    byId("people-status").textContent = result
      ? result.summary + " People candidates are not used for writing by default; review them before adding."
      : "People analysis is unavailable. You can write the number of people or actions in the notes.";
    if (!result) return;
    const lines = [result.summary];
    const image = byId("photo-preview");
    for (const person of result.people) {
      const clues = [];
      if (person.pose_hint) clues.push(person.pose_hint);
      if (person.expression && !person.expression.uncertain) clues.push("visible expression candidate: " + person.expression.candidates[0].name);
      const text = "Person " + person.number + ": " + (clues.length ? clues.join("; ") : "no reliable pose or expression clues");
      const paragraph = document.createElement("p"); paragraph.textContent = text;
      byId("people-results").append(paragraph);
      if (clues.length) lines.push(text);
      if (person.expression) {
        const candidates = document.createElement("p"); candidates.className = "hint";
        candidates.textContent = "Expression candidates: " + person.expression.candidates.map((c) => c.name + " " + Math.round(c.score*100)).join(", ")
          + (person.expression.uncertain ? " (uncertain; not added to the person description)" : " (still needs checking)");
        byId("people-results").append(candidates);
      }
      if (person.expression_region && image.complete && image.naturalWidth) {
        const face = document.createElement("canvas"); face.width = 80; face.height = 80;
        face.setAttribute("aria-label", "Estimated face region; ignore the expression candidates if the crop is wrong");
        const [x1,y1,x2,y2] = person.expression_region;
        face.getContext("2d").drawImage(image,x1*image.naturalWidth,y1*image.naturalHeight,(x2-x1)*image.naturalWidth,(y2-y1)*image.naturalHeight,0,0,80,80);
        byId("people-results").append(face);
      }
    }
    if (result.count_estimate > 0) {
      peopleDraft = lines.join("\n");
      byId("use-people").hidden = false;
    }
    if (image.complete && image.naturalWidth) {
      const canvas = byId("people-overlay");
      const scale = Math.min(640 / image.naturalWidth, 640 / image.naturalHeight);
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const context = canvas.getContext("2d"); context.drawImage(image,0,0,canvas.width,canvas.height);
      context.strokeStyle = "#5936b8"; context.fillStyle = "#5936b8"; context.lineWidth = 3; context.font = "20px sans-serif";
      for (const person of result.people) {
        const [x1,y1,x2,y2] = person.box;
        context.strokeRect(x1*canvas.width,y1*canvas.height,(x2-x1)*canvas.width,(y2-y1)*canvas.height);
        context.fillText(String(person.number),x1*canvas.width+3,Math.max(22,y1*canvas.height+20));
      }
      canvas.hidden = false;
    }
  }

  async function runPhoto(message, action) {
    feedback(message);
    await run(message, async () => {
      try { await action(); }
      catch (error) { feedback(error.message, true); throw error; }
    });
  }

  byId("photo-tags").addEventListener("change", (event) => {
    if (!event.target.matches('input[type="checkbox"]')) return;
    positionLabel(event.target.closest("label")); filterLabels(); invalidate();
  });
  byId("photo-filter").addEventListener("input", filterLabels);
  byId("activity-choice").addEventListener("change", invalidate);
  byId("photo-context").addEventListener("input", invalidate);
  byId("photo-style").addEventListener("change", () => { byId("photo-drafts").replaceChildren(); syncReview(); });
  byId("photo-confirm").addEventListener("change", syncReview);

  byId("photo-file").addEventListener("change", () => {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoUrl = null;
    byId("photo-preview").removeAttribute("src"); byId("photo-preview").hidden = true;
    byId("photo-context").value = ""; byId("activity-choice").value = ""; byId("photo-filter").value = "";
    byId("photo-more-tags").open = false; byId("photo-analysis-details").open = false;
    byId("photo-analyze").textContent = "Analyze photo";
    showLabels(catalog); showPeople(null); activityNote(null);
    byId("photo-analysis-status").replaceChildren(); invalidate();
    const file = byId("photo-file").files[0];
    if (!file) { feedback("Add a photo, or write the clues manually."); return; }
    if (!["image/jpeg","image/png","image/webp"].includes(file.type) || file.size > 8*1024*1024) {
      byId("photo-file").value = ""; feedback("Choose a JPEG, PNG or WebP photo of at most 8 MB.", true); return;
    }
    photoUrl = URL.createObjectURL(file); byId("photo-preview").src = photoUrl; byId("photo-preview").hidden = false;
    feedback("Photo added. Click \"Analyze photo\" to extract clues.");
  });

  byId("photo-analyze").addEventListener("click", () => {
    const file = byId("photo-file").files[0];
    if (!file) { feedback("Add a photo first.", true); return; }
    const previousActivity = byId("activity-choice").value;
    const previousLabels = new Set(selectedLabels());
    invalidate();
    runPhoto("Analyzing activity, objects and people locally…", async () => {
      const response = await request("/api/photo-analyze",file); const result = await response.json();
      activityNote(result.activity);
      if (!result.activity && previousActivity) {
        byId("activity-choice").value = previousActivity;
        byId("activity-note").textContent = "Activity analysis is unavailable; your manually chosen activity was kept. Please check it.";
      }
      showLabels(result.objects?.predictions || catalog.map((tag) => ({...tag,suggested:previousLabels.has(tag.id)})));
      showPeople(result.people);
      byId("photo-analysis-status").replaceChildren();
      for (const key of Object.keys(names)) {
        const item = document.createElement("li"); const error = result.errors.find((e) => e.module === key);
        item.textContent = names[key] + ": " + (error ? error.message : "analysis complete; results need checking");
        byId("photo-analysis-status").append(item);
      }
      byId("photo-analyze").textContent = "Analyze photo again"; invalidate();
      const completed = Object.keys(names).filter((key) => result[key]).length;
      const message = completed === 3 ? "Analysis complete. Review the clues below and confirm them once."
        : completed ? "Available clues kept; some analyses are unavailable. See the details for reasons, or add clues manually."
        : "Automatic analysis is unavailable. Add clues manually to write a post.";
      const detail = message + (result.objects && !result.objects.predictions.some((tag) => tag.suggested)
        ? " No objects passed the automatic suggestion rule. Possible matches below need your confirmation." : "");
      feedback(detail, !completed); say(detail, !completed);
    });
  });

  byId("use-people").addEventListener("click", () => {
    if (!peopleDraft || appBusy) return;
    const value = [byId("photo-context").value.trim(),peopleDraft].filter(Boolean).join("\n");
    if (value.length > 500) { feedback("Adding the people description would exceed 500 characters. Shorten the notes first.", true); return; }
    byId("photo-context").value = value; invalidate();
    feedback("People candidates added to the notes. Review and edit them, then confirm.");
  });

  byId("photo-write").addEventListener("click", () => {
    if (!byId("photo-confirm").checked) { feedback("Review and confirm the writing clues first.", true); return; }
    const labels = selectedLabels(); const activity = byId("activity-choice").value || null; const context = byId("photo-context").value.trim();
    if ((!labels.length && !activity && !context) || labels.length > 20) { feedback("Provide at least one clue, and select at most 20 objects.", true); return; }
    runPhoto("Writing three drafts from the confirmed clues; the first load may be slow…", async () => {
      const response = await request("/api/photo-post", {labels,activity,context,style:byId("photo-style").value,confirmed:true,activity_confirmed:Boolean(activity)});
      showVersions(await response.json(),"photo-drafts");
      feedback("Three drafts ready. Edit or copy them, or use one to continue with memes and images.");
      byId("photo-drafts").scrollIntoView({behavior:"smooth",block:"start"});
    });
  });

  syncReview();
  return {syncReview, configure(photoTags, dailyActivity) {
    catalog = photoTags.labels; manualActivities = (dailyActivity?.manual_only || []).map((tag) => tag.name);
    if (!byId("photo-tags").querySelector('input[type="checkbox"]')) showLabels(catalog);
    byId("photo-model-status").textContent = "Activity, objects and people are analyzed in one pass; review the clues once before writing. Photos are processed only on this computer.";
  }};
})();
