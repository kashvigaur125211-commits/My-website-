(() => {
  "use strict";

  const state = {
    allCases: [],
    datasets: [],
    activeOrgan: "Brain",
    searchQuery: "",
    currentCase: null,
    currentSlice: 0,
    numSlices: 1,
    sliceMeta: null,
    selectedLabelId: null,
    walkthroughIdx: -1,
    manualAnnotations: [],
    chatHistory: [],
    lastFailedQuestion: null,

    // Viewer transform & display
    zoom: 1,
    fitZoom: 1,
    panX: 0,
    panY: 0,
    rotation: 0,
    brightness: 100,
    contrast: 100,
    showMask: true,
    maskOpacity: 0.62,
    panMode: false,
    manualMode: false,

    // Drag tracking
    isDragging: false,
    dragStartX: 0,
    dragStartY: 0,
    dragOrigPanX: 0,
    dragOrigPanY: 0,

    // Pending upload & annotation
    pendingFile: null,
    pendingAnnotCoords: null,

    // Cached BrainWeb pixel label array for instant hover/click
    labelmapWidth: 0,
    labelmapHeight: 0,
    labelmapPixels: null,
    imageWidth: 0,
    imageHeight: 0,

    // Request guard
    sliceReqToken: 0,
    sliceMetaTimer: null,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const scanCanvas = $("scan-canvas");
  const scanCtx = scanCanvas.getContext("2d");
  const maskCanvas = $("mask-canvas");
  const maskCtx = maskCanvas.getContext("2d");
  const annotCanvas = $("annot-canvas");
  const annotCtx = annotCanvas.getContext("2d");
  const canvasWrapper = $("canvas-wrapper");
  const viewerStage = $("viewer-stage");
  const hoverTip = $("viewer-hover-tip");

  const labelOffscreen = document.createElement("canvas");
  const labelOffCtx = labelOffscreen.getContext("2d", { willReadFrequently: true });

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, isCoral = false) {
    const c = $("toast-container");
    const t = document.createElement("div");
    t.className = "toast" + (isCoral ? " is-coral" : "");
    t.textContent = msg;
    c.appendChild(t);
    setTimeout(() => t.remove(), 3400);
  }

  function formatMarkdownSafe(text) {
    const safe = escapeHtml(text);
    const lines = safe.split(/\r?\n/);
    let out = "";
    let inList = false;
    for (let raw of lines) {
      let line = raw.trim();
      line = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      line = line.replace(/`([^`]+)`/g, "<code>$1</code>");
      if (/^[-*•]\s+/.test(line)) {
        if (!inList) { out += "<ul>"; inList = true; }
        out += `<li>${line.replace(/^[-*•]\s+/, "")}</li>`;
      } else {
        if (inList) { out += "</ul>"; inList = false; }
        if (/^#{1,4}\s+/.test(line)) {
          out += `<p><strong>${line.replace(/^#{1,4}\s+/, "")}</strong></p>`;
        } else if (line.length > 0) {
          out += `<p>${line}</p>`;
        }
      }
    }
    if (inList) out += "</ul>";
    return out || `<p>${safe}</p>`;
  }

  // ---- Transform & Filter Rendering ----
  function applyViewerTransform() {
    canvasWrapper.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom}) rotate(${state.rotation}deg)`;
    scanCanvas.style.filter = `brightness(${state.brightness}%) contrast(${state.contrast}%)`;
    maskCanvas.style.opacity = state.showMask ? String(state.maskOpacity) : "0";
    const pct = Math.round((state.zoom / Math.max(0.01, state.fitZoom)) * 100);
    $("zoom-readout").textContent = `${pct}%`;
    const rotEl = $("rotation-readout");
    if (state.rotation % 360 !== 0) {
      rotEl.textContent = `${state.rotation % 360}°`;
      rotEl.classList.remove("is-hidden");
    } else {
      rotEl.classList.add("is-hidden");
    }
    viewerStage.classList.toggle("is-panning", state.panMode);
    $("tb-pan").classList.toggle("is-active", state.panMode);
    $("tb-manual-mark").classList.toggle("is-active", state.manualMode);
    $("tb-toggle-mask").classList.toggle("is-active", state.showMask);
  }

  function fitToViewport() {
    if (!state.imageWidth || !state.imageHeight) return;
    const sw = Math.max(100, viewerStage.clientWidth - 28);
    const sh = Math.max(100, viewerStage.clientHeight - 28);
    const rotated = (state.rotation % 180) !== 0;
    const iw = rotated ? state.imageHeight : state.imageWidth;
    const ih = rotated ? state.imageWidth : state.imageHeight;
    state.fitZoom = Math.min(sw / iw, sh / ih, 3.2);
    state.zoom = state.fitZoom;
    state.panX = 0;
    state.panY = 0;
    applyViewerTransform();
  }

  function resetViewer() {
    state.rotation = 0;
    state.brightness = 100;
    state.contrast = 100;
    $("tb-brightness").value = "100";
    $("tb-contrast").value = "100";
    fitToViewport();
  }

  // ---- Library & Filtering ----
  function getFilteredCases() {
    const q = state.searchQuery.toLowerCase();
    return state.allCases.filter((c) => {
      if (state.activeOrgan === "My Uploads") {
        if (!c.is_user_upload) return false;
      } else if (state.activeOrgan !== "All" && c.organ !== state.activeOrgan) {
        return false;
      }
      if (q) {
        const hay = `${c.title} ${c.modality} ${c.organ} ${c.badge || ""} ${c.filename || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderCaseList() {
    const list = $("case-list");
    const items = getFilteredCases();
    $("case-count-pill").textContent = String(items.length);

    if (!items.length) {
      list.innerHTML = `<div class="empty-state">${
        state.activeOrgan === "My Uploads"
          ? "No uploaded scans yet. Drop a PNG, JPG, or TIFF above."
          : "No matching cases in this organ filter."
      }</div>`;
      return;
    }

    list.innerHTML = "";
    for (const c of items) {
      const btn = document.createElement("div");
      btn.className = "case-item" + (state.currentCase && state.currentCase.id === c.id ? " is-active" : "");
      btn.setAttribute("role", "listitem");
      const tagClass = c.has_mask ? (c.dataset_key === "brainweb" ? "tag-coral" : "tag-green") : "";
      const delBtn = c.is_user_upload
        ? `<button type="button" class="case-del-btn" data-del="${escapeHtml(c.id)}" title="Delete uploaded case">×</button>`
        : "";
      btn.innerHTML = `
        <div class="case-item-title">${escapeHtml(c.title)}</div>
        <div class="case-item-meta">
          <span class="case-item-tag ${tagClass}">${escapeHtml(c.badge || c.modality)}</span>
          ${delBtn}
        </div>
      `;
      btn.addEventListener("click", (e) => {
        if (e.target.closest("[data-del]")) return;
        loadCase(c.id);
        $("left-panel").classList.remove("is-open");
      });
      const del = btn.querySelector("[data-del]");
      if (del) {
        del.addEventListener("click", (e) => {
          e.stopPropagation();
          deleteUploadCase(c.id);
        });
      }
      list.appendChild(btn);
    }
  }

  async function deleteUploadCase(caseId) {
    if (!confirm("Delete this private uploaded scan, its manual notes, and chat history?")) return;
    try {
      const resp = await fetch(`/api/cases/${encodeURIComponent(caseId)}`, { method: "DELETE" });
      if (!resp.ok) {
        showToast("Could not delete case.", true);
        return;
      }
      state.allCases = state.allCases.filter((c) => c.id !== caseId);
      showToast("Private upload deleted.");
      if (state.currentCase && state.currentCase.id === caseId) {
        state.currentCase = null;
        if (state.allCases.length) await loadCase(state.allCases[0].id);
      }
      renderCaseList();
    } catch (_err) {
      showToast("Network error deleting upload.", true);
    }
  }

  async function loadCatalog(selectCaseId = null) {
    try {
      const resp = await fetch("/api/cases");
      if (resp.status === 401) {
        window.location.href = "/auth";
        return;
      }
      const data = await resp.json();
      state.allCases = data.cases || [];
      state.datasets = data.datasets || [];
      renderCaseList();

      const targetId =
        selectCaseId ||
        (state.allCases.find((c) => c.id === "brainweb:t2_msles2") || {}).id ||
        (state.allCases[0] || {}).id;
      if (targetId) await loadCase(targetId);
    } catch (_err) {
      showToast("Failed to load dataset catalog.", true);
    }
  }

  // ---- Case Loading ----
  async function loadCase(caseId) {
    $("viewer-loading").classList.remove("is-hidden");
    hideStructureCard();
    clearBitError();

    try {
      const resp = await fetch(`/api/cases/${encodeURIComponent(caseId)}`);
      if (resp.status === 401) { window.location.href = "/auth"; return; }
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.error || "Unable to open case.", true);
        return;
      }

      state.currentCase = data.case;
      state.sliceMeta = data.slice;
      state.currentSlice = Number(data.slice.slice_index || 0);
      state.numSlices = Number(data.case.num_slices || 1);
      state.manualAnnotations = data.manual_annotations || [];
      state.chatHistory = data.chat_history || [];
      state.selectedLabelId = null;
      state.walkthroughIdx = -1;
      state.rotation = 0;
      state.labelmapPixels = null;

      updateCaseUI();
      renderCaseList();
      renderChatHistory();
      await loadSliceAssets(state.currentSlice, true);
    } catch (_err) {
      showToast("Network error while opening scan.", true);
    } finally {
      $("viewer-loading").classList.add("is-hidden");
    }
  }

  function updateCaseUI() {
    const c = state.currentCase;
    if (!c) return;

    $("header-case-title").textContent = c.title;
    $("header-case-badge").textContent = c.badge || c.organ;
    $("meta-filename").textContent = c.filename || "—";
    $("meta-modality").textContent = c.modality || "—";
    $("meta-dimensions").textContent = c.dimensions || "—";
    $("meta-source").textContent = c.dataset_key || "—";

    const pb = $("privacy-badge");
    const bitPriv = $("bit-privacy-note");
    if (c.external_ai_permitted) {
      pb.className = "pill-badge badge-green";
      pb.textContent = "Synthetic · AI Vision OK";
      bitPriv.className = "bit-privacy-tag";
      bitPriv.textContent = "Approved synthetic image attached to Gemma 4";
    } else {
      pb.className = "pill-badge badge-warn";
      pb.textContent = "Local Only · Metadata to BIT";
      bitPriv.className = "bit-privacy-tag is-local";
      bitPriv.textContent = "Image stays local · reference metadata sent";
    }

    $("concept-classification").textContent = c.classification || "Reference classification unavailable.";
    $("concept-segmentation").textContent = c.segmentation_status || "Verified pixel labels unavailable.";

    // Slice slider setup
    const slider = $("tb-slice-slider");
    slider.min = "0";
    slider.max = String(Math.max(0, state.numSlices - 1));
    slider.value = String(state.currentSlice);
    slider.disabled = state.numSlices <= 1;
    $("tb-slice-label").textContent = `${state.currentSlice + 1} / ${state.numSlices}`;

    const pill = $("slice-indicator-pill");
    if (state.numSlices > 1) {
      pill.textContent = `${c.is_sequence ? "Frame" : "Slice"} ${state.currentSlice + 1} / ${state.numSlices}`;
      pill.classList.remove("is-hidden");
    } else {
      pill.classList.add("is-hidden");
    }

    const msBtn = $("btn-jump-ms");
    if (c.dataset_key === "brainweb" && c.ms_lesion_slices && c.ms_lesion_slices.length) {
      msBtn.classList.remove("is-hidden");
    } else {
      msBtn.classList.add("is-hidden");
    }

    // Walkthrough / Mask visibility
    const hasWalkthrough = (c.label_catalog && c.label_catalog.length > 0) || Boolean(c.reference_card);
    $("btn-start-walkthrough").disabled = !hasWalkthrough;
    $("wt-prev").disabled = !(c.label_catalog && c.label_catalog.length > 1);
    $("wt-next").disabled = !(c.label_catalog && c.label_catalog.length > 1);
    $("wt-step").textContent = c.label_catalog ? `${c.label_catalog.length} labels` : (c.has_mask ? "Mask" : "Unlabelled");

    // BIT context thumbnail title
    $("bit-thumb-title").textContent = c.short_title || c.title;
    $("bit-thumb-slice").textContent = state.numSlices > 1
      ? `${c.is_sequence ? "Frame" : "Slice"} ${state.currentSlice + 1} of ${state.numSlices}`
      : c.modality;

    // Show manual annotation box for unlabelled cases or when notes exist
    renderManualAnnotations();
    renderLabelChips();
  }

  function renderLabelChips() {
    const c = state.currentCase;
    const container = $("label-chips");
    const hint = $("walkthrough-hint");
    container.innerHTML = "";

    if (!c) return;

    if (c.dataset_key === "brainweb" && state.sliceMeta && state.sliceMeta.present_labels) {
      hint.textContent = "Click any structure on the MRI slice or pick a verified BrainWeb tissue label below.";
      const labels = state.sliceMeta.present_labels;
      if (!labels.length) {
        container.innerHTML = `<span class="sub-hint">Only background is visible on this slice.</span>`;
        return;
      }
      for (const lbl of labels) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "label-chip" + (state.selectedLabelId === lbl.id ? " is-selected" : "");
        chip.innerHTML = `
          <span class="label-swatch" style="background:${escapeHtml(lbl.hex)}"></span>
          <span>${escapeHtml(lbl.short_name || lbl.name)}</span>
          <small>${Number(lbl.pixel_count).toLocaleString()} px</small>
        `;
        chip.addEventListener("click", () => selectBrainWebLabel(lbl.id, false));
        container.appendChild(chip);
      }
      return;
    }

    if (c.reference_card) {
      hint.textContent = c.has_mask
        ? "Verified reference mask overlay active. Click the card button below to inspect educational details."
        : "No pixel mask available for this dataset class. Image-level reference note shown below.";
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "label-chip is-selected";
      chip.innerHTML = `
        <span class="label-swatch" style="background:#E76F67"></span>
        <span>${escapeHtml(c.reference_card.structure)}</span>
      `;
      chip.addEventListener("click", () => showReferenceCardFromObject(c.reference_card, c));
      container.appendChild(chip);
      return;
    }

    hint.textContent = "Verified pixel labels are unavailable for this image. You can explore freely and add private manual marks.";
    container.innerHTML = `<span class="pill-badge badge-outline">Unlabelled image · Manual marking enabled</span>`;
  }

  function showStructureCard(lbl) {
    const c = state.currentCase;
    if (!lbl || !c) return;
    $("ic-badge").textContent = `Verified BrainWeb Label ${lbl.id}`;
    $("ic-title").textContent = lbl.name;
    $("ic-location").textContent = lbl.location || "—";
    $("ic-function").textContent = lbl.function || "—";
    $("ic-modality").textContent = `${c.modality} · Axial slice ${state.currentSlice + 1}/${state.numSlices}`;
    const px = lbl.pixel_count != null ? `${Number(lbl.pixel_count).toLocaleString()} px on this slice` : "";
    const vx = lbl.total_voxels != null ? ` (${Number(lbl.total_voxels).toLocaleString()} total voxels)` : "";
    $("ic-features").textContent = `${lbl.features || ""}${px ? " — " + px + vx : ""}`;
    $("ic-conditions").textContent = lbl.conditions || "—";
    $("structure-info-card").classList.remove("is-hidden");
  }

  function showReferenceCardFromObject(rc, c) {
    $("ic-badge").textContent = c.has_mask ? "Verified Reference Mask" : "Reference Class (No Mask)";
    $("ic-title").textContent = rc.structure || c.title;
    $("ic-location").textContent = rc.location || c.organ;
    $("ic-function").textContent = rc.function || "—";
    $("ic-modality").textContent = `${c.modality} · ${c.dimensions}`;
    let maskExtra = "";
    if (c.mask_stats && c.mask_stats.pixel_count != null) {
      maskExtra = ` (Verified mask area: ${Number(c.mask_stats.pixel_count).toLocaleString()} px)`;
    }
    $("ic-features").textContent = (rc.features || "") + maskExtra;
    $("ic-conditions").textContent = rc.conditions || "—";
    $("structure-info-card").classList.remove("is-hidden");
  }

  function hideStructureCard() {
    $("structure-info-card").classList.add("is-hidden");
  }

  // ---- Load Scan, Mask, Labelmap ----
  function loadImageElement(url) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error(`Image load failed: ${url}`));
      im.src = url;
    });
  }

  async function loadSliceAssets(sliceIdx, shouldFit = false) {
    const c = state.currentCase;
    if (!c) return;
    const token = ++state.sliceReqToken;
    const cidEnc = encodeURIComponent(c.id);
    const imgUrl = `/api/cases/${cidEnc}/image?slice=${sliceIdx}`;

    try {
      const imgEl = await loadImageElement(imgUrl);
      if (token !== state.sliceReqToken) return;

      state.imageWidth = imgEl.naturalWidth;
      state.imageHeight = imgEl.naturalHeight;
      scanCanvas.width = state.imageWidth;
      scanCanvas.height = state.imageHeight;
      maskCanvas.width = state.imageWidth;
      maskCanvas.height = state.imageHeight;
      annotCanvas.width = state.imageWidth;
      annotCanvas.height = state.imageHeight;
      scanCtx.clearRect(0, 0, state.imageWidth, state.imageHeight);
      scanCtx.drawImage(imgEl, 0, 0);

      // Keep BIT thumbnail synced directly to current scan/slice
      $("bit-thumb").src = imgUrl;

      // Also refresh dimensions display for lazy-sized images (e.g. Kvasir v2)
      if (!c.width || c.dimensions.includes("loaded on demand")) {
        $("meta-dimensions").textContent = `${state.imageWidth} × ${state.imageHeight} px`;
      }

      if (shouldFit) fitToViewport();
      else applyViewerTransform();

      drawManualAnnotations();

      // Load verified mask overlay if present
      if (c.has_mask) {
        const hlParam = state.selectedLabelId !== null ? `&highlight=${state.selectedLabelId}` : "";
        const maskUrl = `/api/cases/${cidEnc}/mask?slice=${sliceIdx}${hlParam}`;
        try {
          const mEl = await loadImageElement(maskUrl);
          if (token !== state.sliceReqToken) return;
          maskCtx.clearRect(0, 0, state.imageWidth, state.imageHeight);
          maskCtx.drawImage(mEl, 0, 0);
        } catch (_e) {
          maskCtx.clearRect(0, 0, state.imageWidth, state.imageHeight);
        }
      } else {
        maskCtx.clearRect(0, 0, state.imageWidth, state.imageHeight);
      }

      // Load raw labelmap for zero-latency BrainWeb hover/click hit-testing
      if (c.dataset_key === "brainweb") {
        const lmUrl = `/api/cases/${cidEnc}/labelmap?slice=${sliceIdx}`;
        loadImageElement(lmUrl).then((lmEl) => {
          if (token !== state.sliceReqToken) return;
          labelOffscreen.width = lmEl.naturalWidth;
          labelOffscreen.height = lmEl.naturalHeight;
          labelOffCtx.clearRect(0, 0, lmEl.naturalWidth, lmEl.naturalHeight);
          labelOffCtx.drawImage(lmEl, 0, 0);
          state.labelmapWidth = lmEl.naturalWidth;
          state.labelmapHeight = lmEl.naturalHeight;
          state.labelmapPixels = labelOffCtx.getImageData(0, 0, lmEl.naturalWidth, lmEl.naturalHeight).data;
        }).catch(() => {
          state.labelmapPixels = null;
        });
      }
    } catch (_err) {
      if (token === state.sliceReqToken) showToast("Could not render scan slice.", true);
    }
  }

  function changeSlice(newIdx) {
    const c = state.currentCase;
    if (!c || state.numSlices <= 1) return;
    const clamped = Math.max(0, Math.min(state.numSlices - 1, Number(newIdx)));
    if (clamped === state.currentSlice) return;
    state.currentSlice = clamped;
    $("tb-slice-slider").value = String(clamped);
    $("tb-slice-label").textContent = `${clamped + 1} / ${state.numSlices}`;
    $("slice-indicator-pill").textContent = `${c.is_sequence ? "Frame" : "Slice"} ${clamped + 1} / ${state.numSlices}`;
    $("bit-thumb-slice").textContent = `${c.is_sequence ? "Frame" : "Slice"} ${clamped + 1} of ${state.numSlices}`;

    loadSliceAssets(clamped, false);

    clearTimeout(state.sliceMetaTimer);
    state.sliceMetaTimer = setTimeout(async () => {
      try {
        const resp = await fetch(`/api/cases/${encodeURIComponent(c.id)}/slice?index=${clamped}`);
        if (!resp.ok) return;
        state.sliceMeta = await resp.json();
        renderLabelChips();
        if (state.selectedLabelId !== null && c.dataset_key === "brainweb") {
          const found = (state.sliceMeta.present_labels || []).find((x) => x.id === state.selectedLabelId);
          if (found) showStructureCard(found);
        }
      } catch (_e) { /* keep silent during scrubbing */ }
    }, 80);
  }

  async function selectBrainWebLabel(labelId, jumpToBestSlice = false) {
    const c = state.currentCase;
    if (!c || c.dataset_key !== "brainweb") return;
    state.selectedLabelId = labelId;
    state.showMask = true;

    const catEntry = (c.label_catalog || []).find((x) => x.id === labelId);
    if (jumpToBestSlice && catEntry && catEntry.best_slice !== state.currentSlice) {
      state.currentSlice = catEntry.best_slice;
      $("tb-slice-slider").value = String(state.currentSlice);
      $("tb-slice-label").textContent = `${state.currentSlice + 1} / ${state.numSlices}`;
      $("slice-indicator-pill").textContent = `Slice ${state.currentSlice + 1} / ${state.numSlices}`;
      $("bit-thumb-slice").textContent = `Slice ${state.currentSlice + 1} of ${state.numSlices}`;
      try {
        const resp = await fetch(`/api/cases/${encodeURIComponent(c.id)}/slice?index=${state.currentSlice}`);
        if (resp.ok) state.sliceMeta = await resp.json();
      } catch (_e) {}
    }

    await loadSliceAssets(state.currentSlice, false);
    renderLabelChips();
    applyViewerTransform();

    const present = state.sliceMeta && state.sliceMeta.present_labels
      ? state.sliceMeta.present_labels.find((x) => x.id === labelId)
      : null;
    if (present) showStructureCard(present);
    else if (catEntry) showStructureCard({ ...catEntry, pixel_count: 0, total_voxels: catEntry.voxel_count });

    if (c.label_catalog) {
      const idx = c.label_catalog.findIndex((x) => x.id === labelId);
      if (idx >= 0) {
        state.walkthroughIdx = idx;
        $("wt-step").textContent = `${idx + 1} / ${c.label_catalog.length}`;
      }
    }
  }

  function startOrganWalkthrough() {
    const c = state.currentCase;
    if (!c) return;
    state.showMask = true;
    applyViewerTransform();
    if (c.dataset_key === "brainweb" && c.label_catalog && c.label_catalog.length) {
      state.walkthroughIdx = 0;
      const first = c.label_catalog[0];
      selectBrainWebLabel(first.id, true);
      showToast(`Walkthrough started: ${first.name}`);
      return;
    }
    if (c.reference_card) {
      showReferenceCardFromObject(c.reference_card, c);
      showToast(`Inspecting: ${c.reference_card.structure}`);
    }
  }

  function stepWalkthrough(delta) {
    const c = state.currentCase;
    if (!c || !c.label_catalog || !c.label_catalog.length) return;
    const len = c.label_catalog.length;
    state.walkthroughIdx = state.walkthroughIdx < 0 ? 0 : (state.walkthroughIdx + delta + len) % len;
    selectBrainWebLabel(c.label_catalog[state.walkthroughIdx].id, true);
  }

  // ---- Coordinate Mapping for Hover / Click / Manual Marks ----
  function clientToImageCoords(clientX, clientY) {
    const rect = scanCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    if (nx < 0 || ny < 0 || nx > 1 || ny > 1) return null;
    return {
      x: Math.floor(nx * state.imageWidth),
      y: Math.floor(ny * state.imageHeight),
      nx,
      ny,
    };
  }

  function drawManualAnnotations() {
    annotCtx.clearRect(0, 0, annotCanvas.width, annotCanvas.height);
    const items = state.manualAnnotations.filter((a) => Number(a.slice_index) === Number(state.currentSlice));
    for (const a of items) {
      const cx = (a.coords.nx ?? 0.5) * annotCanvas.width;
      const cy = (a.coords.ny ?? 0.5) * annotCanvas.height;
      annotCtx.save();
      annotCtx.fillStyle = a.color || "#E76F67";
      annotCtx.strokeStyle = "#FFFFFF";
      annotCtx.lineWidth = Math.max(1.5, annotCanvas.width / 180);
      annotCtx.beginPath();
      annotCtx.arc(cx, cy, Math.max(4.5, annotCanvas.width / 70), 0, Math.PI * 2);
      annotCtx.fill();
      annotCtx.stroke();
      annotCtx.restore();
    }
  }

  function renderManualAnnotations() {
    const sec = $("manual-section");
    const list = $("manual-list");
    const c = state.currentCase;
    if (!c) return;
    const show = !c.has_mask || state.manualAnnotations.length > 0;
    sec.classList.toggle("is-hidden", !show);
    if (!show) return;

    if (!state.manualAnnotations.length) {
      list.innerHTML = `<div class="sub-hint">No manual notes added yet.</div>`;
      return;
    }
    list.innerHTML = "";
    for (const a of state.manualAnnotations) {
      const row = document.createElement("div");
      row.className = "manual-item";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(a.label)}</strong>
          <span> · Slice ${Number(a.slice_index) + 1}${a.note ? " — " + escapeHtml(a.note) : ""}</span>
        </div>
        <button type="button" class="case-del-btn" data-del-ann="${a.id}" title="Remove mark">×</button>
      `;
      row.querySelector("[data-del-ann]").addEventListener("click", async () => {
        const resp = await fetch(`/api/annotations/${a.id}`, { method: "DELETE" });
        if (resp.ok) {
          state.manualAnnotations = state.manualAnnotations.filter((x) => x.id !== a.id);
          drawManualAnnotations();
          renderManualAnnotations();
        }
      });
      list.appendChild(row);
    }
  }

  // ---- Viewer Pointer & Wheel Interactions ----
  viewerStage.addEventListener("mousedown", (e) => {
    if (e.target.closest(".viewer-overlay-tl") || e.target.closest(".viewer-overlay-tr")) return;
    if (state.panMode || e.button === 1) {
      state.isDragging = true;
      state.dragStartX = e.clientX;
      state.dragStartY = e.clientY;
      state.dragOrigPanX = state.panX;
      state.dragOrigPanY = state.panY;
      e.preventDefault();
      return;
    }
    if (state.manualMode) {
      const pt = clientToImageCoords(e.clientX, e.clientY);
      if (!pt) return;
      state.pendingAnnotCoords = { nx: pt.nx, ny: pt.ny, x: pt.x, y: pt.y };
      $("annot-label").value = "";
      $("annot-note").value = "";
      $("annot-modal").classList.remove("is-hidden");
      $("annot-label").focus();
      return;
    }
    // Click on verified BrainWeb anatomy region
    if (state.currentCase && state.currentCase.dataset_key === "brainweb") {
      const pt = clientToImageCoords(e.clientX, e.clientY);
      if (!pt) return;
      let lid = 0;
      if (state.labelmapPixels && pt.x >= 0 && pt.y >= 0 && pt.x < state.labelmapWidth && pt.y < state.labelmapHeight) {
        const idx = (pt.y * state.labelmapWidth + pt.x) * 4;
        lid = state.labelmapPixels[idx];
      }
      if (lid > 0) {
        selectBrainWebLabel(lid, false);
      } else {
        // Double-check server hit-test just in case labelmap is still decoding
        fetch(`/api/cases/${encodeURIComponent(state.currentCase.id)}/hittest?slice=${state.currentSlice}&x=${pt.x}&y=${pt.y}`)
          .then((r) => r.json())
          .then((hit) => { if (hit.label_id > 0) selectBrainWebLabel(hit.label_id, false); })
          .catch(() => {});
      }
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (state.isDragging) {
      state.panX = state.dragOrigPanX + (e.clientX - state.dragStartX);
      state.panY = state.dragOrigPanY + (e.clientY - state.dragStartY);
      applyViewerTransform();
      return;
    }
  });

  window.addEventListener("mouseup", () => {
    state.isDragging = false;
  });

  viewerStage.addEventListener("mousemove", (e) => {
    if (state.isDragging || !state.currentCase || state.currentCase.dataset_key !== "brainweb" || !state.labelmapPixels) {
      hoverTip.classList.add("is-hidden");
      return;
    }
    const pt = clientToImageCoords(e.clientX, e.clientY);
    if (!pt || pt.x < 0 || pt.y < 0 || pt.x >= state.labelmapWidth || pt.y >= state.labelmapHeight) {
      hoverTip.classList.add("is-hidden");
      return;
    }
    const lid = state.labelmapPixels[(pt.y * state.labelmapWidth + pt.x) * 4];
    if (!lid) {
      hoverTip.classList.add("is-hidden");
      return;
    }
    const cat = (state.currentCase.label_catalog || []).find((x) => x.id === lid);
    if (!cat) {
      hoverTip.classList.add("is-hidden");
      return;
    }
    const stRect = viewerStage.getBoundingClientRect();
    hoverTip.textContent = `${cat.name} (Label ${lid}) — click to inspect`;
    hoverTip.style.left = `${Math.min(stRect.width - 210, Math.max(10, e.clientX - stRect.left + 12))}px`;
    hoverTip.style.top = `${Math.max(10, e.clientY - stRect.top - 30)}px`;
    hoverTip.classList.remove("is-hidden");
  });

  viewerStage.addEventListener("mouseleave", () => hoverTip.classList.add("is-hidden"));

  viewerStage.addEventListener("wheel", (e) => {
    if (!state.currentCase) return;
    e.preventDefault();
    if (e.ctrlKey || e.shiftKey || state.numSlices <= 1) {
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      state.zoom = Math.max(0.2, Math.min(12, state.zoom * factor));
      applyViewerTransform();
    } else {
      changeSlice(state.currentSlice + (e.deltaY > 0 ? 1 : -1));
    }
  }, { passive: false });

  // ---- Drag & Drop Upload ----
  function openUploadModal(file) {
    state.pendingFile = file;
    $("up-title").value = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
    $("upload-modal").classList.remove("is-hidden");
  }

  ["dragenter", "dragover"].forEach((ev) => {
    $("sidebar-dropzone").addEventListener(ev, (e) => {
      e.preventDefault();
      $("sidebar-dropzone").classList.add("is-dragover");
    });
    viewerStage.addEventListener(ev, (e) => {
      e.preventDefault();
      $("viewer-drop-overlay").classList.remove("is-hidden");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    $("sidebar-dropzone").addEventListener(ev, (e) => {
      e.preventDefault();
      $("sidebar-dropzone").classList.remove("is-dragover");
    });
    viewerStage.addEventListener(ev, (e) => {
      e.preventDefault();
      if (ev === "drop" || e.target === viewerStage) {
        $("viewer-drop-overlay").classList.add("is-hidden");
      }
    });
  });

  $("sidebar-dropzone").addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) openUploadModal(e.dataTransfer.files[0]);
  });
  viewerStage.addEventListener("drop", (e) => {
    $("viewer-drop-overlay").classList.add("is-hidden");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) openUploadModal(e.dataTransfer.files[0]);
  });

  $("sidebar-dropzone").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) openUploadModal(e.target.files[0]);
    e.target.value = "";
  });

  $("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.pendingFile) return;
    const fd = new FormData();
    fd.append("file", state.pendingFile);
    fd.append("title", $("up-title").value.trim());
    fd.append("organ", $("up-organ").value);
    fd.append("modality", $("up-modality").value.trim() || "Uploaded Image (Unlabelled)");
    fd.append("notes", $("up-notes").value.trim());

    const btn = $("upload-submit");
    btn.disabled = true;
    btn.textContent = "Uploading…";
    try {
      const resp = await fetch("/api/cases/upload", { method: "POST", body: fd });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        showToast(data.error || "Upload failed.", true);
        return;
      }
      $("upload-modal").classList.add("is-hidden");
      state.pendingFile = null;
      state.allCases.push(data.case);
      state.activeOrgan = "My Uploads";
      document.querySelectorAll(".organ-pill").forEach((p) => p.classList.toggle("is-active", p.dataset.organ === "My Uploads"));
      renderCaseList();
      showToast("Uploaded privately (verified labels unavailable).");
      await loadCase(data.case.id);
    } catch (_err) {
      showToast("Network error during upload.", true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Upload privately";
    }
  });

  // ---- Manual Annotation Save ----
  $("annot-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentCase || !state.pendingAnnotCoords) return;
    const payload = {
      label: $("annot-label").value.trim(),
      note: $("annot-note").value.trim(),
      shape_type: "pin",
      coords: state.pendingAnnotCoords,
      slice_index: state.currentSlice,
      color: "#E76F67",
    };
    if (!payload.label) return;
    try {
      const resp = await fetch(`/api/cases/${encodeURIComponent(state.currentCase.id)}/annotations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.error || "Could not save manual mark.", true);
        return;
      }
      state.manualAnnotations.push(data.annotation);
      $("annot-modal").classList.add("is-hidden");
      state.manualMode = false;
      applyViewerTransform();
      drawManualAnnotations();
      renderManualAnnotations();
      showToast("Manual note saved privately.");
    } catch (_err) {
      showToast("Network error saving note.", true);
    }
  });

  // ---- BIT (Gemma 4) Assistant ----
  function renderChatHistory() {
    const box = $("bit-messages");
    if (!state.chatHistory.length) {
      box.innerHTML = `
        <div class="bit-empty">
          <strong>Hi! I'm BIT.</strong>
          <p>I explain verified reference labels and scan anatomy using Google Gemma 4 (<code>${escapeHtml(window.ANOTBLISS_BOOT.primaryModel)}</code>, fallback <code>${escapeHtml(window.ANOTBLISS_BOOT.fallbackModel)}</code>). Educational only — never a clinical diagnosis.</p>
        </div>
      `;
      return;
    }
    box.innerHTML = "";
    for (const m of state.chatHistory) {
      const div = document.createElement("div");
      div.className = `chat-msg ${m.role}`;
      const meta = m.role === "user"
        ? `<span>You</span><span>Slice ${Number(m.slice_index || 0) + 1}</span>`
        : `<span>BIT · ${escapeHtml(m.model_used || "Gemma 4")}</span><span>${m.image_sent ? "Image + metadata" : "Metadata only"}</span>`;
      div.innerHTML = `<div class="chat-meta">${meta}</div><div class="chat-body">${m.role === "assistant" ? formatMarkdownSafe(m.content) : escapeHtml(m.content)}</div>`;
      box.appendChild(div);
    }
    box.scrollTop = box.scrollHeight;
  }

  function showBitError(title, msg, code, retryable, question) {
    $("bit-error-title").textContent = title;
    $("bit-error-msg").textContent = msg;
    $("bit-error-code").textContent = code || "ERROR";
    $("btn-bit-retry").classList.toggle("is-hidden", !retryable);
    state.lastFailedQuestion = retryable ? question : null;
    $("bit-error-card").classList.remove("is-hidden");
  }

  function clearBitError() {
    $("bit-error-card").classList.add("is-hidden");
    state.lastFailedQuestion = null;
  }

  async function askBitQuestion(rawQuestion) {
    const q = (rawQuestion || "").trim();
    if (!q || !state.currentCase) return;
    clearBitError();

    const btn = $("btn-bit-send");
    const box = $("bit-messages");
    btn.disabled = true;

    const typing = document.createElement("div");
    typing.className = "chat-typing";
    typing.textContent = "BIT (Gemma 4) is thinking… (auto-retrying on high demand)";
    box.appendChild(typing);
    box.scrollTop = box.scrollHeight;

    try {
      const resp = await fetch("/api/bit/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          case_id: state.currentCase.id,
          question: q,
          slice_index: state.currentSlice,
          selected_label_id: state.selectedLabelId,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      typing.remove();

      if (!resp.ok) {
        const titleMap = {
          "503_UNAVAILABLE": "BIT is temporarily unavailable (HTTP 503)",
          "MISSING_API_KEY": "API key not configured",
          "AUTH_ERROR": "API key rejected",
          "QUOTA_EXCEEDED": "Quota / rate limit reached",
          "TIMEOUT": "Request timed out",
          "NETWORK_ERROR": "Network connection issue",
        };
        showBitError(
          titleMap[data.error_code] || "BIT could not answer right now",
          data.error || "Please try again. Non-AI viewer tools remain fully functional.",
          data.error_code || `HTTP ${resp.status}`,
          Boolean(data.retryable),
          q
        );
        return;
      }

      $("bit-input").value = "";
      state.chatHistory.push(data.user_message, data.assistant_message);
      if (data.model_used) {
        $("bit-model-chip").textContent = data.used_fallback ? `${data.model_used} (fallback)` : data.model_used;
      }
      renderChatHistory();
      if (data.used_fallback) showToast(`Recovered via Gemma 4 fallback (${data.model_used}).`);
    } catch (_err) {
      typing.remove();
      showBitError(
        "Connection error",
        "Could not reach the local anotBLiss server. Viewer tools remain active.",
        "NETWORK_ERROR",
        true,
        q
      );
    } finally {
      btn.disabled = false;
    }
  }

  // ---- Datasets Modal ----
  function openDatasetsModal() {
    const wrap = $("datasets-table-wrap");
    let rows = state.datasets.map((d) => `
      <tr>
        <td><strong>${escapeHtml(d.name)}</strong><br><small style="color:#6C6678">${escapeHtml(d.note)}</small></td>
        <td><span class="pill-badge ${d.available ? "badge-green" : "badge-coral"}">${d.available ? "Available" : "Missing"}</span></td>
        <td>${d.external_ai_permitted
          ? '<span class="pill-badge badge-lilac">Synthetic · AI OK</span>'
          : '<span class="pill-badge badge-warn">Local Only</span>'}</td>
      </tr>
    `).join("");
    wrap.innerHTML = `<table class="ds-table"><thead><tr><th>Dataset</th><th>Status</th><th>AI Policy</th></tr></thead><tbody>${rows}</tbody></table>`;
    $("datasets-modal").classList.remove("is-hidden");
  }

  // ---- Event Wiring ----
  document.querySelectorAll(".organ-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".organ-pill").forEach((p) => p.classList.remove("is-active"));
      pill.classList.add("is-active");
      state.activeOrgan = pill.dataset.organ;
      renderCaseList();
    });
  });

  $("case-search").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderCaseList();
  });

  $("btn-toggle-left").addEventListener("click", () => $("left-panel").classList.toggle("is-open"));
  $("btn-toggle-bit").addEventListener("click", () => $("lab-grid").classList.toggle("bit-collapsed"));
  $("btn-bit-collapse").addEventListener("click", () => $("lab-grid").classList.add("bit-collapsed"));
  $("btn-datasets-info").addEventListener("click", openDatasetsModal);

  $("btn-logout").addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/auth";
  });

  // Viewer toolbar buttons
  $("tb-zoom-in").addEventListener("click", () => { state.zoom = Math.min(12, state.zoom * 1.2); applyViewerTransform(); });
  $("tb-zoom-out").addEventListener("click", () => { state.zoom = Math.max(0.2, state.zoom / 1.2); applyViewerTransform(); });
  $("tb-pan").addEventListener("click", () => { state.panMode = !state.panMode; if (state.panMode) state.manualMode = false; applyViewerTransform(); });
  $("tb-fit").addEventListener("click", fitToViewport);
  $("tb-reset").addEventListener("click", resetViewer);
  $("tb-rotate").addEventListener("click", () => { state.rotation = (state.rotation + 90) % 360; fitToViewport(); });
  $("tb-brightness").addEventListener("input", (e) => { state.brightness = Number(e.target.value); applyViewerTransform(); });
  $("tb-contrast").addEventListener("input", (e) => { state.contrast = Number(e.target.value); applyViewerTransform(); });

  $("tb-prev").addEventListener("click", () => {
    if (state.numSlices > 1) changeSlice(state.currentSlice - 1);
    else {
      const items = getFilteredCases();
      const idx = items.findIndex((c) => state.currentCase && c.id === state.currentCase.id);
      if (idx > 0) loadCase(items[idx - 1].id);
    }
  });
  $("tb-next").addEventListener("click", () => {
    if (state.numSlices > 1) changeSlice(state.currentSlice + 1);
    else {
      const items = getFilteredCases();
      const idx = items.findIndex((c) => state.currentCase && c.id === state.currentCase.id);
      if (idx >= 0 && idx < items.length - 1) loadCase(items[idx + 1].id);
    }
  });
  $("tb-slice-slider").addEventListener("input", (e) => changeSlice(Number(e.target.value)));

  $("tb-toggle-mask").addEventListener("click", () => { state.showMask = !state.showMask; applyViewerTransform(); });
  $("tb-mask-opacity").addEventListener("input", (e) => { state.maskOpacity = Number(e.target.value) / 100; applyViewerTransform(); });
  $("tb-manual-mark").addEventListener("click", () => {
    state.manualMode = !state.manualMode;
    if (state.manualMode) { state.panMode = false; showToast("Manual mark mode: click on the scan to drop a note pin."); }
    applyViewerTransform();
  });
  $("tb-fullscreen").addEventListener("click", () => {
    if (!document.fullscreenElement) viewerStage.requestFullscreen().catch(() => {});
    else document.exitFullscreen().catch(() => {});
  });
  $("tb-export").addEventListener("click", () => {
    if (!state.currentCase) return;
    const base = `/api/cases/${encodeURIComponent(state.currentCase.id)}/summary?slice=${state.currentSlice}`;
    $("export-html-link").href = `${base}&format=html`;
    $("export-json-link").href = `${base}&format=json`;
    $("export-modal").classList.remove("is-hidden");
  });

  $("btn-start-walkthrough").addEventListener("click", startOrganWalkthrough);
  $("wt-prev").addEventListener("click", () => stepWalkthrough(-1));
  $("wt-next").addEventListener("click", () => stepWalkthrough(1));
  $("btn-jump-ms").addEventListener("click", () => selectBrainWebLabel(10, true));
  $("ic-close").addEventListener("click", hideStructureCard);

  // BIT form & suggestions
  $("bit-form").addEventListener("submit", (e) => {
    e.preventDefault();
    askBitQuestion($("bit-input").value);
  });
  $("bit-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askBitQuestion($("bit-input").value);
    }
  });
  document.querySelectorAll(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("bit-input").value = chip.textContent;
      askBitQuestion(chip.textContent);
    });
  });
  $("btn-bit-retry").addEventListener("click", () => {
    if (state.lastFailedQuestion) askBitQuestion(state.lastFailedQuestion);
  });
  $("btn-bit-clear").addEventListener("click", async () => {
    if (!state.currentCase || !state.chatHistory.length) return;
    if (!confirm("Clear BIT conversation history for this case?")) return;
    const resp = await fetch(`/api/bit/history/${encodeURIComponent(state.currentCase.id)}`, { method: "DELETE" });
    if (resp.ok) { state.chatHistory = []; renderChatHistory(); clearBitError(); }
  });

  // Modal close handlers
  [
    ["datasets-modal-close", "datasets-modal"],
    ["upload-modal-close", "upload-modal"],
    ["upload-cancel", "upload-modal"],
    ["annot-modal-close", "annot-modal"],
    ["annot-cancel", "annot-modal"],
    ["export-modal-close", "export-modal"],
  ].forEach(([btnId, modalId]) => {
    $(btnId).addEventListener("click", () => $(modalId).classList.add("is-hidden"));
  });

  window.addEventListener("resize", fitToViewport);

  // Boot
  loadCatalog();
})();
