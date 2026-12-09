/* Interactive click-to-zoom, wheel-zoom, and drag-to-pan lightbox for keras-bio SVG diagrams */
(function () {
  let modal = null;
  let stage = null;
  let modalImg = null;
  let zoomLabel = null;
  let scale = 1;
  let tx = 0;
  let ty = 0;
  let dragging = false;
  let startX = 0;
  let startY = 0;

  function applyTransform() {
    if (!modalImg) return;
    modalImg.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
    if (zoomLabel) {
      zoomLabel.textContent = `${Math.round(scale * 100)}%`;
    }
    if (stage) {
      stage.style.cursor = scale > 1 ? (dragging ? "grabbing" : "grab") : "zoom-in";
    }
  }

  function resetView() {
    scale = 1;
    tx = 0;
    ty = 0;
    applyTransform();
  }

  function setZoom(nextScale) {
    scale = Math.min(4, Math.max(0.5, nextScale));
    if (scale <= 1) {
      tx = 0;
      ty = 0;
    }
    applyTransform();
  }

  function closeModal() {
    if (!modal) return;
    modal.classList.remove("is-open");
    document.body.style.overflow = "";
    resetView();
  }

  function ensureModal() {
    if (modal) return;
    modal = document.createElement("div");
    modal.className = "kb-zoom-modal";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.innerHTML = `
      <div class="kb-zoom-toolbar">
        <span class="kb-zoom-title"></span>
        <div class="kb-zoom-controls">
          <button type="button" data-action="out" title="Zoom out (-)">−</button>
          <span class="kb-zoom-pct">100%</span>
          <button type="button" data-action="in" title="Zoom in (+)">+</button>
          <button type="button" data-action="reset" title="Reset view (0)">Reset</button>
          <button type="button" data-action="close" class="kb-zoom-close" title="Close (Esc)">✕</button>
        </div>
      </div>
      <div class="kb-zoom-stage">
        <img class="kb-zoom-img" alt="" draggable="false" />
      </div>
      <div class="kb-zoom-hint">Scroll to zoom · Drag to pan · Click outside or press Esc to close</div>
    `;
    document.body.appendChild(modal);

    stage = modal.querySelector(".kb-zoom-stage");
    modalImg = modal.querySelector(".kb-zoom-img");
    zoomLabel = modal.querySelector(".kb-zoom-pct");

    modal.querySelector(".kb-zoom-controls").addEventListener("click", function (e) {
      const btn = e.target.closest("button");
      if (!btn) return;
      const act = btn.getAttribute("data-action");
      if (act === "in") setZoom(scale + 0.3);
      else if (act === "out") setZoom(scale - 0.3);
      else if (act === "reset") resetView();
      else if (act === "close") closeModal();
    });

    stage.addEventListener("click", function (e) {
      if (e.target === stage) closeModal();
    });

    stage.addEventListener(
      "wheel",
      function (e) {
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.2 : -0.2;
        setZoom(scale + delta);
      },
      { passive: false }
    );

    modalImg.addEventListener("dblclick", function () {
      if (scale > 1.05) resetView();
      else setZoom(2.0);
    });

    stage.addEventListener("pointerdown", function (e) {
      if (e.target !== modalImg || scale <= 1) return;
      dragging = true;
      startX = e.clientX - tx;
      startY = e.clientY - ty;
      stage.setPointerCapture(e.pointerId);
      applyTransform();
    });

    stage.addEventListener("pointermove", function (e) {
      if (!dragging) return;
      tx = e.clientX - startX;
      ty = e.clientY - startY;
      applyTransform();
    });

    stage.addEventListener("pointerup", function () {
      dragging = false;
      applyTransform();
    });

    document.addEventListener("keydown", function (e) {
      if (!modal || !modal.classList.contains("is-open")) return;
      if (e.key === "Escape") closeModal();
      else if (e.key === "+" || e.key === "=") setZoom(scale + 0.25);
      else if (e.key === "-") setZoom(scale - 0.25);
      else if (e.key === "0") resetView();
    });
  }

  function openModal(img) {
    ensureModal();
    modalImg.src = img.currentSrc || img.src;
    modalImg.alt = img.alt || "Diagram";
    const titleEl = modal.querySelector(".kb-zoom-title");
    if (titleEl) titleEl.textContent = img.alt || "Diagram";
    resetView();
    modal.classList.add("is-open");
    document.body.style.overflow = "hidden";
  }

  function enhanceDiagrams() {
    const imgs = document.querySelectorAll('.md-typeset img[src*="diagrams/"]');
    imgs.forEach(function (img) {
      if (img.dataset.kbZoomBound === "1") return;
      img.dataset.kbZoomBound = "1";

      const wrap = document.createElement("div");
      wrap.className = "kb-diagram-wrap";
      img.parentNode.insertBefore(wrap, img);
      wrap.appendChild(img);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kb-diagram-zoom-btn";
      btn.innerHTML = "&#128269; Zoom";
      btn.setAttribute("aria-label", "Zoom diagram");
      wrap.appendChild(btn);

      img.addEventListener("click", function () {
        openModal(img);
      });
      btn.addEventListener("click", function (e) {
        e.stopPropagation();
        openModal(img);
      });
    });
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(enhanceDiagrams);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", enhanceDiagrams);
  } else {
    enhanceDiagrams();
  }
})();
