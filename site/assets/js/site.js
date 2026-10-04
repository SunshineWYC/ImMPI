"use strict";
(() => {
  // Components are optional; removing a whole module must not break the page.
  document.querySelectorAll('[role="tablist"]').forEach(list => {
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const activate = target => {
      tabs.forEach(tab => {
        const active = tab === target, panel = document.getElementById(tab.getAttribute("aria-controls"));
        tab.setAttribute("aria-selected", String(active)); tab.tabIndex = active ? 0 : -1;
        if (panel) { panel.hidden = !active; if (!active) panel.querySelectorAll("video").forEach(v => v.pause()); }
      });
      document.dispatchEvent(new Event("scenechange"));
    };
    if (tabs.length) activate(tabs.find(tab => tab.getAttribute("aria-selected") === "true") || tabs[0]);
    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", event => {
        const choices = {ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1};
        if (!(event.key in choices)) return;
        event.preventDefault(); const next = tabs[choices[event.key]]; activate(next); next.focus();
      });
    });
  });
  const dialog = document.getElementById("figure-dialog");
  if (dialog) {
    const image = dialog.querySelector("img"), area = dialog.querySelector(".dialog-image-area"), zoom = dialog.querySelector("[data-zoom]");
    document.querySelectorAll("[data-lightbox]").forEach(link => link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || !dialog.showModal) return;
      const source = link.querySelector("img"); if (!source) return;
      event.preventDefault(); image.src = link.href; image.alt = source.alt;
      dialog.querySelector("#figure-title").textContent = source.alt;
      dialog.querySelector("[data-original]").href = link.href;
      area.classList.remove("is-zoomed"); area.scrollTop = 0; area.scrollLeft = 0;
      zoom.setAttribute("aria-pressed", "false"); zoom.textContent = "Actual size"; dialog.showModal();
      document.body.style.overflow = "hidden";
    }));
    zoom.addEventListener("click", () => { const full = area.classList.toggle("is-zoomed"); zoom.setAttribute("aria-pressed", String(full)); zoom.textContent = full ? "Fit to window" : "Actual size"; });
    dialog.querySelector("[data-close]").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
    dialog.addEventListener("close", () => { document.body.style.overflow = ""; });
  }
  document.querySelectorAll("[data-copy]").forEach(button => button.addEventListener("click", async () => {
    const code = document.getElementById(button.dataset.copy), status = button.closest("section").querySelector("[data-copy-status]");
    if (!code) return;
    try { await navigator.clipboard.writeText(code.textContent); if (status) status.textContent = "BibTeX copied."; }
    catch { const range = document.createRange(); range.selectNodeContents(code); const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range); if (status) status.textContent = "Citation selected. Press Ctrl+C or Command+C to copy."; }
  }));
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(entries => entries.forEach(entry => { if (!entry.isIntersecting) entry.target.pause(); }), {threshold: .1});
    document.querySelectorAll("video").forEach(video => observer.observe(video));
  }
  document.querySelectorAll("video").forEach(video => {
    const report = () => {
      if (video.nextElementSibling?.classList.contains("media-error")) return;
      const message = document.createElement("p");
      message.className = "media-error note"; message.setAttribute("role", "status");
      message.textContent = "This video could not be loaded. Try reloading the page or use the video link. ";
      const link = document.createElement("a"); link.href = video.querySelector("source")?.src || video.currentSrc;
      link.textContent = "Open video"; message.append(link); video.after(message);
    };
    video.addEventListener("error", report);
    video.querySelectorAll("source").forEach(source => source.addEventListener("error", report));
  });
  // Manually started media stays under user control; nothing autoplays.
  document.querySelectorAll("details").forEach(detail => detail.addEventListener("toggle", () => {
    if (!detail.open) detail.querySelectorAll("video").forEach(video => video.pause());
  }));
  document.addEventListener("visibilitychange", () => { if (document.hidden) document.querySelectorAll("video").forEach(video => video.pause()); });
})();
