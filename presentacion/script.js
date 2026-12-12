const deck = document.getElementById("deck");
const slides = Array.from(document.querySelectorAll(".slide"));
const progressTrack = document.getElementById("progressTrack");
const currentSlideLabel = document.getElementById("currentSlide");
const chapterName = document.getElementById("chapterName");
const presentationToggle = document.getElementById("presentationToggle");
const presentationStatus = document.getElementById("presentationStatus");

if (!deck || !progressTrack || slides.length === 0) {
  throw new Error("No se pudo inicializar la navegación de la presentación.");
}

if ("scrollRestoration" in window.history) window.history.scrollRestoration = "manual";
deck.scrollLeft = 0;

let activeSlide = 0;
let targetSlide = 0;
let scrollFrame = 0;
let navigationTimer = 0;
let programmaticNavigation = false;
let presentationMode = false;

const progressSegments = slides.map(() => {
  const segment = document.createElement("i");
  segment.setAttribute("aria-hidden", "true");
  progressTrack.appendChild(segment);
  return segment;
});

document.getElementById("totalSlides").textContent = String(slides.length).padStart(2, "0");
progressTrack.setAttribute("aria-valuemax", String(slides.length));
progressTrack.style.gridTemplateColumns = `repeat(${slides.length}, 1fr)`;

function setActiveSlide(index) {
  const next = Math.max(0, Math.min(index, slides.length - 1));
  activeSlide = next;
  slides.forEach((slide, slideIndex) => slide.classList.toggle("active", slideIndex === next));
  currentSlideLabel.textContent = String(next + 1).padStart(2, "0");
  chapterName.textContent = slides[next].dataset.title || `DIAPOSITIVA ${next + 1}`;
  progressTrack.setAttribute("aria-valuenow", String(next + 1));

  progressSegments.forEach((segment, segmentIndex) => {
    segment.classList.toggle("done", segmentIndex < next);
    segment.classList.toggle("active", segmentIndex === next);
  });
}

function goToSlide(index) {
  const next = Math.max(0, Math.min(index, slides.length - 1));
  targetSlide = next;
  programmaticNavigation = true;
  deck.scrollTo({ left: next * deck.clientWidth, behavior: "auto" });
  setActiveSlide(next);
  window.clearTimeout(navigationTimer);
  navigationTimer = window.setTimeout(() => {
    navigationTimer = 0;
    programmaticNavigation = false;
    targetSlide = Math.round(deck.scrollLeft / deck.clientWidth);
  }, 100);
}

deck.addEventListener("scroll", () => {
  if (scrollFrame) cancelAnimationFrame(scrollFrame);
  scrollFrame = requestAnimationFrame(() => {
    const index = Math.round(deck.scrollLeft / deck.clientWidth);
    setActiveSlide(index);
    if (!programmaticNavigation) targetSlide = index;
    scrollFrame = 0;
  });
}, { passive: true });

function resumeManualNavigation() {
  window.clearTimeout(navigationTimer);
  navigationTimer = 0;
  programmaticNavigation = false;
}

deck.addEventListener("pointerdown", resumeManualNavigation, { passive: true });
deck.addEventListener("wheel", resumeManualNavigation, { passive: true });

document.getElementById("startButton").addEventListener("click", () => goToSlide(1));
document.getElementById("restartButton").addEventListener("click", () => goToSlide(0));
document.getElementById("previousButton").addEventListener("click", () => goToSlide(targetSlide - 1));
document.getElementById("nextButton").addEventListener("click", () => goToSlide(targetSlide + 1));

deck.addEventListener("scrollend", () => {
  const index = Math.round(deck.scrollLeft / deck.clientWidth);
  setActiveSlide(index);
  if (!programmaticNavigation) targetSlide = index;
});

function setPresentationMode(enabled, message = "") {
  presentationMode = enabled;
  document.body.classList.toggle("presentation-mode", enabled);
  presentationToggle.setAttribute("aria-pressed", String(enabled));
  presentationToggle.innerHTML = enabled
    ? '<span class="present-icon">×</span> Salir de presentación'
    : '<span class="present-icon">⛶</span> Modo presentación';
  presentationStatus.textContent = enabled ? (message || "ESC PARA SALIR") : "";
  requestAnimationFrame(() => {
    updateSlideScale();
    deck.scrollTo({ left: targetSlide * deck.clientWidth, behavior: "auto" });
  });
}

presentationToggle.addEventListener("click", async () => {
  if (presentationMode) {
    if (document.fullscreenElement && document.exitFullscreen) {
      await document.exitFullscreen();
    } else {
      setPresentationMode(false);
    }
    return;
  }

  if (document.documentElement.requestFullscreen) {
    try {
      await document.documentElement.requestFullscreen();
      setPresentationMode(true);
    } catch {
      setPresentationMode(true, "VENTANA · ESC PARA SALIR");
    }
  } else {
    setPresentationMode(true, "VENTANA · ESC PARA SALIR");
  }
});

document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && presentationMode) setPresentationMode(false);
});

document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  const target = event.target;
  if (target instanceof HTMLElement && (
    target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT", "SUMMARY"].includes(target.tagName)
  )) return;

  if (event.key === "Escape") {
    if (lightbox && lightbox.classList.contains("open")) {
      lightbox.classList.remove("open");
      return;
    }
    if (presentationMode) {
      if (document.fullscreenElement && document.exitFullscreen) {
        document.exitFullscreen().then(() => {
          setPresentationMode(false);
        }).catch(() => {
          presentationStatus.textContent = "No se pudo cerrar el modo presentación";
        });
      } else {
        setPresentationMode(false);
      }
    }
    return;
  }
  if (event.key === "ArrowRight" || event.key === "PageDown") {
    event.preventDefault();
    goToSlide(targetSlide + 1);
  } else if (event.key === "ArrowLeft" || event.key === "PageUp") {
    event.preventDefault();
    goToSlide(targetSlide - 1);
  } else if (event.key === "Home") {
    goToSlide(0);
  } else if (event.key === "End") {
    goToSlide(slides.length - 1);
  } else if (event.key.toLowerCase() === "p") {
    presentationToggle.click();
  }
});

function updateSlideScale() {
  const availW = deck.clientWidth;
  const availH = deck.clientHeight;
  if (availW <= 0 || availH <= 0) return;
  const scale = Math.min(availW / 1600, availH / 900);
  document.documentElement.style.setProperty("--slide-scale", String(scale));
}

window.addEventListener("resize", () => {
  updateSlideScale();
  deck.scrollTo({ left: targetSlide * deck.clientWidth, behavior: "auto" });
});

// Lightbox para ampliar cualquier imagen marcada con .zoomable al hacer clic
const lightbox = document.createElement("div");
lightbox.className = "lightbox-backdrop";
const lightboxImg = document.createElement("img");
lightboxImg.alt = "";
lightbox.appendChild(lightboxImg);
document.body.appendChild(lightbox);

lightbox.addEventListener("click", () => lightbox.classList.remove("open"));
document.querySelectorAll("img.zoomable").forEach((img) => {
  img.addEventListener("click", (e) => {
    e.stopPropagation();
    lightboxImg.src = img.src;
    lightboxImg.alt = img.alt || "";
    lightbox.classList.add("open");
  });
});

updateSlideScale();
setActiveSlide(0);
