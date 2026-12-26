const menu = document.querySelector(".mobile-menu");
const toastRegion = document.querySelector("#toast-region");
let toastTimer;
const mobileTraceCards = window.matchMedia("(max-width: 640px)");

function updateTraceTableStops() {
  document.querySelectorAll(".trace-results .table-wrap").forEach((wrapper) => {
    wrapper.tabIndex = mobileTraceCards.matches ? -1 : 0;
  });
}

mobileTraceCards.addEventListener("change", updateTraceTableStops);
updateTraceTableStops();

function showToast(message) {
  if (!toastRegion) return;
  window.clearTimeout(toastTimer);
  toastRegion.textContent = message;
  toastRegion.classList.add("visible");
  toastTimer = window.setTimeout(() => toastRegion.classList.remove("visible"), 5000);
}

if (menu) {
  const trigger = menu.querySelector("summary");
  const closeMenu = (restoreFocus = false) => {
    menu.open = false;
    if (restoreFocus) trigger.focus();
  };

  menu.addEventListener("toggle", () => {
    trigger.setAttribute("aria-label", menu.open ? "Close navigation" : "Open navigation");
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && menu.open) {
      event.preventDefault();
      closeMenu(true);
    }
  });
  document.addEventListener("click", (event) => {
    if (menu.open && !menu.contains(event.target)) closeMenu();
  });
  menu.querySelectorAll("a").forEach((link) => link.addEventListener("click", () => closeMenu()));
}

document.addEventListener("htmx:beforeRequest", (event) => {
  event.detail.target.setAttribute("aria-busy", "true");
});

document.addEventListener("htmx:afterSwap", (event) => {
  updateTraceTableStops();
  if (document.activeElement !== document.body) return;
  const target = event.detail.target;
  let focusTarget = null;
  if (target.id === "trace-rows") {
    focusTarget = target.querySelector("#trace-results-title");
  } else if (target.id === "failure-content") {
    focusTarget = target.querySelector("#failure-results-title")
      || target.querySelector("#failure-overview-title");
  }
  if (focusTarget) focusTarget.focus();
});

document.addEventListener("htmx:afterRequest", (event) => {
  event.detail.target.removeAttribute("aria-busy");
  if (event.detail.successful) showToast("Dashboard content updated.");
});

document.addEventListener("htmx:responseError", (event) => {
  const target = event.detail.target;
  target.removeAttribute("aria-busy");
  if (event.detail.xhr.responseText) target.innerHTML = event.detail.xhr.responseText;
  showToast("The collector could not update this view. Try again.");
});

document.addEventListener("htmx:sendError", (event) => {
  const target = event.detail.target;
  const template = document.querySelector("#network-error-state");
  target.removeAttribute("aria-busy");
  if (template) {
    target.replaceChildren(template.content.cloneNode(true));
    const retry = target.querySelector("a[href]");
    const path = event.detail.requestConfig && event.detail.requestConfig.path;
    if (retry && path) retry.href = path;
  }
  showToast("The collector is unreachable. Check its status and try again.");
});
