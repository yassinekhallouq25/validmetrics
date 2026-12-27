// The list beside the sheet has what the sheet has, in the same order, and leads to each of it.

const list = h("nav", { class: "list", "aria-label": "Results" }),
  thumb = h("div", { class: "thumb", "aria-hidden": "true" }),
  items = new Map(), // the button for each address, plot or section, and "" for the overview
  listed = new Set(); // sections with their checks below them. The problems always have them
let listing = "checks"; // or "features", or "plots"

function addItem(key, onclick, ...inside) {
  items.set(key, h("button", { class: "item", type: "button", onclick }, inside));
}
function addSection(q) {
  addItem(q, (e) => visit(q, e.isTrusted), h("span", {}, q.title), h("small", {}), chevron("down"));
}

// Whether you can fold the checks of a section away. Those of the features are on their own tab.
const folds = (q) => folding && !narrowed() && !q.inTurn && Boolean(q.all[0].check);
const unfolds = (q) =>
  q.inTurn || narrowed() || (Boolean(q.all[0].check) && (!folding || listed.has(q)));

// The button of a section, and those of its checks.
function linesOf(q) {
  const fitting = q.cards ? (view.query ? plotsHere() : []) : q.all.filter(fits),
    all = q.inTurn ? byCause(fitting) : fitting,
    head = items.get(q),
    open = unfolds(q);
  if (!all.length) return [];
  head.classList.add("part");
  head.classList.toggle("folds", folds(q));
  if (folds(q)) head.setAttribute("aria-expanded", open);
  else head.removeAttribute("aria-expanded");
  head.querySelector("small").textContent = leaders(all).length;
  const line = (w) => {
    const item = items.get(w.block ? w : w.key);
    item.classList.toggle("follower", Boolean(w.leader));
    return item;
  };
  return [head, ...(open ? all.map(line) : [])];
}

function fillList() {
  const searching = view.query !== "",
    parts = [thumb];
  if (listing === "checks" && !narrowed()) parts.push(items.get(""));
  if (searching || listing === "checks") {
    parts.push(...SECTIONS.flatMap(linesOf));
    if (conditions && fits(conditions)) parts.push(items.get(conditions.key));
  } else if (listing === "features") {
    parts.push(h("div", { class: "gap" }), ...features.map((f) => items.get("feature=" + f.name)));
  } else {
    parts.push(items.get(ALL_PLOTS));
    for (const g of groups) {
      const mine = plotsHere().filter((p) => p.check.group === g);
      if (mine.length) parts.push(h("h2", {}, g), ...mine.map((p) => items.get(p)));
    }
  }
  if (parts.length === 1) parts.push(h("p", { class: "empty" }, "Nothing matches."));
  list.replaceChildren(...parts);
  streaks.forEach((el, c) =>
    el.classList.toggle("dim", !(among(c) && has(widgets.get(c.key).words))),
  );
  markChoices();
  tabs.forEach((b, k) => b.setAttribute("aria-pressed", k === listing && !searching));
  moveThumb(true);
}

// Go to a section. A second click takes its checks out of the list again.
function visit(q, clicked) {
  if (clicked && folds(q)) {
    if (listed.delete(q)) return fillList();
    listed.add(q);
  }
  if (!q.first && !q.unfolded && !narrowed()) {
    q.unfolded = true;
    fillSheet();
  }
  fillList();
  foldAll(q.el, q);
}

let visited = null; // the one that you went to
function here() {
  const plot = plotShown && items.get(plotShown);
  if (plot && (listing === "plots" || plot.isConnected)) return plot;
  return items.get(current ? current.key : view.plots ? ALL_PLOTS : visited || "");
}
function moveThumb(jump) {
  const el = here();
  items.forEach((item) => item.setAttribute("aria-current", item === el));
  thumb.style.visibility = el.isConnected ? "visible" : "hidden";
  if (!el.isConnected) return;
  if (jump) thumb.style.transition = "none";
  thumb.style.height = el.offsetHeight + "px";
  thumb.style.transform = `translateY(${el.offsetTop}px)`;
  if (jump) {
    thumb.offsetHeight;
    thumb.style.transition = "";
  }
}

// ---- where you are ----

// Mark the widget opened last in the strip and in the list, which unfolds for it. Or ``q``, the
// section that you went to.
function showPlace(q = null) {
  if (!multi) return;
  visited = q;
  const check = current && current.check;
  opened().forEach(showWays);
  streaks.forEach((el, c) => el.setAttribute("aria-current", c === check));
  slab.classList.toggle("picked", Boolean(check));
  say(check);
  if (!here().isConnected) {
    listing = current && current.feature ? "features" : "checks";
    if (check && !isProblem(check)) listed.add(SECTIONS.find((q) => q.all.includes(current)));
    fillList();
  }
  moveThumb(false);
  const { top, bottom } = here().getBoundingClientRect(),
    frame = list.getBoundingClientRect();
  if (top < frame.top || bottom > frame.bottom)
    list.scrollTo({ top: here().offsetTop - list.clientHeight / 2, behavior: smooth() });
}

// The address names the widget, so the browser's back button and shared links work.
function remember(how) {
  if (compact || !multi) return;
  try {
    const key = current ? current.key : view.plots ? ALL_PLOTS : "";
    history[how + "State"](null, "", "#" + encodeURI(key));
  } catch {
    /* some viewers don't allow it: everything else still works */
  }
}
function fromAddress() {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch {
    return "";
  }
}
