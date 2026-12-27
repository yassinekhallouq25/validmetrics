// The list beside the sheet has what the sheet has, in the same order, and leads to each of it. The
// pictures stand in one column and all names in another, so that you can read down in one line.

const list = h("nav", { class: "list", "aria-label": "Results" }),
  thumb = h("div", { class: "thumb", "aria-hidden": "true" }),
  items = new Map(), // the button for each address, plot or section, and "" for the overview
  listed = new Set(); // sections with their checks below them
let listing = "checks"; // or "features", or "plots"

function addItem(key, onclick, ...inside) {
  items.set(key, h("button", { class: "item", type: "button", onclick }, inside));
}
const picture = (drawn) => h("span", { class: "picture", "aria-hidden": "true" }, drawn);
function addPart(key, onclick, drawn, name) {
  addItem(key, onclick, picture(drawn), h("span", {}, name, " ", h("small")), chevron("down"));
  items.get(key).classList.add("part");
}
function addSection(q) {
  const { check } = q.all[0],
    drawn = q.cards ? plotsIcon() : check ? mark(check.status) : columnsIcon();
  addPart(q, (e) => visit(q, e.isTrusted), drawn, q.title);
}
const icon = (d) => s("svg", { class: "icon", viewBox: "0 0 17 17" }, s("path", { d }));
const streaksIcon = () => icon("M3 15V8M6.7 15V2M10.3 15V5M14 15v-4");
const plotsIcon = () => chartIcon({ type: "dist" });
const columnsIcon = () => icon("M2 2.5h13v12H2zM2 6.5h13M6.3 6.5v8M10.7 6.5v8");

// Whether you can fold the checks of a section away. Those of the features are on their own tab.
const folds = (q) => folding && !narrowed() && Boolean(q.all[0].check);
const unfolds = (q) => narrowed() || (Boolean(q.all[0].check) && (!folding || listed.has(q)));

// The problems by result. Only a search names those that have the cause of another one, too.
function linesOfProblems(q) {
  const all = byCause(q.all.filter(fits)),
    named = view.query ? all : leaders(all);
  return RESULTS.filter(([kind]) => ["fail", "warn"].includes(kind)).flatMap(
    ([kind, word, statuses]) => {
      const mine = named.filter((w) => statuses.includes(w.check.status));
      const head = h("h2", { class: "kind" }, picture(mark(kind)), h("span", {}, word));
      return mine.length ? [head, ...mine.map(itemOf)] : [];
    },
  );
}
function itemOf(w) {
  if (w.block) return items.get(w);
  return items.get(w.leader && !view.query ? w.leader.key : w.key);
}

// The button of a section, and those of its checks.
function linesOf(q) {
  if (q.inTurn) return linesOfProblems(q);
  const all = q.cards ? (view.query ? plotsHere() : []) : q.all.filter(fits),
    head = items.get(q),
    open = unfolds(q);
  if (!all.length) return [];
  head.classList.toggle("folds", folds(q));
  if (folds(q)) head.setAttribute("aria-expanded", open);
  else head.removeAttribute("aria-expanded");
  head.querySelector("small").textContent = all.length;
  return [head, ...(open ? all.map(itemOf) : [])];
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

let visited = null, // the one that you went to
  settled = 0, // where the page stood then
  roaming = false; // you have scrolled on from there
function settle() {
  settled = scrollY;
  roaming = false;
}
function follow() {
  if (moving || (!roaming && Math.abs(scrollY - settled) < 60)) return;
  roaming = true;
  moveThumb(false);
  keepInSight("instant");
}
const inSight = (w) => {
  const { top, bottom } = w.el.getBoundingClientRect();
  return bottom > 120 && top < innerHeight - 60;
};
// The section, or among the problems the one, that has begun last above the upper part of the
// window. At the end of the page, where nothing can come up there any more, it is the last of all.
function itemInSight() {
  const atEnd = scrollY + innerHeight >= root.scrollHeight - 2,
    line = scrollY < 10 ? 0 : atEnd ? innerHeight : 120;
  const begun = ({ el }) => el?.isConnected && el.getBoundingClientRect().top < line;
  const q = SECTIONS.filter((o) => !o.cards && begun(o)).pop();
  if (!q) return items.get("");
  return q.inTurn ? itemOf(q.all.filter(begun).pop() || leaders(q.all)[0]) : items.get(q);
}

function here() {
  if (roaming && !view.plots && !(current && inSight(current))) return itemInSight();
  const plot = plotShown && items.get(plotShown);
  if (plot && (listing === "plots" || plot.isConnected)) return plot;
  return current ? itemOf(current) : items.get(view.plots ? ALL_PLOTS : visited || "");
}
let marked = null;
function moveThumb(jump) {
  const el = here();
  if (el === marked && !jump) return;
  marked = el;
  items.forEach((item) => item.setAttribute("aria-current", item === el));
  thumb.style.visibility = el.isConnected ? "visible" : "hidden";
  if (!el.isConnected) {
    thumb.style.transform = "none"; // where it can't make the list longer
    return;
  }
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
  settle();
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
  showWayBack();
  moveThumb(false);
  keepInSight(smooth());
}
function keepInSight(behavior) {
  if (!marked.isConnected) return;
  const { top, bottom } = marked.getBoundingClientRect(),
    frame = list.getBoundingClientRect();
  if (top < frame.top || bottom > frame.bottom)
    list.scrollTo({ top: marked.offsetTop - list.clientHeight / 2, behavior });
}

// Without room for the list, a button at the lower edge leads back from an open widget.
const toList = h(
  "button",
  { class: "to-list", type: "button", hidden: true, onclick: () => foldAll(current.el) },
  chevron("up"),
  h("span"),
);
function showWayBack() {
  toList.hidden = compact || !current;
  toList.lastChild.textContent =
    current?.check && isProblem(current.check) ? "All problems" : "Back to the list";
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
