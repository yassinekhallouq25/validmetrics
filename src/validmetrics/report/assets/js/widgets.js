// The widgets, one for each check and feature. Closed, a widget says what was found.

const widgets = new Map(); // by address: "FeatureDrift", "feature=age" or "conditions"
let current = null, // the one opened last
  plotShown = null; // the plot in it that you went to

// What a search looks at.
const wordsOf = (...texts) => texts.flat(Infinity).join(" ").toLowerCase();
const wordsOfPlot = (b) => [b.title, chartOf(b)[2], b.pairs ? "scatter plot box plot" : ""];

// ``about`` has the check or the feature, ``inside`` builds the content, and ``words`` is what a
// search looks at. A quiet widget needs no attention and takes one line.
function addWidget(key, { sign, name, tag, text, glance, quiet, ...about }) {
  const w = { key, name, open: false, ...about };
  w.toggle = h(
    "button",
    { class: "toggle", type: "button" },
    sign,
    h("span", {}, name),
    tag && h("small", {}, tag),
    about.check?.cause && h("small", { class: "same" }, "same cause"),
  );
  // A step folds this widget. Its click must not go on and open it again.
  w.pager = h("div", { class: "pager", onclick: (e) => e.stopPropagation() });
  w.body = h("div", { class: "body" });
  w.next = h("div", { class: "next", onclick: (e) => e.stopPropagation() }); // the way on
  const finding = h("p", { class: "finding" }, text);
  w.known = explain([finding], { byKey: false });
  w.el = h(
    "article",
    {
      class: `widget${quiet ? " quiet" : ""}${glance ? " pictured" : ""}`,
      // Closed, all of it is a button. Open, only its head is.
      onclick: (e) => {
        if (!multi || !getSelection().isCollapsed) return; // you are copying a text
        if (!w.open || e.target.closest(".head")) press(w);
      },
    },
    h("header", { class: "head" }, h("h3", {}, w.toggle), w.pager, chevron("down")),
    finding,
    glance && h("div", { class: "glance" }, glance),
    w.body,
    w.next,
  );
  widgets.set(key, w);
  setOpen(w, false);
}

if (multi && judged.length)
  addWidget("conditions", {
    sign: limitsSign(),
    name: "All conditions",
    tag: judged.length,
    text: `The limits at which each check warns or fails, next to ${overTime ? "the latest result" : "what was found"}.`,
    words: "all conditions limits thresholds",
    quiet: true,
    inside: allConditions,
  });
for (const c of checks) {
  const quiet = !overTime && ["pass", "skip"].includes(c.status);
  // A suite can hold the same check twice, with different settings.
  c.key = c.id;
  for (let n = 2; widgets.has(c.key); n++) c.key = `${c.id}-${n}`;
  addWidget(c.key, {
    check: c,
    sign: mark(c.status),
    name: c.name,
    tag: c.tag,
    text: c.summary,
    words: wordsOf(c.name, c.summary, c.aka, plotsIn(c.blocks).map(wordsOfPlot)),
    quiet,
    glance: multi && glanceOf(c, quiet),
    inside: () => insideCheck(c),
  });
}
for (const f of features)
  addWidget("feature=" + f.name, {
    feature: f,
    sign: tally(f),
    name: f.name,
    tag: KIND[f.kind],
    text: f.found.join(", ") || (having("pass", ...PROBLEM).length ? "No problems" : "Not checked"),
    words: wordsOf(f.name),
    glance: f.data && tinyDist(f.data),
    inside: () => insideFeature(f),
  });
// Fail, warn and pass, one above the other.
function limitsSign() {
  const line = (q, i) =>
    s("rect", { x: 1, y: 2 + 5 * i, width: 15, height: 3, fill: `var(--${q})` });
  return s(
    "svg",
    { class: "mark", viewBox: "0 0 17 17", "aria-hidden": "true" },
    ["fail", "warn", "pass"].map(line),
  );
}
function tally(f) {
  return h("span", { class: `tally ${f.worst}`, title: "Problems found" }, f.found.length);
}

// ---- opening and folding ----

const smooth = () => (calm.matches ? "auto" : "smooth");
const opened = () => [...widgets.values()].filter((w) => w.open);
function setOpen(w, on) {
  w.open = on;
  w.toggle.setAttribute("aria-expanded", on);
  // The words in what was found can be reached with the keyboard once it is open.
  for (const el of w.el.querySelectorAll(".finding > .term")) el.tabIndex = on ? 0 : -1;
}
function fill(w) {
  w.body.replaceChildren(...[backLink(w), w.inside()].flat(3).filter(Boolean));
  explainAll(w.body, w.known);
  if (multi) showWays(w);
  w.el.classList.add("open");
}
function empty(w) {
  w.body.replaceChildren();
  w.next.replaceChildren();
  w.el.classList.remove("open");
}

let finish = () => {}, // brings the movement in progress to its end
  moving = false;

// Open and fold widgets in one movement, with ``target`` in sight at the end, or right at the top.
// With ``plot``, one of its blocks, that is what comes to the top.
function move(opening, closing, target, atTop, plot) {
  finish();
  moving = true;
  tip.hidden = true;
  const all = [...opening, ...closing],
    start = scrollY,
    before = all.map((w) => w.el.offsetHeight);
  // For a moment everything is laid out as it will be, which tells where the movement ends.
  opening.forEach(fill);
  closing.forEach((w) => w.el.classList.remove("open"));
  drawWaiting();
  const after = all.map((w) => w.el.offsetHeight),
    goal = compact
      ? start
      : plot
        ? placeInside(plot, start)
        : target
          ? placeFor(target.el, start, atTop)
          : 0;
  closing.forEach((w) => w.el.classList.add("open"));

  const draw = (k) => {
    all.forEach((w, i) => {
      w.el.style.height = before[i] + (after[i] - before[i]) * k + "px";
      w.el.style.setProperty("--open", i < opening.length ? k : 1 - k);
    });
    if (!compact) scrollTo({ top: start + (goal - start) * k, behavior: "instant" });
  };
  let stop = () => {};
  finish = () => {
    finish = () => {};
    stop();
    closing.forEach(empty);
    all.forEach((w) => {
      w.el.classList.remove("moving");
      w.el.style.height = "";
      w.el.style.removeProperty("--open");
    });
    if (!compact) scrollTo({ top: goal, behavior: "instant" });
    else if (target)
      scrollNotebook(plot ? drawnAt.get(plot) : target.el, plot ? "start" : "nearest");
    if (plot) flash(drawnAt.get(plot));
    moving = false;
    settle();
  };
  all.forEach((w) => w.el.classList.add("moving"));
  draw(0);
  stop = tween([0], [1], ([k]) => (k < 1 ? draw(k) : finish()), 420);
}

// The frame has to grow with the page first, which takes until the next picture on the screen.
function scrollNotebook(el, block) {
  const there = () => el.scrollIntoView({ block, behavior: smooth() });
  requestAnimationFrame(() => requestAnimationFrame(there));
}

// Let a box grow or shrink from the height it had before.
function slide(el, before) {
  if (calm.matches) return;
  const heights = [before, el.offsetHeight].map((v) => ({ height: `${v}px`, overflow: "clip" }));
  el.animate(heights, { duration: 320, easing: "cubic-bezier(0.2, 0.75, 0.25, 1)" });
}

// The scroll position that shows the whole widget, or its beginning when it is taller than the
// window. Nothing moves when it is in sight already, unless it belongs at the top.
function placeFor(el, now, atTop) {
  const box = el.getBoundingClientRect(),
    shift = scrollY - now, // a page that got shorter may have moved already
    edge = 10;
  const top = box.top + shift - edge,
    below = box.bottom + shift - innerHeight + edge;
  const by = atTop || top < 0 ? top : below > 0 ? Math.min(top, below) : 0;
  return clamp(now + by, 0, Math.max(0, root.scrollHeight - innerHeight));
}

// The same for a block. The head of its widget stays above it.
function placeInside(plot, now) {
  const top = drawnAt.get(plot).getBoundingClientRect().top + scrollY - now - 66;
  return clamp(now + top, 0, Math.max(0, root.scrollHeight - innerHeight));
}
function flash(el) {
  el.classList.remove("found");
  el.offsetHeight; // starts it again, when it is the same one
  el.classList.add("found");
}

// A click on a widget opens or folds it, and leaves the others alone.
function press(w) {
  plotShown = null;
  setOpen(w, !w.open);
  if (w.open) {
    w.from = null;
    current = w;
    move([w], [], w);
  } else {
    if (current === w) current = opened().pop() || null;
    move([], [w], w);
  }
  remember(w.open ? "push" : "replace");
  showPlace();
}

// Go to a widget from somewhere else: it opens, and the others fold. Without a widget all of them
// fold, which leaves the overview. ``from`` is "list", "strip", "step" (previous and next), "link"
// (inside another widget, which stays open) or "address" (the browser's back and forward). With
// ``plot``, that plot of the widget comes into sight.
function go(key, from, plot = null) {
  if (key === ALL_PLOTS) return showPlots(from);
  const w = widgets.get(key) || null;
  if (w) {
    const gallery = view.plots && { key: ALL_PLOTS, name: "all plots" };
    reveal(w);
    w.from = (from === "link" && current !== w ? current : plot && gallery) || null;
    if (plot && w.open && !drawnAt.get(plot.block).isConnected) fill(w); // on another tab
  } else if (view.plots) {
    listing = "checks";
    show({});
  }
  const opening = w && !w.open ? [w] : [],
    closing = from === "link" ? [] : opened().filter((o) => o !== w);
  opening.forEach((o) => setOpen(o, true));
  closing.forEach((o) => setOpen(o, false));
  current = w;
  plotShown = plot;
  // Step by step, every widget comes to the same place, so the buttons stay under the pointer.
  move(opening, closing, w, from === "step", plot?.block);
  if (w && ["step", "link"].includes(from)) w.toggle.focus({ preventScroll: true });
  if (from !== "address") remember("push");
  showPlace();
}

// Fold everything, with ``el`` in sight: where section ``q`` begins, or the widget you were at.
function foldAll(el, q) {
  const closing = opened(),
    left = current;
  closing.forEach((o) => setOpen(o, false));
  current = plotShown = null;
  move([], closing, { el }, Boolean(q));
  if (left) remember("push");
  showPlace(q);
}

const backLink = (w) =>
  w.from &&
  h(
    "button",
    {
      class: "link back",
      type: "button",
      onclick: (e) => {
        e.stopPropagation(); // the widget may be folded by now, and would open again
        go(w.from.key, "link");
      },
    },
    chevron("left"),
    `Back to ${w.from.name}`,
  );

// ---- one by one: the neighbors of a widget ----

const widgetOf = (el) => [...widgets.values()].find((w) => w.el === el);

// Problems with the same cause stand together: the most serious one leads, the others follow it.
function byCause(list) {
  const first = new Map(); // by cause
  for (const w of list) {
    const { cause } = w.check;
    w.leader = (cause && first.get(cause)) || null;
    if (cause && !w.leader) first.set(cause, w);
    w.el.classList.toggle("follower", Boolean(w.leader));
  }
  return leaders(list).flatMap((w) => [w, ...list.filter((o) => o.leader === w)]);
}
const leaders = (list) => list.filter((w) => !w.leader);

// Where a widget stands, and what comes before and after it. Followers are part of their leader.
function neighbors(w) {
  if (w === conditions) return { of: 1 };
  const there = [...w.el.parentElement.children].map(widgetOf),
    all = leaders(there.filter((o) => o && o !== conditions)),
    at = all.indexOf(w.leader || w);
  return { before: w.leader || all[at - 1], after: all[at + 1], at: at + 1, of: all.length };
}

function showWays(w) {
  w.pager.replaceChildren(...pagerOf(w));
  w.next.replaceChildren(...nextOf(w));
}
// At the end of a problem, a button leads to the next one, so that you don't have to go back up.
function nextOf(w) {
  if (!w.check || !isProblem(w.check)) return [];
  const { after, of } = neighbors(w),
    onward = (word, onclick) =>
      h("button", { class: "start", type: "button", onclick }, word, chevron("right"));
  if (after) return [onward(`Next: ${after.name}`, () => go(after.key, "step"))];
  if (of < 2) return [];
  return [h("span", {}, "That was the last one."), onward("Overview", () => go("", "step"))];
}
function pagerOf(w) {
  const { before, after, at, of } = neighbors(w);
  if (of < 2) return [];
  const step = (to, way, word, key) =>
    h(
      "button",
      {
        class: "step",
        type: "button",
        disabled: !to,
        "aria-label": to ? `${word}: ${to.name}` : word,
        title: to && `${word}: ${to.name} (${key})`,
        onclick: () => go(to.key, "step"),
      },
      chevron(way),
    );
  return [
    step(before, "left", "Previous", "←"),
    h("span", {}, `${at} of ${of}`),
    step(after, "right", "Next", "→"),
  ];
}
