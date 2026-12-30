// The report's data, and small helpers for building the page. page.py joins all files here into one
// script, in the order that it lists them, so they share their names.

const data = JSON.parse(document.getElementById("data").textContent);
const root = document.documentElement,
  app = document.getElementById("app"),
  tip = document.getElementById("tip");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const WORD = {
  fail: "Failed",
  error: "Could not run",
  warn: "Needs a look",
  pass: "Passed",
  info: "For information",
  skip: "Skipped",
};
const RANK = ["fail", "error", "warn", "pass", "info", "skip"];

// ---- elements and numbers. Text always goes in as text, never as markup. ----

function build(el, attrs, kids) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("aria-") && v != null) {
      el.setAttribute(k, v);
      continue;
    }
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object")
      for (const [p, x] of Object.entries(v)) el.style.setProperty(p, x);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid != null && kid !== false) el.append(kid);
  return el;
}
const h = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
const s = (tag, attrs, ...kids) =>
  build(document.createElementNS("http://www.w3.org/2000/svg", tag), attrs, kids);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const count = (n) => n.toLocaleString("en-US");

function fmt(v, kind) {
  if (v == null) return "n/a";
  if (typeof v === "string") return v;
  if (kind === "score") return v.toFixed(3);
  if (kind === "pct") {
    const p = v * 100,
      most = Math.abs(p) < 100 ? 99.9 : Infinity; // 99.99% is not all of them
    return (
      (Number.isInteger(+p.toFixed(6))
        ? p.toFixed(0)
        : Math.abs(p) < 1
          ? +p.toPrecision(2)
          : clamp(p, -most, most).toFixed(1)) + "%"
    );
  }
  if (kind === "int") return count(Math.round(v));
  if (Number.isInteger(v) || Math.abs(v) >= 999.5) {
    const n = Math.round(v); // 2024 can be a year
    return Math.abs(n) < 1e4 ? String(n) : count(n);
  }
  return String(+v.toPrecision(3));
}

// A small text above a point of the window, or below it when there is no room.
function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = !text;
  const { width, height } = tip.getBoundingClientRect(),
    left = clamp(x - width / 2, 4, Math.max(4, innerWidth - width - 4)),
    top = y - height - 12;
  tip.style.transform = `translate(${left}px,${top < 4 ? y + 18 : top}px)`;
}
function hideTip() {
  tip.hidden = true;
}
function hover(el, text) {
  const move = (e) => showTip(typeof text === "function" ? text(e) : text, e.clientX, e.clientY);
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerdown", move);
  el.addEventListener("pointerleave", hideTip);
  return el;
}

const PATHS = {
  fail: "M5.6 5.6l5.8 5.8M11.4 5.6l-5.8 5.8",
  error: "M8.5 4.6v4.6M8.5 12v.2",
  warn: "M8.5 7v3.2M8.5 12.4v.1",
  pass: "M5.2 8.8l2.4 2.4 4.4-5",
  info: "M8.5 8v4M8.5 5v.1",
  skip: "M5.6 8.5h5.8",
};
// Each result has its own shape, so that color is never the only difference.
function mark(status, label) {
  const shape = {
    fail: () => s("rect", { x: 1, y: 1, width: 15, height: 15, rx: 2.5 }),
    warn: () => s("path", { d: "M8.5 1.6L16 15.2H1z" }),
    pass: () => s("circle", { cx: 8.5, cy: 8.5, r: 7.5 }),
    info: () => s("circle", { class: "hollow", cx: 8.5, cy: 8.5, r: 6.9 }),
  };
  const kind = { error: "fail", skip: "info" }[status] || status;
  return s(
    "svg",
    {
      class: "mark " + status,
      viewBox: "0 0 17 17",
      role: "img",
      "aria-label": label || WORD[status],
    },
    shape[kind](),
    s("path", { class: "sign", d: PATHS[status] }),
  );
}
const chevron = (way) =>
  s(
    "svg",
    { class: "chevron " + way, viewBox: "0 0 16 16", "aria-hidden": "true" },
    s("path", { d: "M6 3.5L10.5 8 6 12.5" }),
  );

// ---- movement ----

// Interpolate numbers from one array to another, one frame at a time.
function tween(from, to, draw, ms = 380) {
  if (calm.matches || !from || from.length !== to.length) {
    draw(to);
    return () => {};
  }
  let id, t0;
  const step = (t) => {
    t0 ??= t;
    const k = clamp((t - t0) / ms, 0, 1),
      e = 1 - (1 - k) ** 3;
    draw(to.map((v, i) => from[i] + (v - from[i]) * e));
    if (k < 1) id = requestAnimationFrame(step);
  };
  id = requestAnimationFrame(step);
  return () => cancelAnimationFrame(id);
}

function arrows(items, across) {
  return (e) => {
    const way = (across ? { ArrowRight: 1, ArrowLeft: -1 } : { ArrowDown: 1, ArrowUp: -1 })[e.key];
    if (!way) return;
    const all = items().filter((b) => b.isConnected),
      i = all.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    const next = all[clamp(i + way, 0, all.length - 1)];
    next.focus();
    next.click();
  };
}

// ---- shared by several charts ----

// Draw something once its box is on the page and has a width, and again when the width changes.
let waiting = [];
function sized(box, draw) {
  let last = 0;
  const check = () => {
    const w = Math.round(box.clientWidth);
    if (w && w !== last) {
      last = w;
      draw(w);
    }
  };
  waiting.push(check);
  new ResizeObserver(check).observe(box);
  return box;
}
// Draw it all right now, for code that has to know how tall the page will be.
function drawWaiting() {
  for (const check of waiting.splice(0)) check();
}
function fluid(draw) {
  const box = h("div");
  return sized(box, (w) => box.replaceChildren(draw(w)));
}

function ticks(lo, hi, n) {
  if (hi <= lo) return [lo];
  const raw = (hi - lo) / n,
    p = 10 ** Math.floor(Math.log10(raw)),
    f = raw / p;
  const step = p * (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10),
    out = [];
  for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-9; i++)
    out.push(+(i * step).toPrecision(12));
  return out;
}

// How to write the marks of an axis. Within one city, all latitudes are 48.9 in three digits, so
// there are more of them when two marks would look the same.
function marking(marks, kind) {
  const short = (v) => fmt(v, kind);
  if (new Set(marks.map(short)).size === new Set(marks).size) return short;
  const [by, end] = kind === "pct" ? [100, "%"] : [1, ""],
    step = (by * (Math.max(...marks) - Math.min(...marks))) / (marks.length - 1),
    places = clamp(Math.ceil(-Math.log10(step) - 1e-6), 0, 15),
    useGrouping = Math.max(...marks.map(Math.abs)) >= 1e4,
    digits = { minimumFractionDigits: places, maximumFractionDigits: places, useGrouping };
  return (v) => (by * v).toLocaleString("en-US", digits) + end;
}
// Where to put the middle of a text so that it doesn't reach over the edge.
const kept = (x, text, width) => clamp(x, text.length * 3.4, width - text.length * 3.4);

// Every second one, or fewer, when all of these marks would not fit next to each other.
function thinned(marks, words, width, gap = 14) {
  const longest = Math.max(...marks.map((m) => words(m).length)) * 7 + gap,
    every = Math.ceil(marks.length / Math.max(1, Math.floor(width / longest)));
  return marks.filter((_, i) => i % every === 0);
}

function legend(names) {
  return h(
    "div",
    { class: "legend" },
    names.map(([name, color, shape]) =>
      h("span", {}, h("i", { class: shape, style: { background: color } }), name),
    ),
  );
}
const [NOW, BEFORE] = data.names, // what the two datasets are called
  PAIR = [
    [NOW, "var(--cur)"],
    [BEFORE, "var(--ref)"],
  ];

// ---- links to features ----

// Names of features open their widget. A report of one check has none.
const isFeature = (n) => data.checks.length > 1 && Object.hasOwn(data.features, baseOf(n));
function baseOf(n) {
  n = String(n);
  if (Object.hasOwn(data.features, n)) return n;
  const cut = n.lastIndexOf(": "); // descriptors of a text column are called "column: descriptor"
  return cut > 0 ? n.slice(0, cut) : n;
}
const featureLink = (n) =>
  isFeature(n)
    ? h(
        "button",
        { class: "link", type: "button", onclick: () => go("feature=" + baseOf(n), "link") },
        n,
      )
    : n;
