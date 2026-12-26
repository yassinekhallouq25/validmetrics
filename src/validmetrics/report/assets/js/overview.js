// The overview: one streak per check, and the numbers that stand for each family.

// A streak is a bundle of thin scratches on whole pixels. Height repeats what color says.
function streak(status, seed) {
  let r = seed * 7919 + 17;
  const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
  const tall = { fail: 70, error: 70, warn: 46, pass: 24, info: 12, skip: 7 }[status];
  const tone = { fail: "fail", error: "fail", warn: "warn", pass: "pass" }[status] || "info";
  return s(
    "svg",
    { viewBox: "0 0 18 76", preserveAspectRatio: "none", "aria-hidden": "true" },
    Array.from({ length: 6 }, (_, i) => {
      const height = Math.max(4, Math.round(tall * (0.78 + rnd() * 0.22)));
      return s("rect", {
        x: i * 3 + 1,
        y: 76 - height,
        width: 2,
        height,
        fill: `var(--s-${tone})`,
        opacity: rnd() > 0.7 ? 0.62 : 1,
      });
    }),
  );
}

const slab = h("div", { class: "slab" }),
  caption = h("p", { class: "caption" }),
  streaks = new Map();

function say(c) {
  caption.replaceChildren(
    ...(c
      ? [h("strong", {}, c.name), h("span", {}, c.summary)]
      : [h("span", {}, "One streak per check. Taller means more serious.")]),
  );
}

// The numbers of a family, in a fixed order, so that you find them at the same place next time. A
// family without any shows the limit of its most serious result.
function figuresOf(g) {
  const named = checks
      .filter((c) => c.group === g)
      .flatMap((c) => c.figures.map(([value, words, ref, end]) => ({ c, value, words, ref, end }))),
    c = ranked.find((q) => q.group === g && q.gauges.length);
  if (named.length || !c) return named;
  const top = deciding(c)[0] || c.gauges[0];
  return [{ c, value: fmt(top.value, top.fmt), words: top.label, end: top.limit }];
}
// The limit without its explanation in brackets, which the widget has.
function figure({ c, value, words, ref, end }) {
  const said = h("span", {}, words),
    twice = checks.filter((q) => q.id === c.id).length > 1;
  explain([said], { byKey: false });
  return h(
    "button",
    { class: "figure", type: "button", onclick: () => go(c.key, "strip") },
    h("b", {}, value),
    said,
    twice && h("small", {}, c.name),
    ref != null && h("small", {}, `${BEFORE} ${ref}`),
    end && h("small", {}, end.split(" (")[0]),
  );
}

// There is room for one number per family, and for a few more in the families with many checks.
const spare = Math.max(0, Math.floor((1156 - 24 * (groups.length - 1)) / 150) - groups.length);
function vein(g) {
  const mine = ranked.filter((c) => c.group === g),
    places = 1 + Math.floor((spare * mine.length) / checks.length),
    figures = figuresOf(g).slice(0, places);
  const n = (...wanted) => mine.filter((c) => wanted.includes(c.status)).length;
  const tallies = [
    ["fail", n("fail", "error")],
    ["warn", n("warn")],
  ];
  for (const c of mine)
    streaks.set(
      c,
      h(
        "button",
        {
          class: "streak",
          type: "button",
          "aria-label": `${c.name}: ${WORD[c.status]}`,
          onclick: () => go(c.key, "strip"),
          onpointerenter: () => say(c),
          onpointerleave: () => say(current?.check),
          onfocus: () => say(c),
          onblur: () => say(current?.check),
        },
        streak(c.status, checks.indexOf(c) + 1),
      ),
    );
  const title = 9 * g.length + 40 * tallies.filter(([, k]) => k).length; // pixels
  return h(
    "div",
    {
      class: "vein",
      style: { "--n": mine.length, "--places": figures.length, "--title": `${title}px` },
    },
    h(
      "div",
      { class: "streaks" },
      mine.map((c) => streaks.get(c)),
    ),
    h(
      "h2",
      {},
      choice("family", g, { title: "Show only these" }, g),
      tallies.map(([status, k]) => k > 0 && h("span", {}, mark(status), k)),
    ),
    h("div", { class: "figures" }, figures.map(figure)),
  );
}

function strip() {
  slab.style.setProperty("--wide", clamp(900 / checks.length, 24, 46) + "px");
  if (groups.length > 4) slab.style.setProperty("--gap", "16px");
  slab.append(...groups.map(vein));
  slab.addEventListener(
    "keydown",
    arrows(() => [...slab.querySelectorAll(".streak")], true),
  );
  const filters = h(
    "div",
    { class: "filters", role: "group", "aria-label": "Result" },
    RESULTS.filter(([, , statuses]) => having(...statuses).length).map(([k, word]) =>
      choice("result", k, {}, k !== "all" && mark(k), `${word} `, h("b")),
    ),
  );
  return h("div", { class: "stone" }, slab, h("div", { class: "foot" }, caption, filters));
}
