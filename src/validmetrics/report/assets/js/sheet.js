// The sheet holds the widgets, in sections. Sections that need nothing are folded into one line.

const sheet = h("div", { class: "sheet" }),
  results = h("main", {}, groups.length > 1 && families, sheet);
const of = (list) => list.map((c) => widgets.get(c.key));
// ``first`` tells how many widgets a section shows before you ask for all of them. Sections that
// show none are folded into one line each.
const SECTIONS = [
  { title: "What needs attention", all: of(problems), first: Infinity, inTurn: true },
  { title: "Plots", all: plots, first: 0, cards: true },
  {
    title: "Features",
    all: features.map((f) => widgets.get("feature=" + f.name)),
    first: brief ? 0 : clamp(features.filter((f) => f.found.length).length, 6, 12),
    key: () => features.some((f) => f.data?.reference) && legend(PAIR),
  },
  { title: "More to explore", all: of(byArea(having("info"))), first: brief ? 0 : Infinity },
  { title: "Passed", all: of(byArea(having("pass"))), first: folding || brief ? 0 : Infinity },
  { title: "Skipped", all: of(byArea(having("skip"))), first: 0 },
].filter((q) => q.all.length);

function section(q) {
  const fitting = q.all.filter(fits),
    wanted = q.inTurn ? byCause(fitting) : fitting,
    n = leaders(wanted).length;
  if (!n) return null;
  const long = !narrowed() && wanted.length > q.first + 2,
    shown = long && !q.unfolded ? wanted.slice(0, q.first) : wanted;
  const start =
    q.inTurn &&
    n > 1 &&
    h(
      "button",
      { class: "start", type: "button", onclick: () => go(wanted[0].key, "step") },
      `Go through the ${n} problems`,
      chevron("right"),
    );
  q.button =
    long &&
    h(
      "button",
      {
        class: "unfold",
        type: "button",
        "aria-expanded": String(shown === wanted),
        onclick: () => unfold(q),
      },
      shown === wanted ? "Show less" : `Show all ${wanted.length}`,
      chevron(shown === wanted ? "up" : "down"),
    );
  q.stack = h(
    "div",
    { class: q.cards ? "cards" : "stack" },
    shown.map((w) => w.el),
  );
  q.el = h(
    "section",
    { class: "section" },
    h(
      "header",
      {},
      h(
        "h2",
        {},
        q.title,
        " ",
        h("small", {}, n < wanted.length ? `${n}, seen by ${wanted.length} checks` : n),
      ),
      q.key?.(),
      start,
      q.button,
    ),
    q.stack,
  );
  return q.el;
}

// One line for each section that is folded. It unfolds like a widget. The conditions come last.
function everythingElse() {
  const lots = SECTIONS.filter((q) => !q.first);
  if (!lots.length && !conditions) return null;
  const stack = h("div", { class: "stack" });
  for (const q of lots) {
    q.stack = stack;
    q.button = h(
      "button",
      {
        class: "lot",
        type: "button",
        "aria-expanded": String(Boolean(q.unfolded)),
        onclick: () => unfold(q),
      },
      q.cards ? chartIcon({ type: "dist" }) : mark(q.all[0].check?.status || "info", q.title),
      h("strong", {}, `${q.all.length} ${q.title.toLowerCase()}`),
      q.unfolded ? q.key?.() : h("span", { class: "clip" }, q.all.map((w) => w.name).join(", ")),
      chevron(q.unfolded ? "up" : "down"),
    );
    q.el = q.button;
    const content = q.unfolded ? q.all.map((w) => w.el) : [];
    stack.append(
      q.button,
      ...(q.cards && q.unfolded ? [h("div", { class: "cards" }, content)] : content),
    );
  }
  if (conditions) stack.append(conditions.el);
  const title = lots.length < SECTIONS.length ? "Everything else" : "Details";
  return h("section", { class: "section" }, h("header", {}, h("h2", {}, title)), stack);
}

function fillSheet() {
  finish();
  const parts = view.plots
    ? groups.map((g) => {
        const all = plots.filter((p) => p.check.group === g);
        return section({ title: g, all, first: Infinity, cards: true });
      })
    : narrowed()
      ? SECTIONS.map(section)
      : [...SECTIONS.filter((q) => q.first).map(section), everythingElse()];
  if (narrowed() && conditions && fits(conditions))
    parts.push(h("section", { class: "section" }, h("div", { class: "stack" }, conditions.el)));
  const there = parts.filter(Boolean);
  if (!there.length) there.push(h("p", { class: "empty" }, "Nothing matches."));
  sheet.replaceChildren(...there);
  opened().forEach((w) => w.el.isConnected && showWays(w));
}

function unfold(q) {
  const before = q.stack.offsetHeight;
  q.unfolded = !q.unfolded;
  if (!q.unfolded)
    for (const w of q.all.slice(q.first).filter((o) => o.open)) {
      setOpen(w, false);
      empty(w);
      if (current === w) current = null;
    }
  fillSheet();
  showPlace();
  slide(q.stack, before);
  q.button.focus({ preventScroll: true });
}

// Whatever was filtered, searched or folded, the widget you go to is there.
function reveal(w) {
  if (!fits(w)) show({});
  if (w.el.isConnected) return;
  SECTIONS.find((q) => q.all.includes(w)).unfolded = true;
  fillSheet();
}
