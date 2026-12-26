// All plots: a small copy of each, which leads to the plot in its widget.

const ALL_PLOTS = "all-plots"; // the address
const plots = overTime
  ? []
  : byArea(checks).flatMap((c) => plotsIn(c.blocks).map((b) => plotOf(c, b)));
function plotOf(check, block) {
  const plot = { check, block, name: block.title, words: wordsOf(wordsOfPlot(block)) };
  plot.el = h(
    "button",
    { class: "card", type: "button", onclick: () => go(check.key, "plot", plot) },
    h("div", { class: "copy-of" }, copyOf(block)),
    h("strong", {}, plot.name),
    h("span", {}, mark(check.status), check.name),
  );
  return plot;
}
// Those of the checks in view. A search finds them by their own words, or else by those of the check.
function plotsHere() {
  const all = plots.filter((p) => among(p.check)),
    own = all.filter((p) => has(p.words));
  return own.length ? own : all.filter((p) => has(widgets.get(p.check.key).words));
}
function showPlots(from) {
  for (const w of opened()) {
    setOpen(w, false);
    empty(w);
  }
  current = plotShown = null;
  listing = "plots";
  const now = scrollY;
  show({ plots: true });
  const top = scrollY + results.getBoundingClientRect().top - 10;
  if (from !== "address") remember("push");
  if (now > top) scrollTo({ top, behavior: "instant" });
  showPlace();
}
