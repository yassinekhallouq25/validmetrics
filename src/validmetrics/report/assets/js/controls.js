// Theme, search and keys.

const themeButton = h("button", {
  class: "theme",
  type: "button",
  onclick: () => setTheme(root.dataset.theme === "dark" ? "light" : "dark"),
});
function setTheme(t) {
  root.dataset.theme = t;
  themeButton.textContent = t === "dark" ? "Light" : "Dark";
  themeButton.setAttribute("aria-label", `Switch to the ${t === "dark" ? "light" : "dark"} theme`);
}
setTheme(matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

const find = h("input", {
  class: "find",
  type: "search",
  placeholder: features.length ? "Search checks, plots, features" : "Search checks and plots",
  "aria-label": "Search",
  oninput: () => narrow({ query: find.value.trim().toLowerCase() }),
  onkeydown: (e) => {
    if (e.key === "Enter" && view.query) goToBest();
  },
});
// The first result that has the words in its name, or else the first plot of that kind.
function goToBest() {
  const shown = [...sheet.querySelectorAll(".widget")].map(widgetOf),
    named = (o) => has(o.name.toLowerCase());
  const best =
    [...shown, ...plotsHere()].find(named) || plotsHere().find((p) => has(p.words)) || shown[0];
  if (best?.block) best.el.click();
  else if (best) go(best.key, "list");
}

const tabs = new Map(
  [
    ["checks", "Checks", checks.length],
    ["plots", "Plots", plots.length],
    ["features", "Features", features.length],
  ]
    .filter(([, , n]) => n)
    .map(([k, word, n]) => [
      k,
      h(
        "button",
        {
          type: "button",
          onclick: () => {
            if (k === "plots") return showPlots();
            const left = view.plots;
            listing = k;
            show({});
            if (left) remember("push"); // the address was that of the plots
          },
        },
        `${word} `,
        h("small", {}, n),
      ),
    ]),
);

// The arrow keys go from the open widget to its neighbors, or into the first one.
function walk(by) {
  const all = current
    ? beside(current)
    : [...sheet.querySelectorAll(".stack > .widget")].map(widgetOf);
  const to = all[current ? all.indexOf(current) + by : 0];
  if (to && (current || by > 0)) go(to.key, "step");
}
function onKey(e) {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.target.matches?.("input, textarea, select")) return;
  if (e.key === "/") {
    e.preventDefault();
    find.focus();
  }
  const sideways = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (sideways && !e.target.matches?.(".scroll")) walk(sideways); // a wide table scrolls instead
  if (e.key !== "Escape") return;
  if (!tip.hidden) hideTip();
  else if (current) press(current);
  else if (view.plots) go("", "list");
  else if (narrowed()) narrow({});
}

const KEYS = h(
  "p",
  { class: "keys" },
  [
    ["search", "/"],
    ["browse", "←", "→"],
    ["close", "Esc"],
  ].map(([does, ...keys]) =>
    h(
      "span",
      {},
      keys.map((key) => h("kbd", {}, key)),
      does,
    ),
  ),
);
