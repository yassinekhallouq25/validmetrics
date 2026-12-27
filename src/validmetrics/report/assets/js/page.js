// Puts the page together: the heading, the overview, the list and the sheet.

function verdict() {
  const n = (...wanted) => having(...wanted).length;
  if (!n(...PROBLEM, "pass")) return "Nothing was judged.";
  const said = [
    [n("fail"), "failed"],
    [n("error"), "could not run"],
    [n("warn"), n("warn") === 1 ? "needs a look" : "need a look"],
    [n("pass"), "passed"],
    [n("skip"), "skipped"],
  ].filter((q) => q[0]);
  const text = said.map(([k, w]) => `${k} ${w}`).join(", ");
  return (overTime ? "Latest run: " : "") + text.replace(/, ([^,]*)$/, " and $1") + ".";
}

// The summary comes in parts: plain text, and names with the check or the feature they lead to.
function told(part) {
  if (typeof part === "string") return part;
  const [name, to] = part,
    key = checkCalled(to)?.key ?? to;
  return widgets.has(key)
    ? h("button", { class: "link", type: "button", onclick: () => go(key, "strip") }, name)
    : name;
}

function heading() {
  const fine = !problems.length && having("pass").length > 0,
    calm = having("skip").length
      ? "The skipped ones say what they need."
      : "Nothing needs your attention.";
  return h(
    "div",
    {},
    h("h1", {}, data.title),
    h(
      "p",
      { class: "lead" },
      h("strong", {}, verdict()),
      " ",
      data.story.length ? data.story.map(told) : fine && calm,
    ),
    h(
      "dl",
      { class: "facts" },
      data.facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))),
    ),
    data.doubts.map((text) => h("p", { class: "note" }, text)),
  );
}

// The logo without its name: a V on the scale that every check has.
const logo = () =>
  s(
    "svg",
    { class: "logo", viewBox: "0 0 64 64", role: "img", "aria-label": "Made with validmetrics" },
    s("path", { class: "v", d: "M9 5h12l11 23.5L43 5h12L36.5 43h-9z" }),
    [
      ["fail", 2, 10],
      ["warn", 14, 12],
      ["pass", 28, 34],
    ].map(([kind, x, width]) => s("rect", { class: kind, x, y: 49, width, height: 10, rx: 2 })),
  );

const top = () =>
  h("header", { class: "top" }, heading(), h("div", { class: "corner" }, logo(), themeButton));

function buildPage() {
  const to = (key) => () => go(key, "list");
  addPart("", to(""), streaksIcon(), "Overview");
  addPart(ALL_PLOTS, to(ALL_PLOTS), plotsIcon(), "All plots");
  if (conditions) addPart(conditions.key, to(conditions.key), limitsSign(), conditions.name);
  SECTIONS.filter((q) => !q.inTurn).forEach(addSection);
  for (const c of checks) addItem(c.key, to(c.key), h("span", {}, c.name));
  for (const p of plots)
    addItem(p, p.el.click.bind(p.el), picture(chartIcon(p.block)), h("span", {}, p.name));
  for (const { name } of features) {
    const f = widgets.get("feature=" + name);
    addItem(
      f.key,
      to(f.key),
      picture(tally(f.feature)),
      h("span", { class: "clip", title: name }, name),
    );
  }
  list.addEventListener(
    "keydown",
    arrows(() => [...list.querySelectorAll(".item")]),
  );
  const kinds = tabs.size > 1 && h("div", { class: "tabs" }, [...tabs.values()]),
    side = h("div", { class: "side" }, kinds, list, KEYS);
  app.append(top(), strip(), h("div", { class: "panes" }, side, results), toList);
  // Where there is no room for the list, the search stands above the results.
  const slim = matchMedia("(max-width: 980px)");
  const placeSearch = () => (compact || slim.matches ? results.prepend(find) : list.before(find));
  placeSearch();
  slim.addEventListener("change", placeSearch);
  show({});
  showPlace();
  addEventListener("scroll", follow, { passive: true });
  addEventListener("resize", () => moveThumb(true));
  addEventListener("keydown", onKey);
  if (compact) return;
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  if (widgets.has(fromAddress()) || (fromAddress() === ALL_PLOTS && plots.length)) {
    go(fromAddress(), "address");
    finish();
  }
  addEventListener("popstate", () => go(fromAddress(), "address"));
}

root.classList.toggle("compact", compact);
if (multi) buildPage();
else if (!checks.length)
  app.append(top()); // no check fits the data, and the heading says why
else {
  // A report of one check is one open widget.
  const [w] = widgets.values();
  w.toggle.disabled = true;
  setOpen(w, true);
  fill(w);
  app.append(h("div", { class: "alone" }, w.el));
}

// In a notebook the frame grows with the page, so there is no scrolling inside scrolling.
if (compact) {
  try {
    const frame = window.frameElement;
    if (frame)
      new ResizeObserver(() => {
        frame.style.height = Math.ceil(app.getBoundingClientRect().height) + 2 + "px";
      }).observe(app);
  } catch {
    /* the notebook isolates its output: the frame keeps its height and scrolls */
  }
}
