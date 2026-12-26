// The list beside the sheet leads to each widget, and shows where you are.

const list = h("nav", { class: "list", "aria-label": "Results" }),
  thumb = h("div", { class: "thumb", "aria-hidden": "true" }),
  items = new Map(), // the button for each address or plot, and "" for the overview
  unfolded = new Set(); // groups that show all of their checks
let listing = "checks"; // or "features", or "plots"

function addItem(key, onclick, ...inside) {
  items.set(key, h("button", { class: "item", type: "button", onclick }, inside));
}

function fillList() {
  const searching = view.query !== "",
    shown = searching || listing === "checks" ? ranked.filter((c) => fits(widgets.get(c.key))) : [],
    named = searching || listing === "features" ? features : [],
    found = named.filter((f) => has(widgets.get("feature=" + f.name).words)),
    drawn = searching || listing === "plots" ? plotsHere() : [];
  const parts = [thumb];
  if (listing === "checks" && !narrowed()) parts.push(items.get(""));
  if (listing === "plots" && !searching) parts.push(items.get(ALL_PLOTS));
  if (conditions && (searching || listing === "checks") && fits(conditions))
    parts.push(items.get(conditions.key));
  for (const g of groups) {
    const mine = shown.filter((c) => c.group === g);
    if (!mine.length) continue;
    const quiet = folding && !narrowed() ? mine.filter((c) => !isProblem(c)) : [];
    const open = unfolded.has(g),
      seen = open ? mine : mine.filter((c) => !quiet.includes(c));
    parts.push(h("h2", {}, g), ...seen.map((c) => items.get(c.key)));
    if (quiet.length) parts.push(foldButton(g, quiet, open));
  }
  for (const g of searching ? ["Plots"] : groups) {
    const mine = searching ? drawn : drawn.filter((p) => p.check.group === g);
    if (mine.length) parts.push(h("h2", {}, g), ...mine.map((p) => items.get(p)));
  }
  if (found.length) {
    parts.push(searching ? h("h2", {}, "Features") : h("div", { class: "gap" }));
    parts.push(...found.map((f) => items.get("feature=" + f.name)));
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

function foldButton(g, quiet, open) {
  const count = (status) => quiet.filter((c) => c.status === status).length,
    [passed, info, skipped] = ["pass", "info", "skip"].map(count);
  const what = [
    passed && `${passed} passed`,
    info && `${info} for information`,
    skipped && `${skipped} skipped`,
  ].filter(Boolean);
  const inOnePiece = (part) => part.replaceAll(" ", "\u00a0"); // a line only ends between them
  return h(
    "button",
    {
      class: "foldline",
      type: "button",
      "data-of": g,
      "aria-expanded": String(open),
      onclick: () => {
        if (open) unfolded.delete(g);
        else unfolded.add(g);
        fillList();
        list.querySelector(`.foldline[data-of="${CSS.escape(g)}"]`).focus();
      },
    },
    chevron(open ? "up" : "down"),
    open ? "Show less" : what.map(inOnePiece).join(", "),
  );
}

function here() {
  const plot = plotShown && items.get(plotShown);
  if (plot && (listing === "plots" || plot.isConnected)) return plot;
  return items.get(current ? current.key : view.plots ? ALL_PLOTS : "");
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

// Mark the widget opened last in the strip and in the list, which unfolds for it.
function showPlace() {
  if (!multi) return;
  const check = current && current.check;
  for (const w of opened()) w.pager.replaceChildren(...pagerOf(w));
  streaks.forEach((el, c) => el.setAttribute("aria-current", c === check));
  slab.classList.toggle("picked", Boolean(check));
  say(check);
  if (!here().isConnected) {
    listing = current && current.feature ? "features" : "checks";
    if (check && !isProblem(check)) unfolded.add(check.group);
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
