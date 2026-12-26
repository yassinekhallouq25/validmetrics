// What is shown: everything, or what fits the filters or a search.

const problems = ranked.filter(isProblem);
// With many checks, those that need nothing are folded away. In a notebook and on a phone, where
// pages get long, everything but the problems is.
const folding = checks.length > 14 && problems.length > 0 && !overTime,
  brief = compact || matchMedia("(max-width: 640px)").matches;

const RESULTS = [
  ["all", "All", RANK],
  ["fail", "Failed", ["fail", "error"]],
  ["warn", "Needs a look", ["warn"]],
  ["pass", "Passed", ["pass"]],
  ["info", "Information", ["info"]],
  ["skip", "Skipped", ["skip"]],
];
// A family is one of the groups. With ``plots``, the sheet shows small copies of all plots instead.
const EVERYTHING = { result: "all", family: null, query: "", plots: false };
let view = EVERYTHING;
const narrowed = () => Object.keys(view).some((k) => view[k] !== EVERYTHING[k]);
const conditions = widgets.get("conditions"); // undefined when nothing was judged

// The two filters work together: the failed checks of one family.
function among(c, { result, family } = view) {
  const [, , statuses] = RESULTS.find((q) => q[0] === result);
  return statuses.includes(c.status) && (family === null || c.group === family);
}
const judgedHere = () => judged.filter(({ c }) => among(c));
// Every word of the search has to be there, in any order.
const has = (words) => view.query.split(/[\s-]+/).every((word) => words.includes(word));
function fits(w) {
  if (w.block) return (view.plots || view.query !== "") && plotsHere().includes(w);
  if (view.plots || !has(w.words)) return false;
  if (w.check) return among(w.check);
  if (w === conditions) return judgedHere().length > 0;
  return view.result === "all" && view.family === null; // features belong to no family
}

function show(next) {
  view = { ...EVERYTHING, ...next };
  if (!view.query) find.value = "";
  if (conditions) {
    conditions.toggle.querySelector("small").textContent = judgedHere().length;
    if (conditions.open) fill(conditions);
  }
  fillSheet();
  fillList();
}

// For the controls. What they lead to begins in sight, and they stay where they are, also when it
// makes the page shorter.
function narrow(next) {
  const now = scrollY;
  show(next);
  if (compact) return;
  const top = scrollY + results.getBoundingClientRect().top,
    y = Math.max(0, Math.min(now, top - 10));
  results.style.minHeight = `${y + innerHeight - top}px`;
  scrollTo({ top: y, behavior: "instant" });
}

// A button of a filter. A second click takes the choice back. It counts the checks that it leads
// to, and is off when there are none.
const choices = [];
function choice(key, value, attrs, ...inside) {
  const onclick = () => {
    if (!view.plots) listing = "checks";
    narrow({ ...view, query: "", [key]: view[key] === value ? EVERYTHING[key] : value });
  };
  const el = h("button", { type: "button", onclick, ...attrs }, inside);
  choices.push({ el, key, value });
  return el;
}
function markChoices() {
  for (const { el, key, value } of choices) {
    const n = checks.filter((c) => among(c, { ...view, [key]: value })).length,
      on = view[key] === value,
      number = el.querySelector("b");
    if (number) number.textContent = n;
    el.setAttribute("aria-pressed", on);
    el.disabled = !n && !on;
  }
}
const families = h(
  "div",
  { class: "tabs", role: "group", "aria-label": "Check family" },
  choice("family", null, {}, "All families"),
  groups.map((g) => choice("family", g, {}, `${g} `, h("b"))),
);
