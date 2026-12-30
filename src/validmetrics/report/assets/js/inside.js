// What an open widget shows: everything behind the finding of a check, or known about a feature.

// ---- what the report holds ----

const checks = data.checks,
  multi = checks.length > 1,
  compact = data.compact,
  overTime = data.mode === "history";
const groups = [...new Set(checks.map((c) => c.group))];
const having = (...wanted) => ranked.filter((c) => wanted.includes(c.status));
const PROBLEM = ["fail", "error", "warn"];
const isProblem = (c) => PROBLEM.includes(c.status);
// The conditions that decided the result. One that could not be tested makes a problem too.
const deciding = (c) => {
  const same = c.gauges.filter((g) => g.status === c.status);
  return same.length || !isProblem(c) ? same : c.gauges.filter((g) => g.status === "skip");
};
const ranked = [...checks].sort(
  (a, b) => RANK.indexOf(a.status) - RANK.indexOf(b.status) || b.weight - a.weight,
);
const judged = ranked
  .flatMap((c) => c.gauges.map((g) => ({ c, g })))
  .sort((a, b) => RANK.indexOf(a.g.status) - RANK.indexOf(b.g.status));
// Its address can be another one, see ``c.key``.
const checkCalled = (id) => checks.find((c) => c.id === id);
const byArea = (list) => groups.flatMap((g) => list.filter((c) => c.group === g));
const features = Object.entries(multi ? data.features : {})
  .map(([name, f]) => {
    const bad = f.notes.filter((n) => n.bad),
      failed = bad.some((n) => checkCalled(n.check).status === "fail");
    return {
      name,
      ...f,
      found: [...new Set(bad.map((n) => n.name))],
      worst: failed ? "fail" : bad.length ? "warn" : "none",
    };
  })
  .sort((a, b) => b.found.length - a.found.length);
const KIND = { num: "Number", cat: "Category", text: "Text", date: "Date" };

// ---- inside an open widget ----

function insideCheck(c) {
  return [
    c.question && h("p", { class: "question" }, c.question),
    whatToDo(c),
    conditionsOf(c),
    overTime ? [c.blocks.slice(0, 1).map(block), trends(c.blocks.slice(1))] : c.blocks.map(block),
    fineAsItIs(c),
    relatedTo(c),
    c.detail && h("details", {}, h("summary", {}, "Show the error"), h("pre", {}, c.detail)),
    c.metrics.length > 0 &&
      h(
        "details",
        {},
        h("summary", {}, "Show all numbers"),
        h(
          "div",
          { class: "scroll tall" },
          h(
            "table",
            {},
            h(
              "tbody",
              {},
              c.metrics.map(([k, v]) =>
                h("tr", {}, h("th", { scope: "row" }, k), h("td", { class: "n" }, v)),
              ),
            ),
          ),
        ),
      ),
  ];
}

const yours = data.alone ? "your data" : NOW === "Current" ? "your current data" : NOW;
function whatToDo(c) {
  if (!["fail", "warn"].includes(c.status) || !(c.why || c.advice || c.fix)) return null;
  return h(
    "div",
    { class: "advice" },
    c.why && [h("h4", {}, "Why it matters"), h("p", {}, c.why)],
    (c.advice || c.fix) && h("h4", {}, "What to do"),
    c.advice && h("p", {}, c.advice),
    c.fix && codeBox(`In code, with ${yours} as df:`, c.fix),
  );
}
// For who has seen it all and doesn't mind.
function fineAsItIs(c) {
  if (!["fail", "warn"].includes(c.status) || !c.accept || !c.gauges.length) return null;
  const again = `Then move the limit and run ${multi ? "the suite" : "it"} again:`;
  return h("div", { class: "block" }, h("h4", {}, "Fine as it is?"), codeBox(again, c.accept));
}

// The other problems of the features that this check has a problem with.
function relatedTo(c) {
  const found = (multi ? c.related : [])
    .map(([id, names]) => [checkCalled(id), names])
    .filter(([other]) => isProblem(other))
    .sort((a, b) => ranked.indexOf(a[0]) - ranked.indexOf(b[0]));
  if (!found.length) return null;
  const row = ([other, names]) =>
    h(
      "button",
      { class: "row", type: "button", onclick: () => go(other.key, "link") },
      mark(other.status),
      h("span", { class: "rname" }, other.name),
      h("span", { class: "rtext" }, some(names)),
    );
  return h(
    "div",
    { class: "block" },
    h("h4", {}, "Problems with the same features"),
    h("div", { class: "rows" }, found.map(row)),
  );
}
const some = (names) =>
  names.length > 4
    ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more`
    : names.join(", ");

// What the check compares, at which value it warns or fails, and how far away that is.
function conditionsOf(c) {
  if (c.gauges.length)
    return h(
      "div",
      { class: "block" },
      h("h4", {}, c.gauges.length > 1 ? "Conditions" : "Condition"),
      h("div", { class: "gauges" }, c.gauges.map(gauge)),
    );
  if (c.accept)
    return h(
      "div",
      { class: "block" },
      h("h4", {}, "Condition"),
      codeBox("There is none yet. Say how good is good enough, such as:", c.accept),
    );
  const none = "No condition was tested, so this check neither passed nor failed.";
  return c.status === "info" && h("p", { class: "note" }, `${none} Set one with expect().`);
}

// The conditions of all checks in one table, the most serious result first. It follows the filters.
function allConditions() {
  const rows = judgedHere().map(({ c, g }) =>
    h(
      "tr",
      {},
      h("td", {}, mark(g.status)),
      h(
        "td",
        {},
        h("button", { class: "link", type: "button", onclick: () => go(c.key, "link") }, c.name),
      ),
      h("td", {}, g.label, h("code", {}, g.metric)),
      h("td", { class: "n" }, fmt(g.value, g.fmt)),
      h("td", {}, limitsOf(g)),
    ),
  );
  const heads = ["Result", "Check", "What is measured", "Found", "Condition"];
  const names = (status) =>
    having(status)
      .filter((c) => among(c))
      .map((c) => c.name)
      .join(", ");
  return [
    h(
      "table",
      { class: "conditions" },
      h(
        "thead",
        {},
        h(
          "tr",
          {},
          heads.map((t) => h("th", { scope: "col", class: t === "Found" && "n" }, t)),
        ),
      ),
      h("tbody", {}, rows),
    ),
    names("error") && h("p", { class: "note" }, `Could not run: ${names("error")}.`),
    names("info") &&
      h("p", { class: "note" }, `For information, no condition tested: ${names("info")}.`),
    names("skip") && h("p", { class: "note" }, `Skipped: ${names("skip")}.`),
    h(
      "p",
      { class: "note" },
      "To set your own limit, name the metric in expect():",
      h("code", {}, 'suite["FeatureDrift"].expect("drifted_share", vm.lt(0.2))'),
    ),
  ];
}

function trends(blocks) {
  const box = h("div", { class: "duo" }, blocks.slice(0, 4).map(block)),
    rest = blocks.slice(4);
  return [
    box,
    rest.length > 0 &&
      h(
        "button",
        {
          class: "link more",
          type: "button",
          onclick: (e) => {
            box.append(...rest.map(block));
            e.currentTarget.remove();
          },
        },
        `Show ${rest.length} more`,
      ),
  ];
}

function insideFeature(f) {
  const chart = f.data && distView(f.data);
  return [
    f.notes.length > 0 &&
      h(
        "div",
        { class: "block" },
        h("h4", {}, "What the checks found"),
        h("div", { class: "rows" }, f.notes.map(noteRow)),
      ),
    chart &&
      h(
        "div",
        { class: "block" },
        h("h4", {}, f.kind === "text" ? "Length of the texts" : "Distribution"),
        chart.node,
      ),
    h(
      "div",
      { class: "duo" },
      f.label && block(labelChart(f.label)),
      f.time &&
        block({
          type: "line",
          title: f.time.title,
          y_fmt: f.time.fmt,
          x_labels: f.time.x_labels,
          series: sides(f.time),
        }),
    ),
  ];
}

function noteRow(n) {
  const { status, key } = checkCalled(n.check);
  return h(
    "button",
    { class: "row", type: "button", onclick: () => go(key, "link") },
    mark(n.bad ? (status === "fail" ? "fail" : "warn") : "info", n.bad ? "Problem" : "Information"),
    h("span", { class: "rname" }, n.name),
    h("span", { class: "rtext" }, n.text),
  );
}

const sides = (q) =>
  ["current", "reference"]
    .filter((k) => q[k] && q[k].length)
    .map((k) => ({ name: nameOf(k), role: k, points: q[k] }));
function labelChart(q) {
  if (q.kind === "num")
    return { type: "line", title: q.title, y_fmt: q.fmt, x_fmt: "num", series: sides(q) };
  const both = q.reference != null;
  return {
    type: "bars",
    title: q.title,
    fmt: q.fmt,
    legend: both,
    items: q.labels
      .map((l, i) => ({ label: l, value: q.current[i], ...(both ? { ref: q.reference[i] } : {}) }))
      .filter((i) => i.value != null),
  };
}
