// All models on one page: what needs someone now, and how each number moved from batch to batch.
// The page asks for news on its own, and keeps what you have opened.

const SIGN = { alert: "fail", late: "warn", watch: "warn", fine: "pass", empty: "info" };
let state = data,
  told = "", // the state that the page shows, without the time
  asked = Date.now(), // when the last answer came
  silent = ""; // why there is no answer
const chosen = new Map(), // {model: the name of the batch that you clicked}
  unfolded = new Map(); // {model: whether you opened or folded it}

// ---- theme ----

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

// ---- the answer to "does anything need me?" ----

const many = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
function verdict() {
  const n = (status) => state.models.filter((m) => m.status === status).length,
    [alerts, late, watch] = [n("alert"), n("late"), n("watch")],
    judged = state.models.length - n("empty");
  if (!judged)
    return ["info", "No batch has come yet", "Check one with Monitor.check, and it shows up here."];
  const more = [
    late && `${late} ${late === 1 ? "waits" : "wait"} for a late batch`,
    watch && `${watch} failed once and ${watch === 1 ? "is" : "are"} being watched`,
  ].filter(Boolean);
  const rest = more.length ? `${more.join(", and ")}.` : "";
  if (alerts)
    return ["fail", `${many(alerts, "model")} need${alerts === 1 ? "s" : ""} someone now`, rest];
  if (late)
    return [
      "warn",
      `${many(late, "batch").replace("batchs", "batches")} should be here by now`,
      watch ? `${more[1]}.` : "",
    ];
  if (watch) return ["warn", "No alerts, but keep an eye on this", rest];
  return [
    "pass",
    judged === 1 ? "No alerts" : `No alerts in ${judged} models`,
    "Nothing needs you now.",
  ];
}

// ---- one model ----

function modelCard(m, few) {
  const open = unfolded.get(m.key) ?? (few || !["fine", "empty"].includes(m.status)),
    foldable = m.batches.length > 0;
  const head = h(
    "div",
    { class: "mhead" },
    mark(SIGN[m.status], m.said),
    h(
      "h2",
      {},
      foldable
        ? h(
            "button",
            {
              type: "button",
              "data-id": `${m.key}|fold`,
              "aria-expanded": String(open),
              onclick: () => {
                unfolded.set(m.key, !open);
                draw();
              },
            },
            m.name,
            chevron(open ? "up" : "down"),
          )
        : m.name,
    ),
    h("p", { class: "msaid" }, `${m.said}.`),
    m.batches.length > 0 && timeline(m),
  );
  return h(
    "article",
    { class: `model ${m.status}` },
    head,
    m.late && h("p", { class: "mlate" }, mark("warn"), h("span", {}, m.late)),
    m.notes.map((text) => h("p", { class: "note" }, text)),
    open &&
      foldable &&
      h(
        "div",
        { class: "mbody" },
        m.alerts.length > 0 && alertList(m),
        charts(m),
        batchOf(m),
        foot(m),
      ),
  );
}

function alertList(m) {
  const row = (a) =>
    h(
      "li",
      {},
      h("strong", {}, a.name),
      h(
        "small",
        {},
        a.failures > 1 ? `${a.failures} failures since ${a.since}` : `since ${a.since}`,
      ),
      h("p", {}, a.text),
      a.why && h("p", { class: "why" }, a.why),
    );
  return h(
    "section",
    { class: "alerts" },
    h("h3", {}, m.alerts.length === 1 ? "Open alert" : "Open alerts"),
    h("ul", {}, m.alerts.map(row)),
  );
}

// One sign per batch, the oldest first. A click shows what was found in it.
const shownBatch = (m) => m.batches.find((b) => b.name === chosen.get(m.key)) || m.batches.at(-1);
function timeline(m) {
  const now = shownBatch(m);
  const sign = (b) =>
    hover(
      h(
        "button",
        {
          type: "button",
          class: `batch ${b.status}`,
          "data-id": `${m.key}|${b.name}`,
          "aria-pressed": String(b === now && unfolded.get(m.key) !== false),
          "aria-label": `${b.name}: ${WORD[b.status]}`,
          onclick: () => {
            chosen.set(m.key, b === m.batches.at(-1) ? undefined : b.name);
            unfolded.set(m.key, true);
            draw();
          },
        },
        mark(b.status),
      ),
      [b.name, WORD[b.status], ...b.new.map((name) => `New alert: ${name}`)].join("\n"),
    );
  return h(
    "div",
    { class: "timeline", role: "group", "aria-label": "Batches" },
    m.batches.map(sign),
  );
}

function batchOf(m) {
  const b = shownBatch(m),
    last = b === m.batches.at(-1);
  const facts = [b.rows && `${b.rows} rows`, `${b.passed} passed`, b.tags]
    .filter(Boolean)
    .join(", ");
  return h(
    "section",
    { class: "found" },
    h("h3", {}, `${last ? "Latest batch" : "Batch"}: ${b.date}`, h("small", {}, facts)),
    b.new.length > 0 && h("p", { class: "news" }, `New alert: ${b.new.join(", ")}.`),
    b.ended.length > 0 && h("p", { class: "news" }, `Fine again: ${b.ended.join(", ")}.`),
    b.found.length
      ? h(
          "ul",
          {},
          b.found.map((f) =>
            h("li", {}, mark(f.status), h("strong", {}, f.name), h("span", {}, f.text)),
          ),
        )
      : h("p", {}, "No problems were found in it."),
  );
}

function foot(m) {
  return h(
    "div",
    { class: "mfoot" },
    h(
      "dl",
      { class: "facts" },
      m.facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))),
    ),
    state.refresh &&
      h(
        "a",
        { class: "link", href: `trends?model=${encodeURIComponent(m.key)}`, target: "_blank" },
        "All numbers over time",
      ),
  );
}

// ---- charts ----

const W = 280,
  H = 74;
function charts(m) {
  if (!m.charts.length) return null;
  const key = (kind, text) => h("span", {}, h("i", { class: kind }), text);
  return h(
    "section",
    {},
    h(
      "h3",
      {},
      "From batch to batch",
      h(
        "small",
        { class: "keys" },
        key("cur", "Batches"),
        m.charts.some((c) => c.reference) && key("ref", "Reference"),
        m.charts.some((c) => c.limit?.at != null) && key("limit", "Limit"),
      ),
    ),
    h("div", { class: "numbers" }, m.charts.map(number)),
  );
}
function number(c) {
  const last = c.statuses.at(-1);
  return h(
    "figure",
    {},
    h(
      "figcaption",
      {},
      h("span", {}, c.title),
      h("b", {}, ["fail", "warn"].includes(last) && mark(last), c.latest),
    ),
    lines(c),
    h("small", {}, c.limit ? c.limit.text : "No limit"),
  );
}
function lines(c) {
  const all = [...c.values, ...(c.reference || []), c.limit?.at].filter((v) => v != null),
    low = Math.min(...all),
    top = Math.max(...all),
    from = low >= 0 && low < top * 0.7 ? 0 : low, // bars and lines begin at 0 where that is near
    room = top - from || Math.abs(top) || 1,
    n = c.values.length;
  const x = (i) => (n > 1 ? 6 + ((W - 12) * i) / (n - 1) : W / 2),
    y = (v) => H - 6 - ((H - 12) * (v - from)) / room;
  const path = (values) => {
    let pen = "M";
    return values
      .map((v, i) => {
        if (v == null) return (pen = "M") && "";
        const step = `${pen}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
        pen = "L";
        return step;
      })
      .join("");
  };
  const cross = s("line", { class: "cross", y1: 0, y2: H, visibility: "hidden" });
  const svg = s(
    "svg",
    { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${c.title}, latest ${c.latest}` },
    s("line", { class: "base", x1: 0, x2: W, y1: H - 0.5, y2: H - 0.5 }),
    c.limit?.at != null &&
      s("line", { class: "limit", x1: 0, x2: W, y1: y(c.limit.at), y2: y(c.limit.at) }),
    c.reference && s("path", { class: "ref", d: path(c.reference) }),
    s("path", { class: "cur", d: path(c.values) }),
    cross,
    c.values.map(
      (v, i) =>
        v != null &&
        (["fail", "warn"].includes(c.statuses[i]) || i === n - 1 || n === 1) &&
        s("circle", { class: `dot ${c.statuses[i] || ""}`, cx: x(i), cy: y(v), r: 4 }),
    ),
  );
  hover(svg, (e) => {
    const { left, width } = svg.getBoundingClientRect(),
      i = clamp(
        Math.round((((e.clientX - left) / width) * W - 6) / ((W - 12) / Math.max(1, n - 1))),
        0,
        n - 1,
      );
    cross.setAttribute("x1", x(i));
    cross.setAttribute("x2", x(i));
    cross.setAttribute("visibility", "visible");
    const ref = c.reference?.[i];
    return [
      c.names[i],
      `${c.title}: ${c.texts[i] ?? "n/a"}`,
      ref != null && `Reference: ${fmt(ref, c.fmt)}`,
      c.limit?.text,
    ]
      .filter(Boolean)
      .join("\n");
  });
  svg.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
  return svg;
}

// ---- the page ----

const live = h("p", { class: "live", role: "status" }),
  banner = h("div"),
  cards = h("main", { class: "models" });
app.append(
  h(
    "header",
    { class: "top" },
    h("div", {}, h("h1", {}, state.title), live),
    h("div", { class: "corner" }, themeButton),
  ),
  banner,
  cards,
);

function draw() {
  const here = document.activeElement?.dataset?.id,
    [status, said, more] = verdict(),
    alerts = state.models.filter((m) => m.status === "alert").length;
  document.title = (alerts ? `(${alerts}) ` : "") + state.title;
  banner.className = `verdict ${status}`;
  banner.replaceChildren(
    mark(status),
    h("p", {}, h("strong", {}, `${said}.`)),
    h("p", { class: "lead" }, more),
  );
  hideTip();
  cards.replaceChildren(...state.models.map((m) => modelCard(m, state.models.length < 4)));
  for (const line of cards.querySelectorAll(".timeline")) line.scrollLeft = line.scrollWidth;
  if (here) [...cards.querySelectorAll("[data-id]")].find((el) => el.dataset.id === here)?.focus();
}

function ago(ms) {
  const s = Math.round(ms / 1000);
  return s < 5 ? "just now" : s < 90 ? `${s} seconds ago` : `${Math.round(s / 60)} minutes ago`;
}
function clock() {
  const at = new Date(state.at).toLocaleString();
  live.className = `live ${!state.refresh ? "" : silent ? "lost" : "on"}`;
  live.textContent = !state.refresh
    ? `As of ${at}. This page does not change.`
    : silent
      ? `${silent} What you see is from ${at}.`
      : `Live. Checked ${ago(Date.now() - asked)}.`;
}

function take(next) {
  state = { ...next, refresh: state.refresh };
  const { at, ...rest } = next;
  const text = JSON.stringify(rest);
  if (text !== told) {
    told = text;
    draw();
  }
}
async function ask() {
  try {
    const answer = await fetch("state", { cache: "no-store" });
    const next = await answer.json();
    if (next.error) throw new Error(next.error);
    silent = "";
    asked = Date.now();
    take(next);
  } catch (e) {
    silent = e instanceof TypeError ? "The dashboard does not answer." : `${e.message}.`;
  }
  clock();
}

take((({ refresh, ...rest }) => rest)(data));
clock();
if (state.refresh) {
  setInterval(ask, state.refresh * 1000);
  setInterval(clock, 5000);
  // A page in the background is slowed down by the browser, so it asks when you come back.
  document.addEventListener("visibilitychange", () => document.hidden || ask());
}
