// Draws the blocks that display/blocks.py describes. ``draw`` has one entry per type.

// One line for each limit. The one that was broken stands out.
const limitsOf = (g) =>
  g.limits.map((t) => h("div", { class: g.status !== "pass" && t === g.limit && "broken" }, t));

// Limits drawn as a strip with the value on it, so distance to the limit is visible.
function gauge(g) {
  const head = h(
    "div",
    { class: "ghead" },
    mark(g.status),
    h("span", {}, g.label),
    h("strong", {}, fmt(g.value, g.fmt)),
  );
  if (!g.zones)
    return h("div", { class: "gauge plain" }, head, h("div", { class: "note" }, limitsOf(g)));
  return h(
    "div",
    { class: "gauge" },
    head,
    h("div", {}, track(g), h("div", { class: "note" }, limitsOf(g))),
  );
}

function track(g) {
  const at = (v) => clamp(((v - g.low) / (g.high - g.low)) * 100, 0, 100) + "%";
  return hover(
    h(
      "div",
      { class: "gtrack", role: "img", "aria-label": g.limits.join(". ") },
      g.zones.map((z) =>
        h("i", {
          class: z.status,
          style: { left: at(z.from), width: `calc(${at(z.to)} - ${at(z.from)})` },
        }),
      ),
      g.ref != null && h("u", { style: { left: at(g.ref) } }),
      h("b", { class: g.status, style: { left: at(g.value) } }),
    ),
    `${g.label} ${fmt(g.value, g.fmt)}` +
      (g.ref != null ? `\n${BEFORE} ${fmt(g.ref, g.fmt)}` : "") +
      `\n${g.limits.join("\n")}`,
  );
}

const drawnAt = new WeakMap(); // where each block stands on the page
function block(b) {
  const el = h(
    "div",
    { class: "block" },
    b.title && h("h4", {}, b.title, b.total && h("small", {}, count(b.total))),
    draw[b.type](b),
    b.note && h("p", { class: "note" }, b.note),
  );
  drawnAt.set(b, el);
  return el;
}

// The value of a bar as long as its track. Shares and scores that come close to 1 are parts of it.
function fullLength({ items, line, fmt: kind }) {
  const all = items.flatMap((i) => [i.value, i.ref, i.high]).map((v) => Math.abs(v ?? 0)),
    top = Math.max(...all, line ?? 0, 1e-12);
  return ["pct", "score"].includes(kind) && top > 0.6 ? Math.max(1, top) : top * 1.04;
}

const draw = {
  text: (b) => h("p", {}, b.body),

  stats: (b) =>
    h(
      "div",
      { class: "stats" },
      b.items.map((i) =>
        h(
          "div",
          {},
          h("div", { class: "l" }, i.label),
          h(
            "div",
            { class: "v" },
            fmt(i.value, i.fmt),
            i.error > 0 &&
              h(
                "small",
                { title: "The true value probably lies within this distance" },
                " ± " + fmt(i.error, i.fmt),
              ),
          ),
          i.ref != null && h("div", { class: "r" }, `${BEFORE} ${fmt(i.ref, i.fmt)}`),
        ),
      ),
    ),

  bars(b) {
    const max = b.max ?? fullLength(b);
    const wide = (v) => clamp((Math.abs(v ?? 0) / max) * 100, 0, 100) + "%";
    const grow = [];
    const bar = (v, cls) => {
      const el = h("b", { class: cls });
      grow.push([el, wide(v)]);
      return el;
    };
    const box = h(
      "div",
      { class: "hbars" },
      b.items.map((i) => [
        h("div", { class: "lab" }, b.features ? featureLink(i.label) : i.label),
        hover(
          h(
            "div",
            { class: "track" },
            bar(i.value, i.flag ? "flag" : i.muted ? "muted" : ""),
            i.ref != null && bar(i.ref, "ref"),
            i.low != null &&
              h("s", {
                style: { left: wide(i.low), width: `calc(${wide(i.high)} - ${wide(i.low)})` },
              }),
            b.line != null && h("u", { style: { left: wide(b.line) } }),
          ),
          barTip(i, b.fmt, b.names),
        ),
        h("div", { class: "val" }, fmt(i.value, b.fmt)),
      ]),
    );
    const set = () =>
      grow.forEach(([el, w]) => {
        el.style.width = w;
      });
    if (calm.matches) set();
    else requestAnimationFrame(() => requestAnimationFrame(set));
    const key = [];
    const [now, before] = b.names || [NOW, BEFORE];
    if (b.legend) key.push([now, "var(--cur)"], [before, "var(--ref)"]);
    if (b.items.some((i) => i.flag))
      key.push([b.legend ? `${now}, outside the limit` : "Outside the limit", "var(--fail)"]);
    return [
      key.length > 0 && legend(key),
      box,
      b.line != null &&
        h("p", { class: "note" }, `Dashed line: ${b.line_label} ${fmt(b.line, b.fmt)}.`),
    ];
  },

  dist: (b) => [distView(b.data).node],

  explorer(b) {
    const view = distView(b.items[0].data),
      title = h("div", { class: "shown" }),
      sub = h("p", { class: "note" });
    // Linear up to the limit, then compressed, so that 4x and 40x can still be told apart.
    const most = Math.max(3, ...b.items.map((i) => i.strength));
    const reach = (v) => (v <= 1 ? v * 40 : 40 + (60 * Math.log(v)) / Math.log(most));
    const picks = b.items.map((it, k) =>
      h(
        "button",
        {
          class: "pick" + (it.flag ? " flag" : ""),
          type: "button",
          onclick: () => choose(k),
        },
        h("span", { title: it.name }, it.name),
        h(
          "em",
          {},
          (it.strength >= 99
            ? "99+"
            : it.strength >= 10
              ? it.strength.toFixed(0)
              : it.strength.toFixed(1)) + "×",
        ),
        h(
          "span",
          { class: "meter" },
          h("b", { style: { width: clamp(reach(it.strength), 1, 100) + "%" } }),
          h("u"),
        ),
      ),
    );
    function choose(k) {
      const it = b.items[k];
      picks.forEach((p, i) => p.setAttribute("aria-pressed", i === k));
      title.replaceChildren(
        it.name,
        it.feature && isFeature(it.feature)
          ? h(
              "button",
              {
                class: "link aside",
                type: "button",
                onclick: () => go("feature=" + it.feature, "link"),
              },
              "All about this feature",
            )
          : "",
      );
      sub.textContent = driftNote(it);
      explain([sub]);
      view.update(it.data);
    }
    const box = h("div", { class: "picks", onkeydown: arrows(() => picks) }, picks);
    choose(0);
    return h("div", { class: "explore" }, box, h("div", {}, title, sub, view.node));
  },

  line(b) {
    return [
      (b.series.length > 1 || b.bands?.length > 0) &&
        legend(
          b.series
            .map((q) => [q.name, colorOf(q)])
            .concat(
              [...new Set((b.bands || []).map((z) => z.status))].map((q) => [
                q === "fail" ? "Fails here" : "Warns here",
                `color-mix(in srgb, var(--${q}) 30%, var(--sheet))`,
              ]),
            ),
        ),
      fluid((w) => lineChart(b, w)),
    ];
  },

  points(b) {
    const order = (q) => (q.line ? 2 : q.role === "reference" ? 1 : 0),
      series = [...b.series].sort((p, q) => order(p) - order(q));
    return [
      series.length > 1 && legend(series.map((q) => [q.name, colorOf(q), q.line ? "line" : "dot"])),
      fluid((w) => pointsChart(b, w)),
    ];
  },

  // Several charts in one row, or below each other where there is no room. Bars share one scale.
  beside(b) {
    const { type } = b.items[0],
      max = type === "bars" && Math.max(...b.items.map(fullLength));
    return [
      b.legend && legend(PAIR),
      h(
        "div",
        { class: `beside ${type}` },
        b.items.map((c) => block(max ? Object.assign(c, { max }) : c)),
      ),
    ];
  },

  table(b) {
    const cls = (f) => (f === "str" || f === "feature" ? null : "n");
    return h(
      "div",
      { class: "scroll" },
      h(
        "table",
        {},
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            b.columns.map(([n, f]) => h("th", { class: cls(f), scope: "col" }, n)),
          ),
        ),
        h(
          "tbody",
          {},
          b.rows.map((r) =>
            h(
              "tr",
              {},
              r.map((v, i) =>
                h(
                  "td",
                  { class: cls(b.columns[i][1]) },
                  b.columns[i][1] === "feature"
                    ? featureLink(v)
                    : v == null
                      ? ""
                      : fmt(v, b.columns[i][1]),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  },

  // Some rows of the data. The cells that are the reason for the finding stand out.
  rows(b) {
    const cls = b.columns.map(([, kind]) => kind === "num" && "n");
    const cell = (value, k, flags) => {
      const v = value ?? h("i", {}, "missing");
      return h(k ? "td" : "th", { class: cls[k] }, flags.includes(k) ? h("mark", {}, v) : v);
    };
    const n = b.listed,
      which =
        n < b.total ? `the first ${count(n)}` : { 1: "the", 2: "both" }[n] || `all ${count(n)}`,
      what = `row ${b.called}${n === 1 ? "" : "s"}`;
    return [
      h(
        "div",
        { class: "scroll" },
        h(
          "table",
          { class: "examples" },
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              b.columns.map(([name], k) => h("th", { class: cls[k], scope: "col" }, name)),
            ),
          ),
          h(
            "tbody",
            {},
            b.rows.map((r, i) =>
              h(
                "tr",
                {},
                r.map((v, k) => cell(v, k, b.flags[i])),
              ),
            ),
          ),
        ),
      ),
      b.caption && h("p", { class: "note" }, b.caption),
      h(
        "div",
        { class: "take" },
        copyButton(`Copy ${which} ${what}`, b.labels),
        b.code && h("p", {}, "In Python: ", h("code", {}, b.code)),
      ),
    ];
  },

  threshold(b) {
    const out = h("output"),
      quad = ["tp", "fn", "fp", "tn"].map((k, i) =>
        h("div", { class: i === 0 || i === 3 ? "ok" : "no" }),
      );
    const names = ["Precision", "Recall", "F1", "Flagged"],
      tiles = names.map(() => h("div", { class: "v" }));
    const range = h("input", {
      type: "range",
      min: 0,
      max: b.curve.length - 1,
      value: b.curve.findIndex(([t]) => t === b.start),
      "aria-label": "Decision threshold",
      oninput: () => show(+range.value),
    });
    const score = ([, tp, fp, fn, tn]) => {
      const p = tp + fp ? tp / (tp + fp) : null,
        r = tp + fn ? tp / (tp + fn) : null;
      return [
        p,
        r,
        2 * tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : 0,
        (tp + fp) / Math.max(1, tp + fp + fn + tn),
      ];
    };
    const scores = b.curve.map(score);
    let guide;
    const chart = {
      title: "",
      x_title: "Threshold",
      y_title: "",
      x_fmt: "num",
      y_fmt: "pct",
      y_range: [0, 1],
      direct: true,
      series: [
        {
          name: "Precision",
          role: "current",
          points: scores.map((q, i) => [b.curve[i][0], q[0]]).filter((q) => q[1] != null),
        },
        {
          name: "Recall",
          role: "reference",
          points: scores.map((q, i) => [b.curve[i][0], q[1]]).filter((q) => q[1] != null),
        },
      ],
    };
    const plot = fluid((w) => {
      const g = lineChart(chart, w, 210);
      guide = g.guide;
      guide(b.curve[+range.value][0]);
      return g;
    });
    function show(i) {
      const c = b.curve[i];
      out.textContent = String(c[0]);
      range.setAttribute("aria-valuetext", out.textContent);
      [c[1], c[3], c[2], c[4]].forEach((v, k) => {
        quad[k].textContent = v.toLocaleString("en-US");
      });
      scores[i].forEach((v, k) => {
        tiles[k].textContent = fmt(v, "pct");
      });
      guide && guide(c[0]);
    }
    show(+range.value);
    return h(
      "div",
      { class: "thr" },
      h(
        "div",
        {},
        h("label", {}, `Call it ${b.positive} from `, out, range),
        h(
          "div",
          { class: "stats" },
          names.map((n, k) => h("div", {}, h("div", { class: "l" }, n), tiles[k])),
        ),
      ),
      h(
        "div",
        { class: "quad" },
        h("div"),
        h("div", { class: "ch" }, `Predicted ${b.positive}`),
        h("div", { class: "ch" }, `Predicted ${b.negative}`),
        h("div", { class: "rh" }, `Really ${b.positive}`),
        quad[0],
        quad[1],
        h("div", { class: "rh" }, `Really ${b.negative}`),
        quad[2],
        quad[3],
      ),
      h(
        "div",
        { style: { "grid-column": "1 / -1" } },
        legend([
          ["Precision", "var(--cur)"],
          ["Recall", "var(--ref)"],
        ]),
        plot,
      ),
    );
  },

  tabs(b) {
    const body = h("div"),
      names = b.items.map((it, k) =>
        h("button", { type: "button", onclick: () => show(k) }, it.name),
      );
    const show = (k) => {
      names.forEach((n, i) => n.setAttribute("aria-pressed", i === k));
      body.replaceChildren(...b.items[k].blocks.map(block));
      if (body.isConnected) explainAll(body, explainedAround(body)); // at first, all of it is new
    };
    show(0);
    return [h("div", { class: "tabs", onkeydown: arrows(() => names, true) }, names), body];
  },

  runs: (b) =>
    h(
      "div",
      { class: "runs" },
      b.statuses.map((q, i) =>
        hover(
          h("span", {}, q && mark(q, `${b.labels[i]}: ${WORD[q]}`)),
          `${b.labels[i]}\n${q ? WORD[q] : "Not run"}`,
        ),
      ),
    ),
};

// ---- texts and colors ----

// How a feature was judged, in words.
function driftNote(it) {
  const verdict = it.flag ? "Drifted" : "Stable",
    limit = `limit ${fmt(it.threshold)}`;
  if (it.test) return `${verdict}. ${it.method} test, ${it.p}, ${limit}.`;
  const measured = `${verdict}. ${it.method} ${fmt(it.score)}, ${limit}`;
  if (it.p && it.flag) return `${measured}, and more than chance explains (${it.p}).`;
  if (it.p && it.score > it.threshold) return `${measured}, but chance could explain it (${it.p}).`;
  return `${measured}.`;
}

function barTip(i, kind, [now, before] = [NOW, BEFORE]) {
  const lines = [`${i.label}`, (i.ref != null ? `${now} ` : "") + fmt(i.value, kind)];
  if (i.ref != null) lines.push(`${before} ${fmt(i.ref, kind)}`);
  if (i.low != null) lines.push(`Probably from ${fmt(i.low, kind)} to ${fmt(i.high, kind)}`);
  return lines.join("\n");
}
