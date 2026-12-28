// Small copies of charts. A closed widget shows the condition that decided its result, or
// a copy of its first chart when it has none. The list of all plots has a larger copy of each.

const WIDE = 232,
  TALL = 38;
const small = (high, ...kids) =>
  s(
    "svg",
    { viewBox: `0 0 ${WIDE} ${high}`, width: WIDE, height: high, "aria-hidden": "true" },
    kids,
  );

// A quiet widget has one line for this. There, the value only gets a name when the finding beside it
// doesn't explain the number.
function glanceOf(c, quiet) {
  const judged = deciding(c),
    g = judged.find((q) => q.zones) || judged[0],
    runs = data.mode === "history" && pastRuns(c.blocks[0].statuses);
  if (!g) {
    const b = c.blocks.find((q) => sketch[q.type]);
    return runs || (b && sketch[b.type](b));
  }
  const value = fmt(g.value, g.fmt),
    clear = quiet && (g.value === 0 || c.summary.includes(value));
  return [
    runs,
    h("strong", {}, value),
    !runs && !quiet && g.zones && track(g),
    !clear && h("small", { class: "measured" }, g.label),
    h("small", { class: "limit", title: clear && g.label }, g.limit),
  ];
}

// One streak per run, oldest first. As in the strip, taller means more serious.
function pastRuns(statuses) {
  const last = statuses.slice(-22),
    step = Math.min(14, WIDE / last.length),
    tall = { fail: 34, error: 34, warn: 23, pass: 12, info: 6, skip: 4 },
    tone = { error: "fail", skip: "info" };
  return small(
    TALL,
    last.map(
      (q, i) =>
        q &&
        s("rect", {
          x: i * step,
          y: TALL - tall[q],
          width: step - 3,
          height: tall[q],
          fill: `var(--${tone[q] || q})`,
        }),
    ),
  );
}

// Bars for the current data, and an outline for the reference, as in the large chart.
function tinyDist(d, high = TALL) {
  const old = d.reference || [],
    step = WIDE / d.current.length,
    top = Math.max(...d.current, ...old, 1e-9);
  const y = (v) => (high - ((high - 2) * v) / top).toFixed(1),
    x = (i) => (i * step).toFixed(1);
  // Categories stand apart, and the parts of a range touch.
  const edge = old.map((v, i) => `${i && d.kind !== "cat" ? "L" : "M"}${x(i)} ${y(v)}H${x(i + 1)}`);
  const area = old.map((v, i) => `M${x(i)} ${high}V${y(v)}H${x(i + 1)}V${high}Z`);
  return small(
    high,
    s("path", { d: area.join(""), fill: "var(--ref)", "fill-opacity": 0.42 }),
    d.current.map((v, i) =>
      s("rect", {
        x: i * step + 1,
        y: y(v),
        width: Math.max(1, step - 2),
        height: high - y(v),
        fill: "var(--cur)",
        "fill-opacity": 0.88,
      }),
    ),
    s("path", { d: edge.join(""), fill: "none", stroke: "var(--ink)", "stroke-width": 1.2 }),
  );
}

// Where the points of a chart go in its copy, with a little room above and below.
function tinyScale(series, high, labels) {
  const all = series.flatMap((q) => q.points),
    xs = labels ? [0, labels.length - 1] : all.map((p) => p[0]),
    [x0, x1] = [Math.min(...xs), Math.max(...xs)],
    ys = all.map((p) => p[1]),
    [low, y1] = [Math.min(...ys), Math.max(...ys)],
    y0 = low >= 0 && low < y1 * 0.7 ? 0 : low; // as in the large one
  return ([x, y]) => [
    (((x - x0) / (x1 - x0 || 1)) * WIDE).toFixed(1),
    (high - 2 - ((y - y0) / (y1 - y0 || 1)) * (high - 4)).toFixed(1),
  ];
}
const tinyLine = (q, at) =>
  s("polyline", {
    points: q.points.map((p) => at(p).join(",")).join(" "),
    fill: "none",
    stroke: colorOf(q),
    "stroke-width": 1.8,
  });
function tinyLines(series, high = TALL, labels = null) {
  const at = tinyScale(series, high, labels);
  return small(
    high,
    [...series].reverse().map((q) => tinyLine(q, at)),
  );
}

// One entry per type of chart, for its copy with this height.
const sketch = {
  dist: (b, high) => tinyDist(b.data, high),
  explorer: (b, high) => tinyDist(b.items[0].data, high),
  line: (b, high) => tinyLines(b.series, high, b.x_labels),
  beside: (b, high) => sketch[b.items[0].type]?.(b.items[0], high),
  points(b, high = TALL) {
    const at = tinyScale(b.series, high),
      dot = (p) => s("circle", { cx: at(p)[0], cy: at(p)[1], r: 2 });
    return small(
      high,
      b.series.map((q) =>
        q.line
          ? tinyLine(q, at)
          : s("g", { fill: colorOf(q), "fill-opacity": 0.5 }, q.points.slice(0, 150).map(dot)),
      ),
    );
  },
  threshold(b, high) {
    const share = (i, a, c) => [i, a + c ? a / (a + c) : 1];
    const series = [
      { role: "current", points: b.curve.map(([t, tp, fp]) => share(t, tp, fp)) },
      { role: "reference", points: b.curve.map(([t, tp, , fn]) => share(t, tp, fn)) },
    ];
    return tinyLines(series, high);
  },
  bars(b, high = TALL) {
    const top = Math.max(...b.items.map((i) => Math.abs(i.value ?? 0)), 1e-12),
      few = b.items.slice(0, Math.floor((high + 3) / 10)),
      step = clamp((high + 3) / few.length, 10, high > TALL ? 18 : 10);
    return small(
      high,
      few.map((i, k) =>
        s("rect", {
          y: k * step,
          width: Math.max(1, (Math.abs(i.value ?? 0) / top) * WIDE),
          height: step - 3,
          fill: i.flag ? "var(--fail)" : i.muted ? "var(--ref)" : "var(--cur)",
        }),
      ),
    );
  },
  matrix(b, high = TALL) {
    const down = (high + 1) / b.rows.length,
      wide = Math.min((WIDE + 1) / b.cols.length, down * 2.6);
    return small(
      high,
      b.values.map((row, i) =>
        row.map((v, j) =>
          s("rect", {
            x: j * wide,
            y: i * down,
            width: Math.max(1, wide - 1),
            height: Math.max(1, down - 1),
            style: { fill: cellColor(b, v) },
          }),
        ),
      ),
    );
  },
};

// ---- all plots ----

// Kinds of charts: the icon of each, as a path and the width of its line, and other names for it.
const CHARTS = {
  bars: ["M2 3h13M2 8.5h8M2 14h5", 2.8, "bar chart"],
  dist: ["M3 15v-5M6.7 15V3M10.3 15V6M14 15v-3", 2.6, "histogram distribution density"],
  line: ["M1.5 13l4-6 4 3 6-8", 2, "line chart curve"],
  points: ["M3 13v0M6 8v0M9.5 10.5v0M11 5.5v0M14.5 3v0", 3.4, "scatter plot dots"],
  matrix: ["M4.8 2v5.4M12.2 2v5.4M4.8 9.6V15M12.2 9.6V15", 5.4, "heatmap grid"],
};
const chartOf = ({ type, items }) =>
  type === "beside"
    ? chartOf(items[0])
    : CHARTS[{ explorer: "dist", threshold: "line" }[type] || type];

// The plots in some blocks. The first tab stands for all of them, and charts that share a title
// count as one.
const plotsIn = (blocks) =>
  blocks.flatMap((b) =>
    b.type === "tabs"
      ? plotsIn(b.items[0].blocks)
      : b.type === "beside" && !b.title
        ? plotsIn(b.items)
        : b.title && chartOf(b)
          ? b
          : [],
  );
// A copy for the list of all plots. Bars say little without their names, so those stay.
function copyOf(b, high = 96) {
  if (b.type === "beside") return copyOf(b.items[0], high);
  if (b.type !== "bars") return sketch[b.type](b, high);
  const most = b.items.some((i) => i.ref != null) ? 4 : 5,
    few = { ...b, items: b.items.slice(0, most), features: false, legend: false, line: null };
  return draw.bars(few).find((el) => el?.matches?.(".hbars"));
}
const chartIcon = (b) =>
  s(
    "svg",
    { class: "chart", viewBox: "0 0 17 17", "aria-hidden": "true" },
    s("path", { d: chartOf(b)[0], "stroke-width": chartOf(b)[1] }),
  );
