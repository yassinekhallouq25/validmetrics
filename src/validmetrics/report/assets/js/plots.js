// Distributions, lines, dots and boxes, which several blocks and widgets use.

// Distribution chart that morphs from one feature to the next.
function distView(first) {
  const names = first.names || [NOW, BEFORE];
  const node = h("div"),
    key = legend([
      [names[0], "var(--cur)"],
      [names[1], "var(--ref)"],
    ]),
    box = h("div");
  node.append(key, box);
  let d = first,
    shown = null,
    stop = () => {},
    width = 0;
  const flat = (q) => [...q.current, ...(q.reference || [])];
  function render(from) {
    stop();
    if (!width) return;
    key.hidden = !d.reference;
    key.style.display = d.reference ? "" : "none";
    if (d.kind === "cat") {
      const b = {
        fmt: "pct",
        items: d.labels.map((l, i) => ({
          label: l,
          value: d.current[i],
          ref: d.reference ? d.reference[i] : null,
        })),
      };
      box.replaceChildren(...draw.bars(b).filter(Boolean));
      shown = null;
      return;
    }
    const H = 230,
      L = 40,
      B = 24,
      T = 8,
      W = width - L - 6,
      n = d.current.length,
      to = flat(d);
    const top = Math.max(...to, 1e-9) * 1.06,
      bw = W / n,
      lo = d.edges[0],
      hi = d.edges[n];
    const X = (v) => L + ((v - lo) / (hi - lo)) * W,
      Y = (v) => T + (H - T - B) * (1 - v / top),
      marks = ticks(lo, hi, clamp(Math.floor(W / 80), 2, 7)),
      said = marking(marks),
      ends = marking(d.edges);
    const bars = d.current.map((_, i) =>
      s("rect", {
        x: L + i * bw + 1,
        width: Math.max(1, bw - 2),
        fill: "var(--cur)",
        "fill-opacity": 0.88,
      }),
    );
    const step = s("path", { fill: "none", stroke: "var(--ink)", "stroke-opacity": 0 }),
      area = s("path", { fill: "var(--ref)", "fill-opacity": 0.42 });
    const edge = s("path", {
      fill: "none",
      stroke: "var(--ink)",
      "stroke-width": 1.5,
      "stroke-linejoin": "miter",
    });
    const svg = s(
      "svg",
      {
        class: "plot",
        viewBox: `0 0 ${width} ${H}`,
        height: H,
        role: "img",
        "aria-label": `Distribution of values${d.reference ? `, ${names[0]} against ${names[1]}` : ""}`,
      },
      ticks(0, top, 4).map((t) => [
        s("line", { class: "grid", x1: L, x2: width - 6, y1: Y(t), y2: Y(t) }),
        s("text", { x: L - 7, y: Y(t) + 4, "text-anchor": "end" }, fmt(t, "pct")),
      ]),
      area,
      bars,
      edge,
      step,
      s("line", { class: "axis", x1: L, x2: width - 6, y1: H - B, y2: H - B }),
      thinned(marks, said, W).map((t) =>
        s("text", { x: kept(X(t), said(t), width), y: H - 6, "text-anchor": "middle" }, said(t)),
      ),
    );
    const paint = (v) => {
      // Shares above the current axis while morphing are clipped to the plot.
      bars.forEach((r, i) => {
        const y = Math.max(T, Y(v[i]));
        r.setAttribute("y", y);
        r.setAttribute("height", Math.max(0, H - B - y));
      });
      if (d.reference) {
        let p = "";
        for (let i = 0; i < n; i++) {
          const y = Math.max(T, Y(v[n + i])).toFixed(1);
          p += `${i ? "L" : "M"}${(L + i * bw).toFixed(1)} ${y}H${(L + (i + 1) * bw).toFixed(1)}`;
        }
        edge.setAttribute("d", p);
        area.setAttribute("d", `${p}V${H - B}H${L}Z`);
      }
      shown = v;
    };
    hover(svg, (e) => {
      const i = clamp(
        Math.floor((e.clientX - svg.getBoundingClientRect().left - L) / bw),
        0,
        n - 1,
      );
      return (
        `${ends(d.edges[i])} to ${ends(d.edges[i + 1])}\n${names[0]} ${fmt(d.current[i], "pct")}` +
        (d.reference ? `\n${names[1]} ${fmt(d.reference[i], "pct")}` : "")
      );
    });
    box.replaceChildren(svg);
    if (from && from.length === to.length) paint(from);
    stop = tween(from, to, paint);
  }
  sized(node, (w) => {
    width = w;
    render(null);
  });
  return {
    node,
    update(next) {
      d = next;
      render(shown);
    },
  };
}

const colorOf = (q) => (q.role === "reference" ? "var(--ref)" : "var(--cur)");

// Where the values of a chart lie, and all of it that is not data: ``back`` has the grid, the
// numbers and the names of the axes, ``xl`` writes a value of the x axis. Dots need a little room at
// the edges, and their y axis has its name on the side.
function axesOf(b, width, H, dots = false) {
  const pts = b.series.flatMap((q) => q.points),
    xs = pts.map((p) => p[0]),
    ys = pts.map((p) => p[1]);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)],
    [y0, y1] = b.y_range || [Math.min(...ys), Math.max(...ys)];
  if (b.diagonal) {
    x0 = y0 = Math.min(x0, y0);
    x1 = y1 = Math.max(x1, y1);
  }
  if (b.x_fmt === "pct" && b.diagonal) {
    x0 = y0 = 0;
    x1 = y1 = 1;
  } else if (!b.y_range && !b.diagonal) {
    if ((y0 >= 0 && y0 < y1 * 0.7) || (y0 === y1 && y0 >= 0)) y0 = 0;
    const pad = (y1 - y0) * 0.08 || 1;
    y1 += pad;
    if (y0 !== 0) y0 -= pad;
  }
  if (b.x_labels) [x0, x1] = [0, b.x_labels.length - 1]; // also where a line has no points
  if (dots) {
    const room = (x1 - x0) * 0.025;
    [x0, x1] = [x0 - room, x1 + room];
    if (b.diagonal) [y0, y1] = [x0, x1];
  }
  for (const z of b.bands || []) {
    // make the limit visible when it lies just outside the data
    const room = (y1 - y0) * 0.6;
    for (const edge of [z.from, z.to])
      if (edge > y1 && edge < y1 + room) y1 = edge + (y1 - y0) * 0.06;
      else if (edge < y0 && edge > y0 - room) y0 = edge - (y1 - y0) * 0.06;
  }
  if (x0 === x1) {
    x0 -= 0.5;
    x1 += 0.5;
  }
  if (y0 === y1) {
    y0 -= 0.5;
    y1 += 0.5;
  }
  const yt = ticks(y0, y1, 4),
    yl = marking(yt, b.y_fmt),
    L = (dots ? 18 : 0) + Math.max(34, ...yt.map((t) => yl(t).length * 7 + 14)),
    B = b.x_title ? 42 : 26,
    T = 10,
    R = 14;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (width - L - R),
    Y = (v) => T + (H - T - B) * (1 - (v - y0) / (y1 - y0));
  const xt = b.x_labels
    ? b.x_labels.map((_, i) => i)
    : ticks(x0, x1, clamp(Math.floor(width / 90), 2, 6));
  const xl = b.x_labels ? (v) => b.x_labels[v] : marking(xt, b.x_fmt);
  // Only the tooltip has room for the tags of a run: 01 Jan (model=v1).
  const short = b.x_labels ? (v) => xl(v).replace(/ \(.*\)$/, "") : xl;
  const back = [
    (b.bands || []).map((z) => {
      const top = Y(Math.min(z.to, y1)),
        bottom = Y(Math.max(z.from, y0));
      return (
        bottom - top > 1 &&
        s("rect", {
          x: L,
          width: width - L - R,
          y: top,
          height: bottom - top,
          fill: `var(--${z.status})`,
          "fill-opacity": 0.13,
        })
      );
    }),
    yt.map((t) => [
      s("line", { class: "grid", x1: L, x2: width - R, y1: Y(t), y2: Y(t) }),
      s("text", { x: L - 8, y: Y(t) + 4, "text-anchor": "end" }, yl(t)),
    ]),
    b.diagonal &&
      s("line", {
        x1: X(x0),
        y1: Y(y0),
        x2: X(x1),
        y2: Y(y1),
        stroke: "var(--ink2)",
        "stroke-dasharray": "4 5",
        opacity: 0.6,
      }),
    s("line", { class: "axis", x1: L, x2: width - R, y1: H - B, y2: H - B }),
    thinned(xt, short, width - L, b.x_labels ? 26 : 14).map((t) =>
      s(
        "text",
        { x: kept(X(t), short(t), width), y: H - B + 17, "text-anchor": "middle" },
        short(t),
      ),
    ),
    b.x_title &&
      s(
        "text",
        { class: "strong", x: L + (width - L - R) / 2, y: H - 4, "text-anchor": "middle" },
        b.x_title,
      ),
  ];
  return { X, Y, xl, back, L, R, T, B, x0, x1 };
}
const plotBox = (b, width, H, ...inside) =>
  s(
    "svg",
    {
      class: "plot",
      viewBox: `0 0 ${width} ${H}`,
      height: H,
      role: "img",
      "aria-label": b.title || "Line chart",
    },
    inside,
  );
const path = (q, { X, Y }) =>
  s("polyline", {
    fill: "none",
    stroke: colorOf(q),
    "stroke-width": 2.25,
    "stroke-linejoin": "round",
    "stroke-linecap": "round",
    points: q.points.map((p) => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" "),
  });

function lineChart(b, width, H = 270) {
  b = { ...b, series: b.series.filter((q) => q.points.length) };
  const at = axesOf(b, width, H),
    { X, Y, xl, L, R, T, B, x0, x1 } = at;
  const guideLine = s("line", {
    y1: T,
    y2: H - B,
    stroke: "var(--ink2)",
    "stroke-dasharray": "3 3",
    visibility: "hidden",
  });
  const dot = (q, attrs) =>
    s("circle", { fill: colorOf(q), stroke: "var(--sheet)", "stroke-width": 2, ...attrs });
  const dots = b.series.map((q) => dot(q, { r: 4.5, visibility: "hidden" }));
  const svg = plotBox(
    b,
    width,
    H,
    at.back,
    [...b.series]
      .reverse()
      .map((q) => [
        path(q, at),
        q.points.length <= 30 &&
          q.role !== "reference" &&
          q.points.map((p) => dot(q, { cx: X(p[0]), cy: Y(p[1]), r: 4 })),
      ]),
    guideLine,
    dots,
  );
  const near = (q, x) =>
    q.points.reduce((a, p) => (Math.abs(p[0] - x) < Math.abs(a[0] - x) ? p : a));
  const place = (x) => {
    guideLine.setAttribute("x1", X(x));
    guideLine.setAttribute("x2", X(x));
    guideLine.setAttribute("visibility", "visible");
    b.series.forEach((q, i) => {
      const p = near(q, x);
      dots[i].setAttribute("cx", X(p[0]));
      dots[i].setAttribute("cy", Y(p[1]));
      dots[i].setAttribute("visibility", "visible");
    });
  };
  let pinned = null;
  const guide = (x) => {
    pinned = x;
    place(x);
  };
  hover(svg, (e) => {
    const raw =
        x0 + ((e.clientX - svg.getBoundingClientRect().left - L) / (width - L - R)) * (x1 - x0),
      x = near(b.series[0], raw)[0];
    place(x);
    const called = (q) => (b.series.length > 1 || !b.y_title ? q.name : b.y_title);
    const lines = b.series.map((q) => `${called(q)} ${fmt(near(q, x)[1], b.y_fmt)}`);
    return [`${b.x_title ? b.x_title + " " : ""}${xl(x)}`, ...lines].join("\n");
  });
  svg.addEventListener("pointerleave", () => {
    if (pinned != null) return place(pinned);
    [guideLine, ...dots].forEach((n) => n.setAttribute("visibility", "hidden"));
  });
  const named = b.y_title ? h("div", {}, h("p", { class: "note" }, b.y_title), svg) : svg;
  return Object.assign(named, { guide });
}

// One dot per row, and lines over them. The dot that is nearest to the pointer tells its values.
function pointsChart(b, width) {
  const H = clamp(Math.round(width * 0.6), 240, 380),
    at = axesOf(b, width, H, true),
    clouds = b.series.filter((q) => !q.line),
    spots = clouds.flatMap((q) => q.points.map((p) => ({ q, p, x: at.X(p[0]), y: at.Y(p[1]) })));
  const ring = s("circle", { r: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 2 });
  const cloud = (q) =>
    s(
      "g",
      { fill: colorOf(q), "fill-opacity": q.role === "reference" ? 0.65 : 0.5 },
      spots.filter((o) => o.q === q).map(({ x, y }) => s("circle", { cx: x, cy: y, r: 3 })),
    );
  const over = b.series
    .filter((q) => q.line)
    .map((q) => [
      Object.assign(path(q, at), { style: "stroke: var(--sheet); stroke-width: 6px" }),
      path(q, at),
    ]);
  const middle = at.T + (H - at.T - at.B) / 2;
  const upward = {
      x: 12,
      y: middle,
      "text-anchor": "middle",
      transform: `rotate(-90 12 ${middle})`,
    },
    name = s("text", { class: "strong", ...upward }, b.y_title);
  const svg = plotBox(b, width, H, at.back, name, clouds.map(cloud), over, ring);
  const point = (spot) => ring.setAttribute("visibility", spot ? "visible" : "hidden");
  point(null);
  hover(svg, (e) => {
    const { left, top } = svg.getBoundingClientRect(),
      away = (o) => Math.hypot(o.x - e.clientX + left, o.y - e.clientY + top);
    const spot = spots.reduce((a, o) => (a && away(a) <= away(o) ? a : o), null),
      near = spot && away(spot) < 28 ? spot : null;
    point(near);
    if (!near) return "";
    ring.setAttribute("cx", near.x);
    ring.setAttribute("cy", near.y);
    const [x, y] = near.p.map((v) => fmt(v));
    return [clouds.length > 1 && near.q.name, `${b.x_title} ${x}`, `${b.y_title} ${y}`]
      .filter(Boolean)
      .join("\n");
  });
  svg.addEventListener("pointerleave", () => point(null));
  return svg;
}

// A number in each category. The box holds the middle half of its values, the line nearly all of
// them, and the mark is the median.
function boxChart({ title, labels, series, x_title }, width) {
  const quantile = (v, q) => {
    const k = (v.length - 1) * q,
      i = Math.floor(k);
    return v[i] + (v[Math.min(i + 1, v.length - 1)] - v[i]) * (k - i);
  };
  const rows = labels.map((label, i) =>
    series
      .map((q) => ({ q, v: [...q.values[i]].sort((a, b) => a - b) }))
      .filter(({ v }) => v.length)
      .map(({ q, v }) => ({ q, v, at: [0.05, 0.25, 0.5, 0.75, 0.95].map((p) => quantile(v, p)) })),
  );
  const all = rows.flat().flatMap((r) => (r.v.length < 5 ? r.v : r.at));
  let [lo, hi] = [Math.min(...all), Math.max(...all)];
  if (lo === hi) [lo, hi] = [lo - 0.5, hi + 0.5];
  const thick = 13,
    step = series.length * (thick + 3) + 13,
    longest = Math.max(...labels.map((l) => l.length)),
    L = clamp(longest * 7 + 14, 40, Math.min(150, width * 0.36)),
    R = 14,
    H = labels.length * step + 44,
    X = (v) => L + ((v - lo) / (hi - lo)) * (width - L - R);
  const cut = (l) =>
    l.length * 7 + 14 > L ? l.slice(0, Math.max(3, Math.floor(L / 7) - 3)) + "…" : l;
  const box = ({ q, v, at }, y) => {
    const [a, b, middle, c, d] = at.map(X),
      mid = y + thick / 2,
      fill = colorOf(q);
    if (v.length < 5)
      return v.map((x) => s("circle", { cx: X(x), cy: mid, r: 3, fill, "fill-opacity": 0.6 }));
    return [
      s("line", { x1: a, x2: d, y1: mid, y2: mid, stroke: fill, "stroke-width": 1.5 }),
      s("rect", { x: b, y, width: Math.max(1, c - b), height: thick, fill }),
      s("line", { x1: middle, x2: middle, y1: y, y2: y + thick, class: "median" }),
    ];
  };
  const told = (label, row) =>
    [label]
      .concat(
        row.map(({ q, v, at }) => {
          const [, b, middle, c] = at.map(marking(at));
          return `${series.length > 1 ? q.name + ": median" : "Median"} ${middle}, half from ${b} to ${c}, ${count(v.length)} rows`;
        }),
      )
      .join("\n");
  const marks = ticks(lo, hi, clamp(Math.floor((width - L) / 80), 2, 6)),
    said = marking(marks);
  return plotBox(
    { title },
    width,
    H,
    thinned(marks, said, width - L).map((t) => [
      s("line", { class: "grid", x1: X(t), x2: X(t), y1: 4, y2: H - 40 }),
      s("text", { x: kept(X(t), said(t), width), y: H - 24, "text-anchor": "middle" }, said(t)),
    ]),
    rows.map((row, i) =>
      hover(
        s(
          "g",
          {},
          s("rect", { x: 0, y: i * step, width, height: step, fill: "transparent" }),
          s("text", { x: L - 8, y: i * step + step / 2 + 2, "text-anchor": "end" }, cut(labels[i])),
          row.map((r, k) => box(r, i * step + 5 + k * (thick + 3))),
        ),
        told(labels[i], row),
      ),
    ),
    s(
      "text",
      { class: "strong", x: L + (width - L - R) / 2, y: H - 4, "text-anchor": "middle" },
      x_title,
    ),
  );
}
