// Colored grids. Where a grid has rows of its features, picking a cell draws those two
// features against each other.

draw.matrix = (b) => {
  const n = b.cols.length,
    size = b.pairs || b.small ? (n > 10 ? "fine" : "tight") : n <= 4 ? "big" : n > 10 ? "fine" : "",
    room = { big: Infinity, "": 7, tight: 4, fine: 2 }[size], // for the letters of a name
    tilt = b.cols.some((c) => c.length > room),
    before = b.row_title ? "auto auto" : "auto";
  const cells = b.values.map((row, i) => row.map((v, j) => cellOf(b, i, j, size)));
  const names = {
    rows: b.rows.map((name) => h("div", { class: "rh" }, name)),
    cols: b.cols.map((name) => h("div", { class: "ch" + (tilt ? " tilt" : "") }, name)),
  };
  const grid = h(
    "div",
    {
      class: `heat ${size}`,
      style: { "grid-template-columns": `${before} repeat(${n}, minmax(0, 1fr))` },
    },
    b.row_title &&
      h("div", { class: "rt", style: { "grid-row": `1 / span ${b.rows.length}` } }, b.row_title),
    cells.map((row, i) => [names.rows[i], row]),
    b.row_title && h("div"),
    h("div"),
    names.cols,
    b.col_title &&
      h("div", { class: "ct", style: { "grid-column": `-${n + 1} / -1` } }, b.col_title),
  );
  const box = h("div", { class: "scroll" }, grid);
  return [size === "fine" && ramp(b), b.pairs ? pairView(b, cells, names, box) : box];
};

function cellOf(b, i, j, size) {
  const v = b.values[i][j],
    rows = b.labels && b.labels[i][j],
    picks = b.pairs && i !== j,
    has = (k, l) => b.marks?.some(([p, q]) => p === k && q === l);
  // Marked cells that touch share one outline.
  const edges = !has(i, j)
    ? []
    : [
        [i - 1, j, "0 2px"],
        [i + 1, j, "0 -2px"],
        [i, j - 1, "2px 0"],
        [i, j + 1, "-2px 0"],
      ].filter(([k, l]) => !has(k, l));
  const cell = h(
    picks ? "button" : "div",
    {
      class: "c",
      type: picks && "button",
      style: {
        background: cellColor(b, v),
        "box-shadow": edges.map(([, , by]) => `inset ${by} 0 var(--ink)`).join(", ") || "none",
      },
    },
    size === "fine" ? "" : cellText(b, v, size === "big"),
    size === "big" && rows != null && h("small", {}, `${count(rows)} rows`),
  );
  if (picks) cell.setAttribute("aria-label", cellTip(b, i, j).replaceAll("\n", ", "));
  return hover(cell, cellTip(b, i, j));
}

function cellTip(b, i, j) {
  const rows = b.labels && b.labels[i][j],
    named = (title, name) => (title ? `${title}: ${name}` : `${name}`);
  const value = b.details
    ? b.details[i][j]
    : fmt(b.values[i][j], b.fmt) + (rows != null ? ` (${count(rows)} rows)` : "");
  return [named(b.row_title, b.rows[i]), named(b.col_title, b.cols[j]), value].join("\n");
}

function cellText(b, v, big) {
  if (v == null) return "";
  if (b.fmt === "pct") return big ? fmt(v, "pct") : Math.round(v * 100) + "%";
  return b.scale === "div" || b.top === 1 ? (+v.toFixed(2) || 0).toFixed(2) : fmt(v);
}

function cellColor(b, v) {
  if (v == null) return "var(--well)";
  const k = clamp(Math.abs(v) / (b.top || 1), 0, 1);
  const pole = b.scale === "div" && v < 0 ? "var(--heat-neg)" : "var(--heat)";
  return `color-mix(in oklab, ${pole} ${(k * 100).toFixed(0)}%, var(--mid))`;
}

// What the colors mean, for grids whose cells are too small for numbers.
function ramp(b) {
  const from = b.scale === "div" ? -1 : 0,
    stops = [0, 0.25, 0.5, 0.75, 1].map((k) => cellColor(b, (from + k * (1 - from)) * b.top));
  return h(
    "div",
    { class: "ramp" },
    fmt(from * b.top, b.fmt),
    h("i", { style: { background: `linear-gradient(90deg, ${stops.join(", ")})` } }),
    fmt(b.top, b.fmt),
  );
}

// ---- two features against each other ----

// The grid, and next to it the two features of the picked cell. It starts with the strongest one.
function pairView(b, cells, names, grid) {
  const panel = h("div", { class: "pair", "aria-live": "polite" }),
    places = b.values.flatMap((row, i) => row.map((v, j) => [i, j, Math.abs(v ?? 0)]));
  let [i, j] = places.filter((p) => p[0] !== p[1]).reduce((a, p) => (p[2] > a[2] ? p : a));
  const show = (on) => {
    cells[i][j].setAttribute("aria-pressed", on);
    cells[i][j].tabIndex = on ? 0 : -1;
    names.rows[i].classList.toggle("on", on);
    names.cols[j].classList.toggle("on", on);
  };
  function pick(k, l) {
    show(false);
    [i, j] = [k, l];
    show(true);
    panel.replaceChildren(...[pairOf(b, i, j)].flat(3).filter(Boolean));
  }
  cells.forEach((row, k) =>
    row.forEach((cell, l) => {
      if (k === l) return;
      cell.tabIndex = -1;
      cell.addEventListener("click", () => {
        pick(k, l);
        drawWaiting(); // so that the panel has its full height
        panel.scrollIntoView({ block: "nearest", behavior: smooth() });
      });
    }),
  );
  grid.addEventListener("keydown", (e) => {
    const by = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    }[e.key];
    if (!by) return;
    e.preventDefault();
    let [k, l] = [i + by[0], j + by[1]];
    if (k === l) [k, l] = [k + by[0], l + by[1]]; // a feature with itself
    if (!cells[k]?.[l]) return;
    pick(k, l);
    cells[k][l].focus();
  });
  pick(i, j);
  const hint = "Pick a cell to see its two features against each other.";
  return h("div", { class: "pairs" }, h("div", {}, grid, h("p", { class: "note" }, hint)), panel);
}

function pairOf(b, i, j) {
  const [y, x] = [b.rows[i], b.cols[j]],
    { kinds, rows } = b.pairs,
    sides = ["current", "reference"].filter((k) => b.pairs[k]),
    numbers = [y, x].filter((name) => kinds[name] === "num").length,
    drawing = [pairOfCategories, pairWithBoxes, pairOfNumbers][numbers];
  const value = b.details ? b.details[i][j] : `Correlation ${fmt(b.values[i][j])}`,
    some = rows && `Drawn from ${count(rows)} random rows${sides.length > 1 ? " of each" : ""}.`;
  return [
    h("h5", {}, featureLink(y), " and ", featureLink(x)),
    h("p", { class: "note" }, value),
    sides.length > 1 && drawing !== pairOfCategories && legend(PAIR),
    drawing(b.pairs, sides, y, x),
    some && h("p", { class: "note" }, some),
  ];
}
// Both values of each row that has them.
const together = (side, y, x) =>
  side[x].map((v, k) => [v, side[y][k]]).filter((p) => p[0] != null && p[1] != null);
const nameOf = (role) => (role === "current" ? NOW : BEFORE);

function pairOfNumbers(pairs, sides, y, x) {
  const series = sides
    .map((role) => ({ name: nameOf(role), role, points: together(pairs[role], y, x) }))
    .filter((q) => q.points.length)
    .reverse(); // the current data is drawn last, on top
  if (!series.length) return h("p", { class: "note" }, "No row has both.");
  return fluid((w) => pointsChart({ title: `${y} by ${x}`, series, x_title: x, y_title: y }, w));
}

// The most common categories. All others are folded into one.
function commonOf(values, most) {
  const seen = new Map();
  for (const v of values) seen.set(v, (seen.get(v) || 0) + 1);
  const top = [...seen].sort((a, b) => b[1] - a[1]).map(([name]) => name);
  if (top.length <= most) return { names: top, fold: (v) => v };
  const kept = top.slice(0, most - 1);
  let rest = "(other)";
  while (kept.includes(rest)) rest = rest.slice(0, -1) + "s)";
  return { names: [...kept, rest], fold: (v) => (kept.includes(v) ? v : rest) };
}

function pairWithBoxes(pairs, sides, y, x) {
  const [number, group] = pairs.kinds[y] === "num" ? [y, x] : [x, y],
    { names, fold } = commonOf(
      sides.flatMap((role) => pairs[role][group]),
      10,
    );
  const valuesOf = (role, name) =>
    together(pairs[role], number, group)
      .filter(([v]) => fold(v) === name)
      .map((p) => p[1]);
  const middle = (v) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] ?? -Infinity,
    labels = names
      .filter((name) => sides.some((role) => valuesOf(role, name).length))
      .sort((a, b) => middle(valuesOf(sides[0], b)) - middle(valuesOf(sides[0], a)));
  if (!labels.length) return h("p", { class: "note" }, "No row has both.");
  const series = sides.map((role) => ({
    name: nameOf(role),
    role,
    values: labels.map((name) => valuesOf(role, name)),
  }));
  const chart = { title: `${number} by ${group}`, labels, series, x_title: number };
  return fluid((w) => boxChart(chart, w));
}

function pairOfCategories(pairs, sides, y, x) {
  const all = (name) => sides.flatMap((role) => pairs[role][name]),
    [down, across] = [commonOf(all(y), 8), commonOf(all(x), 6)];
  const shares = sides.map((role) => {
    const table = down.names.map(() => across.names.map(() => 0));
    pairs[role][y].forEach((v, k) => {
      const place = [
        down.names.indexOf(down.fold(v)),
        across.names.indexOf(across.fold(pairs[role][x][k])),
      ];
      table[place[0]][place[1]] += 1;
    });
    const values = table.map((row) => {
      const total = row.reduce((a, v) => a + v, 0);
      return row.map((v) => (total ? v / total : null));
    });
    const grid = {
      fmt: "pct",
      scale: "seq",
      top: 1,
      small: true,
      rows: down.names,
      cols: across.names,
    };
    const titles = { row_title: y, col_title: x, title: sides.length > 1 && nameOf(role) };
    return block({ type: "matrix", ...grid, ...titles, values, labels: table });
  });
  return h("div", { class: "beside matrix" }, shares);
}
