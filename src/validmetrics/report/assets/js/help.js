// Things to copy, and what the technical words mean.

// ---- copying ----

function copyButton(words, text) {
  const button = h("button", { class: "copy", type: "button", "aria-live": "polite" }, words);
  button.addEventListener("click", async () => {
    button.style.minWidth = `${button.offsetWidth}px`; // it keeps its size
    const done = (await toClipboard(text)) || bySelecting(text, button);
    button.textContent = done ? "Copied" : "Press Ctrl+C";
    setTimeout(() => (button.textContent = words), done ? 1500 : 6000);
  });
  return button;
}
async function toClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}
// The old way, for viewers that forbid the new one. If that fails too, the text stays selected, so
// that Ctrl+C copies it.
function bySelecting(text, button) {
  const box = h("textarea", { class: "byhand", readonly: true, "aria-label": "Press Ctrl+C" });
  box.value = text;
  button.parentElement.querySelector(".byhand")?.remove();
  button.after(box);
  box.select();
  if (!document.execCommand("copy")) return false;
  box.remove();
  button.focus({ preventScroll: true });
  return true;
}

// Lines of code, with what they do above them.
const codeBox = (says, code) =>
  h("div", { class: "code" }, h("p", {}, says), h("pre", {}, code), copyButton("Copy", code));

// ---- technical words ----

const TERMS = Object.entries(data.terms).sort((a, b) => b[0].length - a[0].length),
  MEANING = new Map(TERMS.map(([word, meaning]) => [word.toLowerCase(), meaning]));
// Words may start a sentence. Abbreviations have to match exactly, and the longest term wins.
const pattern = (word) =>
  word
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/^[a-z]/, (letter) => `[${letter}${letter.toUpperCase()}]`);
const TERM = TERMS.length
  ? new RegExp(`(^|[^\\w-])(${TERMS.map(([word]) => pattern(word)).join("|")})(?![\\w-])`)
  : null;

// Mark the first use of each term in these texts, and explain it on hover. ``seen`` has the terms
// that were explained before. Inside of something that you can click, ``byKey`` is false: the
// keyboard does not stop at them.
function explain(texts, { seen = new Set(), byKey = true } = {}) {
  for (const box of TERM ? texts : [])
    for (const node of [...box.childNodes]) if (node.nodeType === 3) explainIn(node, seen, byKey);
  return seen;
}
function explainIn(text, seen, byKey) {
  const found = TERM.exec(text.data);
  if (!found) return;
  const [, before, word] = found,
    here = text.splitText(found.index + before.length),
    rest = here.splitText(word.length);
  if (!seen.has(word.toLowerCase())) {
    here.replaceWith(term(word, byKey));
    seen.add(word.toLowerCase());
    // "ROC AUC" explains AUC too, but "average precision" does not explain precision.
    for (const [other] of TERMS)
      if (word.includes(other) && other === other.toUpperCase()) seen.add(other.toLowerCase());
  }
  explainIn(rest, seen, byKey);
}
function term(word, byKey) {
  const el = h("span", { class: "term", "aria-describedby": "tip", onblur: hideTip }, word);
  el.tabIndex = byKey ? 0 : -1;
  for (const how of ["focus", "click"]) el.addEventListener(how, () => explainAbove(el));
  return hover(el, meaningOf(el));
}
const meaningOf = (el) => MEANING.get(el.textContent.toLowerCase());
// With the keyboard or a finger you get the same as with the mouse, right above the word.
function explainAbove(el) {
  const { left, top, width } = el.getBoundingClientRect();
  showTip(meaningOf(el), left + width / 2, top + 6);
}
// There it stays while the page scrolls. Any other text goes, such as that of a chart.
addEventListener(
  "scroll",
  () => {
    if (tip.hidden) return;
    const el = document.activeElement,
      explained = el?.matches(".term") && tip.textContent === meaningOf(el),
      { top, bottom } = (explained ? el : tip).getBoundingClientRect();
    if (explained && bottom > 0 && top < innerHeight) explainAbove(el);
    else hideTip();
  },
  { passive: true, capture: true },
);

const EXPLAINED =
  ".question, .ghead > span, .block > h4, .stats .l, .note, .advice > p, .conditions td:nth-child(3)";
// The words that the widget explains already, outside of this part.
const explainedAround = (el) =>
  [...el.closest(".widget").querySelectorAll(".term")]
    .filter((t) => !el.contains(t))
    .map((t) => t.textContent.toLowerCase());
const explainAll = (el, seen) => explain(el.querySelectorAll(EXPLAINED), { seen: new Set(seen) });
