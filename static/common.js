// Project data, live analysis and small helpers. No visuals here.

export const LOGREG = "Logistic Regression", BERT = "DistilBERT";
export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const $ = (s, root = document) => root.querySelector(s);
export const $$ = (s, root = document) => [...root.querySelectorAll(s)];
export const clamp = (v, low, high) => Math.min(high, Math.max(low, v));
export const percent = (p, digits = 1) => (p * 100).toFixed(digits) + "%";
export const count = (n) => n.toLocaleString("en-US");
export const signed = (v, digits = 2) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(digits);
export const escape = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/** Verdict in words. p is the chance that the review is positive. */
export const verdict = (p) => ({ positive: p >= 0.5, name: p >= 0.5 ? "Positive" : "Negative", sure: percent(Math.max(p, 1 - p)) });

export async function load() {
  const reply = await fetch(new URL("data.json", import.meta.url));
  if (!reply.ok) throw new Error("data.json is missing. Run: python build_data.py");
  return reply.json();
}

async function ask(path, body) {
  let reply;
  try {
    reply = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("The app is not answering. Check that python app.py is still running.");
  }
  const result = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(result.error || "Something went wrong. Try again.");
  return result;
}

/** { logreg: chance positive, bert: chance positive or null } */
const predict = (text) => ask("api/predict", { text });

/**
 * Full analysis of one review. Calls show(state) every time something new arrives:
 * state = { text, done, models: { name: { positive, LIME, SHAP } } }
 * Returns early, without error, if isCurrent() says a newer request replaced this one.
 */
export async function analyse(text, data, show, isCurrent = () => true) {
  const known = data.examples.find((e) => e.text === text.trim());
  if (known) return show({ text: known.text, done: true, models: known.models });
  const state = { text, done: false, models: {} };
  const first = await predict(text);
  if (!isCurrent()) return;
  for (const [key, name] of [["logreg", LOGREG], ["bert", BERT]])
    if (first[key] !== null) state.models[name] = { positive: first[key] };
  show(state);
  for (const [key, name] of [["logreg", LOGREG], ["bert", BERT]]) {
    if (!state.models[name]) continue;
    for (const method of ["LIME", "SHAP"]) {
      const scores = await ask("api/explain", { text, model: key, method });
      if (!isCurrent()) return;
      state.models[name][method] = scores;
      show(state);
    }
  }
  state.done = true;
  show(state);
}

/** Split a review into pieces; words carry a key that matches the explanation scores. */
export const pieces = (text) =>
  text.replace(/<br\s*\/?>/gi, " ").split(/([A-Za-z]+)/).filter(Boolean)
    .map((t) => (/^[A-Za-z]/.test(t) ? { text: t, key: t.toLowerCase() } : { text: t }));

/** [[word, score], ...] strongest first */
export const strongest = (scores, n) =>
  Object.entries(scores).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, n);

/** Compare two texts word by word: [{ text, state: "same" | "gone" | "new" }] */
export function difference(before, after) {
  const a = before.split(" "), b = after.split(" ");
  const table = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { out.push({ text: a[i], state: "same" }); i++; j++; }
    else if (i < a.length && (j === b.length || table[i + 1][j] >= table[i][j + 1])) out.push({ text: a[i++], state: "gone" });
    else out.push({ text: b[j++], state: "new" });
  }
  return out;
}

export const sigmoid = (v) => 1 / (1 + Math.exp(-v));

/** SVG path for the training error curve, smoothed over a few points so the trend is readable. */
export function curve(points, width, height, top = 0.62) {
  const last = points.at(-1)[0];
  return points.map(([step], i) => {
    const near = points.slice(Math.max(0, i - 2), i + 3);
    const value = near.reduce((sum, p) => sum + p[1], 0) / near.length;
    return `${i ? "L" : "M"}${((step / last) * width).toFixed(1)} ${((1 - value / top) * height).toFixed(1)}`;
  }).join("");
}
