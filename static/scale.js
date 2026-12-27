import { LOGREG, BERT, calm, $, $$, clamp, percent, signed, escape, verdict, load, analyse, pieces, strongest, difference, curve, count, sigmoid } from "./common.js";

const data = await load();
const RED = "#bf1230", BLUE = "#0a4fb0", INK = "#1b1740";
const color = (v) => (v < 0 ? RED : BLUE);

/* ---------- Motion helpers ----------
   "armed" is the state before an animation. Taking it away lets CSS play to the normal, visible state.
   With reduced motion nothing is ever armed, so the page simply shows the results. */

/** Run once, when the top of an element is well inside the window. */
function onView(element, action) {
  if (calm) return action();
  const watcher = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); action(); } }, { rootMargin: "0px 0px -24% 0px" });
  watcher.observe(element);
}
function reveal(element, then) {
  if (!calm) element.classList.add("armed");
  onView(element, () => { element.classList.remove("armed"); then?.(); });
}
/** Go back to the start without a transition, then play again. */
function replay(element) {
  if (calm) return;
  element.classList.add("armed");
  void element.offsetWidth; // let the browser draw the start
  element.classList.remove("armed");
}
/** Steps on a timer that can be stopped, for example when the visitor takes over. */
function player(steps, pause, show) {
  let timer = 0;
  const stop = () => { clearTimeout(timer); timer = 0; };
  const play = () => {
    stop();
    if (calm) return show(steps - 1);
    let i = 0;
    const next = () => { show(i); i += 1; timer = i < steps ? setTimeout(next, pause) : 0; };
    next();
  };
  return { play, stop, get on() { return timer !== 0; } };
}
function countUp(element, to, format, time = 900) {
  if (calm) { element.textContent = format(to); return; }
  const start = performance.now();
  const step = (now) => { const t = clamp((now - start) / time, 0, 1); element.textContent = format(to * (1 - (1 - t) ** 3)); if (t < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
$$("section > h2, .why-text > h2").forEach((h) => reveal(h));

/* ---------- The balance: a beam that swings, pans that hang, weights that drop ---------- */

/** part(list) says what the scale shows while only the weights in list have landed: [tilt, big text, small text] */
function balance(box, { items, labels, press, part, land }) {
  const small = box.clientWidth < 700;
  const W = small ? 440 : 1200, H = small ? 396 : 440, X = W / 2, Y = 62;
  const arm = small ? 112 : 362, half = small ? 104 : 226, drop = small ? 166 : 200;
  const shrink = small ? 0.8 : 1;
  const place = (list) => {
    // heaviest in the middle, like a tidy set of shop weights
    const order = [];
    [...list].sort((a, b) => b.size - a.size).forEach((w, i) => (i % 2 ? order.push(w) : order.unshift(w)));
    const wide = order.reduce((s, w) => s + w.wide * shrink + 5, -5);
    const fit = Math.min(1, (half * 2 - 14) / wide);
    let x = (-wide * fit) / 2;
    for (const w of order) { w.w = w.wide * shrink * fit; w.x = x + w.w / 2; x += w.w + 5 * fit; w.h = w.size * (small ? 0.9 : 1); }
  };
  const left = items.filter((w) => w.side < 0), right = items.filter((w) => w.side > 0);
  place(left); place(right);

  const weight = (w, i) => {
    const a = w.w / 2, h = w.h, font = Math.min(20, (w.w - 8) / (w.name.length * 0.54));
    return `<g class="weight" data-i="${i}">
      <path d="M${-9} ${-h} v-9 a9 9 0 0 1 18 0 v9" fill="none" stroke="${color(w.side)}" stroke-width="6"/>
      <path d="M${-a + 5} ${-h} h${w.w - 10} q5 0 5.5 5 L${a} ${-5} q0 5 -5 5 H${-a + 5} q-5 0 -5 -5 L${-a - 0.5} ${-h + 5} q.5 -5 5.5 -5z" fill="${color(w.side)}"/>
      <text y="${-h / 2 + font * 0.35}" fill="#fff" font-size="${font}" ${w.big ? 'class="big"' : ""}>${w.name}</text></g>`;
  };
  const pan = (side, list, label) => `<g data-pan="${side}">
      <path d="M0 0L${-half} ${drop}M0 0L${half} ${drop}" stroke="${INK}" stroke-width="3" fill="none"/>
      ${list.map((w) => weight(w, items.indexOf(w))).join("")}
      <path d="M${-half - 8} ${drop} h${half * 2 + 16} q-14 26 -60 26 h${-(half * 2 + 16) + 120} q-46 0 -60 -26z" fill="${INK}"/>
      <text y="${drop + 52}" font-size="${small ? 18 : 23}" fill="${INK}">${label}</text>
      <circle r="8" fill="${INK}"/></g>`;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escape(labels[0])} against ${escape(labels[1])}">
    <path d="M${X - 9} ${Y} L${X - 15} ${H - 62} H${X + 15} L${X + 9} ${Y}z" fill="${INK}"/>
    <path d="M${X - (small ? 92 : 128)} ${H - 4} q4 -62 ${small ? 60 : 84} -66 h${small ? 64 : 88} q${small ? 56 : 80} 4 ${small ? 60 : 84} 66z" fill="${INK}"/>
    <text class="big" x="${X}" y="${H - 34}" font-size="${small ? 24 : 27}" fill="#ffc42e" data-plate></text>
    <text x="${X}" y="${H - 13}" font-size="${small ? 15 : 16}" fill="#fff" data-plate2></text>
    <g data-beam><path d="M${-arm} -5 Q${-arm / 2} -11 0 -17 Q${arm / 2} -11 ${arm} -5 V5 Q${arm / 2} 9 0 17 Q${-arm / 2} 9 ${-arm} 5z" fill="${INK}"/>
      <path d="M-5 0 L0 92 L5 0z" fill="#ffc42e"/><circle r="21" fill="${INK}"/><circle r="9" fill="#ffc42e"/></g>
    ${pan(-1, left, labels[0])}${pan(1, right, labels[1])}</svg>`;

  const beam = $("[data-beam]", box), pans = [$('[data-pan="-1"]', box), $('[data-pan="1"]', box)], groups = $$(".weight", box);
  const state = { tilt: 0, speed: 0, goal: 0, text: ["", ""], started: false };
  items.forEach((w, i) => { w.on = true; w.down = calm; w.y = calm ? 0 : -190; w.v = 0; w.wait = (w.turn ?? i) * 15; });
  const down = () => items.filter((w) => w.on && w.down);
  const settled = () => items.every((w) => !w.on || w.down);
  const plate = () => { const [, big, line] = settled() ? [0, ...state.text] : part(down()); $("[data-plate]", box).textContent = big; $("[data-plate2]", box).textContent = line; };
  const draw = () => {
    beam.setAttribute("transform", `translate(${X} ${Y}) rotate(${state.tilt})`);
    const a = (state.tilt * Math.PI) / 180;
    pans[0].setAttribute("transform", `translate(${X - Math.cos(a) * arm} ${Y - Math.sin(a) * arm})`);
    pans[1].setAttribute("transform", `translate(${X + Math.cos(a) * arm} ${Y + Math.sin(a) * arm})`);
    groups.forEach((g) => {
      const w = items[+g.dataset.i];
      g.setAttribute("transform", `translate(${w.x} ${drop + w.y})`);
      g.style.opacity = w.on ? clamp((w.y + 190) / 60, 0, 1) : clamp(1 + w.y / 70, 0, 1);
      g.style.pointerEvents = w.on ? "" : "none";
    });
  };
  /** One sixtieth of a second. Returns true while something still moves. */
  const tick = () => {
    const goal = settled() ? state.goal : part(down())[0];
    state.speed = (state.speed + (goal - state.tilt) * 0.028) * 0.93;
    state.tilt += state.speed;
    let moving = Math.abs(state.speed) > 0.004 || Math.abs(goal - state.tilt) > 0.02;
    for (const w of items) {
      if (w.on) {
        if (w.wait > 0) { w.wait -= 1; moving = true; continue; }
        if (w.y < 0 || w.v) { w.v += 1.5; w.y += w.v; moving = true; }
        if (w.y >= 0) {
          w.y = 0;
          if (!w.down) { w.down = true; state.speed += w.side * 0.16; plate(); land?.(w); }  // the pan feels every hit
          w.v = w.v > 5 ? -w.v * 0.2 : 0;
        }
      } else if (w.y > -90) { w.y -= 6; w.v = 0; moving = true; }
    }
    return moving;
  };
  let running = false, last = 0, owed = 0;
  const step = (now) => {
    owed = Math.min(owed + now - last, 80); last = now;
    let moving = true;
    while (owed >= 1000 / 60 && moving) { owed -= 1000 / 60; moving = tick(); }
    draw();
    running = moving;
    if (moving) requestAnimationFrame(step);
  };
  const go = () => {
    if (calm) { state.tilt = state.goal; items.forEach((w) => { w.y = w.on ? 0 : -90; w.down = w.on; }); draw(); plate(); return; }
    plate();
    if (!running) { running = true; last = performance.now(); owed = 0; requestAnimationFrame(step); }
  };
  if (press) groups.forEach((g) => g.addEventListener("click", () => press(items[+g.dataset.i])));
  draw();
  return { tip(degrees, big, line) { state.goal = degrees; state.text = [big, line]; go(); } };
}

/* ---------- Hero ---------- */

const push = Object.fromEntries(data.sample.parts.map((p) => [p.term, p.push]));
const heroItems = data.sample.parts.filter((p) => !p.term.includes(" ") && Math.abs(p.push) > (innerWidth < 760 ? 0.19 : 0.12))
  .map((p) => ({ name: p.term, side: Math.sign(p.push), size: 42 + Math.abs(p.push) * 88, wide: 34 + p.term.length * 10.4 + Math.abs(p.push) * 24 }));
const order = pieces(data.sample.text).map((t) => t.key);
[...heroItems].sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name)).forEach((w, i) => { w.turn = i + 1; w.push = push[w.name]; });
const words = $("#hero-words"), hint = $("#hero-hint"), reset = $("#hero-reset");
words.innerHTML = pieces(data.sample.text).map((t) => {
  const item = heroItems.find((w) => w.name === t.key);
  return item ? `<button type="button" aria-pressed="true" class="${item.side > 0 ? "pos" : ""} ${calm ? "" : "waiting"}" data-w="${t.key}">${t.text}</button>` : escape(t.text);
}).join("");
const hero = balance($("#hero-scale"), { items: heroItems, labels: ["Pushes to negative", "Pushes to positive"], press: (w) => toggle(w),
  part: (list) => tipFor(sigmoid(data.sample.start + list.reduce((sum, w) => sum + w.push, 0))),
  land: (w) => wordFor(w).classList.remove("waiting") });
function tipFor(p) { const v = verdict(p); return [(p - 0.5) * 21, v.sure, v.name.toLowerCase()]; }
function wordFor(w) { return $(`[data-w="${w.name}"]`, words); }
const showHero = (p) => hero.tip(...tipFor(p));
showHero(data.sample.positive);

function toggle(item) {
  item.on = !item.on;
  item.v = item.wait = 0;
  item.down = false;
  wordFor(item).classList.remove("waiting");
  wordFor(item).setAttribute("aria-pressed", item.on);
  reset.hidden = heroItems.every((w) => w.on);
  reweigh();
}
function reweigh() {
  const off = heroItems.filter((w) => !w.on).map((w) => w.name), p = data.sample.without[[...off].sort().join(" ")], v = verdict(p);
  showHero(p);
  hint.textContent = off.length ? `Without ${off.map((w) => `“${w}”`).join(", ")}: ${v.sure} ${v.name.toLowerCase()}.` : "Press a word to take its weight off the scale.";
}
words.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) toggle(heroItems.find((w) => w.name === b.dataset.w)); });
reset.addEventListener("click", () => { heroItems.filter((w) => !w.on).forEach((w, i) => { w.on = true; w.down = false; w.v = 0; w.wait = i * 8; }); $$("button", words).forEach((b) => b.setAttribute("aria-pressed", "true")); reset.hidden = true; $("button", words).focus(); reweigh(); });

/* ---------- Coloured reviews ---------- */

function markWords(text, scores) {
  const top = Math.max(...Object.values(scores).map(Math.abs), 1e-9);
  let n = 0;
  return pieces(text).map((t) => {
    const v = scores[t.key] ?? 0, s = Math.abs(v) / top;
    return s > 0.12 ? `<mark class="${v > 0 ? "pos" : ""}" style="--s:${Math.round(30 + s * 70)}%;--i:${n++}" title="${signed(v, 3)}">${escape(t.text)}</mark>` : escape(t.text);
  }).join("");
}
$("#why-marked").innerHTML = markWords(data.sample.text, data.examples[0].models[LOGREG].LIME);
reveal($("#why-marked"));
reveal($(".receipt"));

/* ---------- Cleaning ---------- */

const cleanText = $("#clean-text"), cleanSteps = $("#clean-steps"), stages = [...data.cleaning, { step: "Clean text", text: data.cleaning.at(-1).text }];
cleanSteps.innerHTML = stages.map((c, i) => `<button type="button" aria-pressed="${!i}">${c.step}</button>`).join("");
function showClean(i) {
  $$("button", cleanSteps).forEach((b, n) => b.setAttribute("aria-pressed", n === i));
  cleanText.innerHTML = i ? difference(stages[i - 1].text, stages[i].text)
    .map((w) => ({ same: escape(w.text), gone: `<del>${escape(w.text)}</del>`, new: `<ins>${escape(w.text)}</ins>` })[w.state]).join(" ") : escape(stages[0].text);
}
const washing = player(stages.length, 1900, showClean);
cleanSteps.addEventListener("click", (e) => { const i = $$("button", cleanSteps).indexOf(e.target); if (i >= 0) { cleanText.setAttribute("aria-live", "polite"); washing.stop(); showClean(i); } });
$("#clean-again").addEventListener("click", washing.play);
onView(cleanText, () => { if (!calm) washing.play(); });

/* ---------- How rare is a word ---------- */

{
  const irons = $$("#shelf .iron"), hundred = $("#hundred"), shelf = $("#shelf"), total = data.dataset.train;
  hundred.innerHTML = "<i></i>".repeat(100);
  const squares = $$("i", hundred);
  const show = (i) => {
    const share = (data.found_in[i] / total) * 100;
    irons.forEach((b, n) => b.setAttribute("aria-pressed", n === i));
    squares.forEach((q, n) => q.style.setProperty("--f", clamp(share - n, 0, 1)));
    $("#found-text").innerHTML = `<strong>“${data.rarity[i][0]}”</strong> is in ${count(data.found_in[i])} of ${count(total)} reviews. That is ${share >= 1 ? Math.round(share) + " in every 100" : "less than 1 in every 100"}, so it is ${share > 50 ? "very light" : share > 10 ? "light" : share > 3 ? "heavy" : "very heavy"}.`;
  };
  const tour = player(irons.length, 1300, show);
  show(calm ? irons.length - 1 : 0);
  shelf.addEventListener("click", (e) => { const i = irons.indexOf(e.target.closest(".iron")); if (i >= 0) { $("#found-text").setAttribute("role", "status"); tour.stop(); show(i); } });
  reveal(shelf);
  onView(hundred, () => { if (!calm) tour.play(); });
  reveal($("#formula"));
}

/* ---------- What Logistic Regression learned ---------- */

reveal($("#racks"));

/* ---------- The sum ---------- */

{
  const shown = data.sample.parts.slice(0, 8), rest = data.sample.total - data.sample.start - shown.reduce((s, p) => s + p.push, 0);
  const rows = [{ name: "start value", v: data.sample.start }, ...shown.map((p) => ({ name: p.term, v: p.push, part: p })), { name: "all other words", v: rest }];
  let sum = 0;
  for (const s of rows) { s.from = sum; sum += s.v; s.to = sum; }
  const low = Math.min(...rows.map((s) => s.to)), high = Math.max(0.05, ...rows.map((s) => s.to)), span = high - low;
  const rung = (name, v, from, to, extra = "") => `<div class="rung ${extra} ${v < 0 ? "minus" : ""}"><span>${name}</span><i style="--l:${((Math.min(from, to) - low) / span) * 100}%;--w:max(3px, ${(Math.abs(to - from) / span) * 100}%);--c:${color(v)}"></i><b>${signed(v)}</b></div>`;
  const ladder = $("#ladder"), now = $("#now");
  ladder.innerHTML = rows.map((s) => rung(s.name, s.v, s.from, s.to)).join("") + rung("total", sum, 0, sum, "total");
  const rungs = $$(".rung", ladder);

  // The S-curve: total score on the way across, chance of positive on the way up
  const W = 420, H = 250, x = (v) => 16 + ((v + 4) / 8) * (W - 32), y = (p) => 200 - p * 180;
  const line = Array.from({ length: 81 }, (_, i) => i / 10 - 4).map((v, i) => `${i ? "L" : "M"}${x(v).toFixed(1)} ${y(sigmoid(v)).toFixed(1)}`).join("");
  $("#curve").innerHTML = `<path d="M16 200H${W - 16}M16 ${y(0.5)}H${W - 16}" stroke="${INK}" stroke-width="2" stroke-dasharray="2 7" stroke-linecap="round"/>
    <path d="${line}" fill="none" stroke="${INK}" stroke-width="6" stroke-linecap="round"/>
    <g font-size="16" fill="${INK}"><text x="16" y="${y(0.5) - 10}">50%</text><text x="16" y="${H - 28}">−4</text><text x="${x(0)}" y="${H - 28}" text-anchor="middle">0</text><text x="${W - 16}" y="${H - 28}" text-anchor="end">+4</text><text x="${x(0)}" y="${H - 6}" text-anchor="middle">total score</text></g>
    <circle r="13" stroke="#fff" stroke-width="4" data-dot/><text class="dot-text" x="16" y="38" font-size="26" data-dot-text></text>`;
  const dot = $("[data-dot]"), dotText = $("[data-dot-text]");
  let at = sum, frame = 0;
  const put = (v) => {
    at = v;
    const p = sigmoid(v);
    dot.setAttribute("cx", x(v)); dot.setAttribute("cy", y(p)); dot.setAttribute("fill", p < 0.5 ? RED : BLUE);
    dotText.textContent = `${percent(p)} positive`;
  };
  const slide = (to) => {
    cancelAnimationFrame(frame);
    if (calm) return put(to);
    const from = at, start = performance.now();
    const step = (t) => { const k = clamp((t - start) / 450, 0, 1); put(from + (to - from) * (1 - (1 - k) ** 3)); if (k < 1) frame = requestAnimationFrame(step); };
    frame = requestAnimationFrame(step);
  };
  const show = (i) => {
    rungs.forEach((g, n) => { g.classList.toggle("armed", n > i); g.toggleAttribute("data-now", n === i && i < rows.length); });
    const s = rows[i];
    if (!s) { now.innerHTML = `Total <strong>${signed(sum)}</strong> means <strong>${percent(1 - data.sample.positive)} negative</strong>`; slide(sum); return; }
    now.innerHTML = s.part ? `“${s.name}”: TF-IDF ${s.part.tfidf.toFixed(2)} × weight ${signed(s.part.weight, 1)} = <strong>${signed(s.v)}</strong>` : `${s.name[0].toUpperCase() + s.name.slice(1)}: <strong>${signed(s.v)}</strong>`;
    slide(s.to);
  };
  const adding = player(rungs.length, 1000, show);
  show(calm ? rungs.length - 1 : 0);
  $("#sum-again").addEventListener("click", adding.play);
  onView(ladder, () => { if (!calm) adding.play(); });
}

/* ---------- DistilBERT ---------- */

// "love" and "hated" start in each other's place, then trade places
{
  const [first, second] = $$("#swap .quote"), box = $("#swap");
  const mark = (p) => { p.innerHTML = p.textContent.replace(/\b(love|hate)d?\b/g, (w) => `<span class="trade ${w[0] === "l" ? "pos" : ""}">${w}</span>`); };
  mark(first); mark(second);
  reveal(box, () => {
    if (calm) return;
    const [a, b] = $$(".trade", second), p = a.getBoundingClientRect(), q = b.getBoundingClientRect(), dx = q.x - p.x, dy = q.y - p.y, up = p.height * 0.9;
    const move = (el, x, y, bend) => el.animate([{ transform: `translate(${x}px, ${y}px)` }, { transform: `translate(${x}px, ${y}px)`, offset: 0.35, easing: "cubic-bezier(.65, 0, .35, 1)" }, { transform: `translate(${x / 2}px, ${y / 2 + bend}px)`, offset: 0.7, easing: "cubic-bezier(.16, 1, .3, 1)" }, { transform: "none" }], { duration: 1700, fill: "backwards" });
    move(a, dx, dy, -up); move(b, -dx, -dy, up);
  });
}

{
  const { words: names, layers } = data.bert.attention[0], small = innerWidth < 820;
  const gap = small ? 34 : 92, W = names.length * gap, base = small ? 170 : 290, tall = small ? 92 : 42;
  let chosen = names.indexOf("loved"), layer = 2;
  const box = $("#arcs");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${base + tall + 8}"><g data-lines></g>${names.map((w, i) => `<g role="button" tabindex="0" data-i="${i}" aria-label="${w}"><rect x="${i * gap + 3}" y="${base}" width="${gap - 6}" height="${tall}" rx="6"/><text ${small ? `transform="translate(${(i + 0.5) * gap + 5} ${base + tall / 2}) rotate(-90)" style="font-size:16px"` : `x="${(i + 0.5) * gap}" y="${base + 27}"`}>${w}</text></g>`).join("")}</svg>`;
  const show = () => {
    const row = layers[layer][chosen], top = Math.max(...row.filter((_, i) => i !== chosen));
    $("[data-lines]", box).innerHTML = row.map((v, i) => {
      if (i === chosen) return "";
      const a = (chosen + 0.5) * gap, b = (i + 0.5) * gap, high = base - 8 - Math.abs(i - chosen) * (base / names.length) * 1.28;
      return `<path d="M${a} ${base - 4} C${a} ${high} ${b} ${high} ${b} ${base - 4}" pathLength="1" stroke-width="${1 + (v / top) * (small ? 6 : 13)}" opacity="${0.25 + (v / top) * 0.75}"/>`;
    }).join("");
    $$("g[role]", box).forEach((g, i) => g.setAttribute("aria-pressed", i === chosen));
    $("#layer-out").textContent = layer + 1;
  };
  // Read the sentence word by word and finish on "loved"
  const order = [...names.keys()].filter((i) => i !== chosen).concat(chosen), look = $("#look-again");
  const reading = player(order.length, 1100, (i) => { chosen = order[i]; show(); if (i === order.length - 1) label(false); });
  const label = (on) => { $("span", look).textContent = on ? "Stop" : "Read word by word"; look.classList.toggle("stop", on); };
  const read = () => { label(true); reading.play(); };
  const take = () => { reading.stop(); label(false); };
  look.addEventListener("click", () => (reading.on ? take() : read()));
  onView(box, () => { if (!calm) read(); });
  const pick = (e) => { const g = e.target.closest("g[role]"); if (g) { take(); chosen = +g.dataset.i; show(); } };
  box.addEventListener("click", pick);
  box.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(e); } });
  $("#layer").addEventListener("input", (e) => { take(); layer = e.target.value - 1; show(); });
  show();

  const loss = $("#loss"), L = small ? 340 : 600;
  loss.setAttribute("viewBox", `0 0 ${L} 220`);
  loss.innerHTML = `<path d="${curve(data.bert.loss, L, 200)}" fill="none" stroke="#ffc42e" stroke-width="6" stroke-linejoin="round" pathLength="1" class="line"/>
    <path d="M0 200H${L}" stroke="#fff" stroke-width="2"/><path d="M${L / 2} 20V200" stroke="#fff" stroke-dasharray="4 6"/>
    <g fill="#fff" font-size="16" font-family="Sofia Sans"><text x="0" y="218">start</text><text x="${L / 2}" y="218" text-anchor="middle">second reading begins</text><text x="${L}" y="218" text-anchor="end">5,000 steps</text></g>`;
  reveal(loss);
}

/* ---------- Mistakes on the scale ---------- */

{
  const wrong = (n) => data.metrics[n].confusion[1] + data.metrics[n].confusion[2];
  const a = wrong(LOGREG), b = wrong(BERT), box = $("#error-scale");
  const make = (n, side) => ({ name: `${n} mistakes`, side, big: true, size: n / 7.6, wide: n / 3.4 });
  const scale = balance(box, { items: [make(a, -1), make(b, 1)], labels: [LOGREG, BERT],
    part: (list) => (list.length ? [-9, String(a), "mistakes"] : [0, "", ""]) });
  const tip = () => scale.tip(-((a - b) / (a + b)) * 62, `−${Math.round(((a - b) / a) * 100)}%`, "mistakes");
  onView(box, tip);
  reveal($("#split"));
  $$(".compare tbody td:nth-child(2)").forEach((cell) => { const to = parseFloat(cell.textContent); onView(cell, () => countUp(cell, to, (v) => v.toFixed(2) + "%", 1400)); });
}

/* ---------- LIME and SHAP ---------- */

$("#trials").innerHTML = data.lime.trials.slice(0, 5).map((t, n) => {
  const v = verdict(t.positive[BERT]);
  return `<li style="--i:${n}"><span>${data.lime.words.map((w, i) => (t.kept[i] ? w : `<s>${w}</s>`)).join(" ")}</span><b style="color:${v.positive ? BLUE : RED}">${v.sure}<small>${v.name.toLowerCase()}</small></b></li>`;
}).join("");
reveal($("#trials"));
$("#lime-again").addEventListener("click", () => replay($("#trials")));
{
  const top = strongest(data.examples[0].models[BERT].SHAP, 7), most = Math.abs(top[0][1]);
  $("#shares").innerHTML = top.map(([w, v], n) => { const s = (Math.abs(v) / most) * 50; return `<div class="share ${v < 0 ? "minus" : ""}" style="--i:${n}"><span>${w}</span><i style="--l:${v < 0 ? 50 - s : 50}%;--w:${s}%;--c:${color(v)}"></i><b>${signed(v)}</b></div>`; }).join("")
    + `<p class="note">Shares for DistilBERT on the sample review. Left is negative, right is positive.</p>`;
  reveal($("#shares"));
}

/* ---------- Testing the reasons ---------- */

reveal($("#falls"), () => $$("#falls .fall b").forEach((b) => { const to = Math.abs(parseFloat(b.textContent.slice(1))); countUp(b, to, (v) => `−${v.toFixed(1)} points`, 1300); }));

/* ---------- Try it ---------- */

const form = $("#form"), review = $("#review"), status = $("#status"), results = $("#results"), submit = $("#form [type=submit]"); // no form in the online copy
$("#picks").innerHTML = data.examples.map((e, i) => `<button type="button" data-i="${i}">${e.note}</button>`).join("");
$("#picks").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const { text } = data.examples[b.dataset.i]; if (review) review.value = text; run(text); });
form?.addEventListener("submit", (e) => { e.preventDefault(); run(review.value.trim()); });

let round = 0;
const drawn = new Set(); // what is already on screen, so only new parts animate
const fresh = (key) => { const first = !drawn.has(key); drawn.add(key); return first ? "fresh" : ""; };
async function run(text) {
  const mine = ++round;
  if (!text) { status.textContent = "Write a review first."; review.focus(); return; }
  if (submit) submit.disabled = true;
  results.innerHTML = ""; drawn.clear(); status.textContent = "Reading the review…";
  try { await analyse(text, data, (s) => mine === round && show(s), () => mine === round); }
  catch (error) { if (mine === round) status.textContent = error.message; }
  if (mine === round && submit) submit.disabled = false;
}
function show({ text, models, done }) {
  status.textContent = done ? "Red words push to negative. Blue words push to positive." : "Answers are ready. Finding the reasons takes about 20 seconds…";
  results.innerHTML = `${review ? "" : `<p class="chosen">“${escape(text)}”</p>`}` + [LOGREG, BERT].map((name) => {
    const m = models[name];
    if (!m) return `<div class="result"><h3>${name}</h3><p>Not installed on this computer. See README.md.</p></div>`;
    const v = verdict(m.positive);
    return `<div class="result"><h3>${name}</h3><p class="answer">${v.sure} ${v.name.toLowerCase()}</p><div class="bar ${fresh(name)}"><i style="width:${m.positive * 100}%"></i></div>
      ${["LIME", "SHAP"].map((k) => `<div class="why-words"><h4>Reasons from ${k}</h4><p class="${m[k] ? fresh(name + k) : "busy"}">${m[k] ? markWords(text, m[k]) : "Working on it…"}</p></div>`).join("")}</div>`;
  }).join("");
}

/* ---------- Which section are we in: the marker slides under its name ---------- */

const nav = $(".top nav"), marker = $(".top .marker"), links = $$(".top a[href^='#']"), sections = links.map((a) => $(a.hash));
let current = -1;
function whereAmI() {
  const line = innerHeight * 0.4;
  let i = sections.findLastIndex((s) => s.getBoundingClientRect().top <= line);
  if (i === current) return;
  current = i;
  links.forEach((a, n) => (n === i ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
  place();
}
function place() {
  const a = links[current], plain = a && !a.classList.contains("go");
  marker.style.opacity = plain ? 1 : 0;
  if (!a) { nav.scrollTo({ left: 0 }); return; }
  if (plain) { marker.style.width = a.offsetWidth + "px"; marker.style.transform = `translateX(${a.offsetLeft}px)`; }
  nav.scrollTo({ left: a.offsetLeft - (nav.clientWidth - a.offsetWidth) / 2, behavior: calm ? "auto" : "smooth" });
}
addEventListener("scroll", whereAmI, { passive: true });
addEventListener("resize", place);
document.fonts.ready.then(place);
whereAmI();
