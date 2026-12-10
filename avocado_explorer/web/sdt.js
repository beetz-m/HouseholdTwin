/* The explorer's SDT tab: the avocado's semantic digital twin, level by level (docs/AVOCADO_SDT_LEVEL.md).
   Data: avocado_explorer/sdt_api.py, live (api/sdt/...) or recorded beside the page (sdt_*.json, the static copy).
   KNOWLEDGE = the explorer's own facts (template configurations and changes, keyed by the IRIs of the KnowRob answers,
   drawn in 3D with state(C) and animate(T)); COMPUTED = curves computed by the twin's modules. */
(() => {
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const T = { built: false, view: "levels", layers: null, auto: null, laws: null, sel: null, consts: {}, limit: 1.0, timer: null };

function h(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function el(tag, attrs = {}, text) { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; }
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
async function getJSON(live, file) {
  const ex = window.EXPLORER;
  if (ex && !ex.isStatic()) { try { const r = await fetch(live, { cache: "no-store" }); if (r.ok) return await r.json(); } catch (e) { /* fall back */ } }
  const r = await fetch(file); if (!r.ok) throw new Error(file + " " + r.status); return r.json();
}
function show(cmds) { if (window.EXPLORER) window.EXPLORER.applyView(cmds); }

/* --------------------------------------------------------------------------------------------- the tab */
async function render() {
  const host = $("tab-sdt");
  if (!T.built) {
    T.built = true;
    const v = new URLSearchParams(location.search).get("sdt"); if (["levels", "automaton", "laws"].includes(v)) T.view = v;
    host.replaceChildren(h("div", "sdt-intro", "Loading the twin's levels …"));
    try {
      [T.layers, T.auto, T.laws] = await Promise.all([getJSON("api/sdt/layers", "sdt_layers.json"),
        getJSON("api/sdt/automaton", "sdt_automaton.json"), getJSON("api/sdt/laws", "sdt_laws.json")]);
    } catch (e) { host.replaceChildren(h("div", "empty", "The SDT data is missing: run avocado_explorer/sdt_api.py (" + e.message + ").")); return; }
  }
  host.replaceChildren();
  host.append(h("p", "sdt-intro", "One Hass avocado as a semantic digital twin: its register, anatomy, materials and laws, the hybrid " +
    "automaton a simulator runs, and how the robot perceives and believes. Facts marked KNOWLEDGE are the explorer's own; " +
    "curves marked COMPUTED come live from the twin's modules. Everything is SIMULATION."));
  const nav = h("div", "chapters");
  for (const [k, label] of [["levels", "Levels of the twin"], ["automaton", "Hybrid automaton"], ["laws", "Laws and seed release"]]) {
    const b = h("button", "chap" + (T.view === k ? " on" : ""), label);
    b.onclick = () => { T.view = k; T.sel = null; render(); };
    nav.append(b);
  }
  host.append(nav);
  if (T.view === "levels") host.append(levels());
  if (T.view === "automaton") host.append(automaton());
  if (T.view === "laws") host.append(lawsView());
}
window.renderSDT = render;

/* rows = layers (top to bottom), each row centred; natural size, the box scrolls if the panel is narrower */
function layered(rows, W, H, GX, GY, label) {
  const keys = Object.keys(rows).map(Number).sort((a, b) => a - b);
  const nmax = Math.max(...keys.map((k) => rows[k].length)), VW = nmax * (W + GX) + 8, VH = keys.length * (H + GY) + 4;
  const svg = el("svg", { viewBox: `0 0 ${VW} ${VH}`, width: VW, height: VH, class: "sdt-graph", role: "img", "aria-label": label });
  const pos = {};
  keys.forEach((k, ri) => { const list = rows[k], off = (VW - list.length * (W + GX)) / 2;
    list.forEach((id, ci) => { pos[id] = { x: off + ci * (W + GX) + GX / 2, y: ri * (H + GY) + 4 }; }); });
  return { svg, pos };
}
function vpath(p, q, W, H) {
  const x1 = p.x + W / 2, y1 = p.y + H, x2 = q.x + W / 2, y2 = q.y - 3, my = (y1 + y2) / 2;
  return `M${x1} ${y1} C${x1} ${my} ${x2} ${my} ${x2} ${y2}`;
}

/* --------------------------------------------------------------------------------------------- levels */
const GO = { template: "automaton", materials: "laws", laws: "laws", anatomy: "parts", usd: "parts" };
function levels() {
  const box = h("div", "sdt-box"), L = T.layers;
  box.append(h("h3", "", "How the levels build on each other"));
  // layers by longest path from the register
  const ids = L.layers.map((x) => x.id), depth = Object.fromEntries(ids.map((i) => [i, 0]));
  for (let it = 0; it < ids.length; it++) for (const [a, b] of L.edges) depth[b] = Math.max(depth[b], depth[a] + 1);
  const cols = {}; for (const i of ids) (cols[depth[i]] = cols[depth[i]] || []).push(i);
  const W = 176, H = 44, GX = 18, GY = 26;
  const { svg, pos } = layered(cols, W, H, GX, GY, "levels of the avocado SDT");
  for (const [a, b] of L.edges) svg.append(el("path", { d: vpath(pos[a], pos[b], W, H), fill: "none", stroke: css("--muted"), "stroke-opacity": 0.6, "stroke-width": 1.3 }));
  const info = h("div", "sdt-detail");
  for (const ly of L.layers) {
    const p = pos[ly.id], g = el("g", { class: "sdt-node", tabindex: 0, role: "button", "aria-label": ly.name });
    g.append(el("rect", { x: p.x, y: p.y, width: W, height: H, rx: 7, fill: css("--panel2"), stroke: GO[ly.id] ? css("--accent") : css("--line") }));
    g.append(el("text", { x: p.x + 9, y: p.y + 19, fill: css("--text"), "font-size": 12, "font-weight": 600 }, ly.name));
    g.append(el("text", { x: p.x + 9, y: p.y + 35, fill: css("--muted"), "font-size": 10 }, ly.module));
    const pick = () => {
      info.replaceChildren(h("h3", "", ly.name), h("p", "", ly.role), h("div", "mono", ly.module));
      const go = GO[ly.id];
      if (go) { const b = h("button", "primary", go === "parts" ? "Open the part tree" : go === "automaton" ? "Open the hybrid automaton" : "Open the laws");
        b.onclick = () => { if (go === "parts") window.EXPLORER.setTab("explore"); else { T.view = go; render(); } }; info.append(b); }
    };
    g.addEventListener("click", pick); g.addEventListener("keydown", (e) => { if (e.key === "Enter") pick(); });
    svg.append(g);
  }
  const wrap = h("div", "sdt-scroll"); wrap.append(svg); box.append(wrap);
  const st = L.register.status, tot = L.register.entries;
  const reg = h("div", "sdt-detail");
  reg.append(h("h3", "", `The register: ${tot} entries`));
  const bar = h("div", "sdt-bar");
  const colours = { SOURCED: "--ok", "SOURCED-VERIFY": "--accent", STANDARD: "--blue", DERIVED: "--blue", ANALOGUE: "--warn", TYPICAL: "--muted", ILLUSTRATIVE: "--bad" };
  for (const [k, n] of Object.entries(st).sort((a, b) => b[1] - a[1])) {
    const s = h("span"); s.style.width = (100 * n / tot) + "%"; s.style.background = css(colours[k] || "--muted"); s.title = `${k} ${n}`; bar.append(s);
  }
  reg.append(bar, h("div", "sdt-legend", Object.entries(st).map(([k, n]) => `${k.toLowerCase()} ${n}`).join(" · ")));
  info.append(h("p", "", "Click a level. Accented levels open their own view."));
  box.append(info, reg);
  return box;
}

/* --------------------------------------------------------------------------------------------- hybrid automaton */
function automaton() {
  const A = T.auto, box = h("div", "sdt-box");
  box.append(h("h3", "", "The scene-graph template as a hybrid automaton"));
  const kv = h("div", "sdt-kv");
  for (const [k, v] of [["Modes", `configurations of pieces and breakable bonds: ${A.totals.configurations}, collapsed here into ${A.totals.modes} preparation modes`],
    ["Flows", "contact dynamics the simulator computes from the pieces' masses, inertias and collision compounds (from the anatomical label field)"],
    ["Guards", "contact steps break a bond when its load reaches the capacity the process laws give; event steps (cuts, peeling) let the law decide"],
    ["Resets", `the L3 axiom branch the law selected: ${A.totals.changes} structural changes`]]) { kv.append(h("div", "k", k), h("div", "", v)); }
  box.append(kv);
  const maxd = Math.max(...A.nodes.map((n) => n.depth));
  const cols = {}; for (const n of A.nodes) (cols[n.depth] = cols[n.depth] || []).push(n);
  const W = 176, H = 40, GX = 14, GY = 30;
  const ids = {}; for (const [d, list] of Object.entries(cols)) ids[d] = list.map((n) => n.id);
  const { svg, pos } = layered(ids, W, H, GX, GY, "preparation modes and transitions");
  const loops = {};
  for (const e of A.edges) {
    if (e.loop) { loops[e.frm] = (loops[e.frm] || 0) + e.n; continue; }
    const p = pos[e.frm], q = pos[e.to]; if (!p || !q) continue;
    const x2 = q.x + W / 2, y2 = q.y;
    const col = e.mode === "CONTACT" ? css("--warn") : css("--blue");
    const path = el("path", { d: vpath(p, q, W, H), fill: "none", stroke: col, "stroke-opacity": T.sel === e ? 1 : 0.75, "stroke-width": T.sel === e ? 3 : 1.5, class: "sdt-edge" });
    const hit = el("path", { d: path.getAttribute("d"), fill: "none", stroke: "transparent", "stroke-width": 10, class: "sdt-hit", tabindex: 0, role: "button", "aria-label": `${e.token} to ${e.to}` });
    const pick = () => { T.sel = e; detail(e, "edge"); render2(); };
    hit.addEventListener("click", pick); hit.addEventListener("keydown", (ev) => { if (ev.key === "Enter") pick(); });
    svg.append(path, hit, el("circle", { cx: x2, cy: y2 - 2, r: 2.5, fill: col }));
  }
  for (const n of A.nodes) {
    const p = pos[n.id], g = el("g", { class: "sdt-node", tabindex: 0, role: "button", "aria-label": n.label });
    const sel = T.sel === n;
    g.append(el("rect", { x: p.x, y: p.y, width: W, height: H, rx: 7, fill: n.id === A.start ? css("--accent") + "33" : css("--panel2"),
      stroke: sel ? css("--accent") : css("--line"), "stroke-width": sel ? 2 : 1 }));
    const words = n.label.split(", ");
    g.append(el("text", { x: p.x + 8, y: p.y + 16, fill: css("--text"), "font-size": 11, "font-weight": 600 }, words[0]));
    const sub = words.slice(1).join(", "), cut = sub.length > 31 ? sub.slice(0, 30) + "…" : sub;
    g.append(el("title", {}, n.label + (n.n > 1 ? ` (${n.n} configurations)` : "") + (loops[n.id] ? `, ${loops[n.id]} changes within the mode` : "")));
    g.append(el("text", { x: p.x + 8, y: p.y + 31, fill: css("--muted"), "font-size": 10 }, cut));
    const tag = el("text", { x: p.x + W - 7, y: p.y + 14, "font-size": 9.5, "text-anchor": "end", fill: css("--muted") });
    if (n.n > 1) tag.append(el("tspan", {}, `×${n.n}`));
    if (loops[n.id]) tag.append(el("tspan", { fill: css("--warn"), dx: n.n > 1 ? 5 : 0 }, `↻${loops[n.id]}`));
    g.append(tag);
    const pick = () => { T.sel = n; detail(n, "node"); render2(); };
    g.addEventListener("click", pick); g.addEventListener("keydown", (ev) => { if (ev.key === "Enter") pick(); });
    svg.append(g);
  }
  const wrap = h("div", "sdt-scroll"); wrap.append(svg); box.append(wrap);
  box.append(h("div", "sdt-legend", "amber: contact step (a bond breaks at its capacity) · blue: event step (the law decides) · ×n: concrete configurations in the mode · ↻n: changes within the mode (e.g. peeling one more piece) · the start mode is tinted"));
  const det = h("div", "sdt-detail", ""); det.id = "sdt-auto-detail";
  det.append(h("p", "", "Click a mode to see its configurations (and draw one in 3D), or a transition to see its guard, its resets and to play a change."));
  box.append(det);
  if (T.sel) setTimeout(() => detail(T.sel, T.sel.frm ? "edge" : "node"), 0);
  return box;
}
function render2() { const host = $("tab-sdt"), y = host.scrollTop; render(); host.scrollTop = y; }

function detail(x, kind) {
  const det = $("sdt-auto-detail"); if (!det) return;
  det.replaceChildren();
  if (kind === "node") {
    det.append(h("h3", "", "Mode: " + x.label));
    const kv = h("div", "sdt-kv");
    for (const [k, v] of [["Configurations", `${x.n}${x.n > x.configs.length ? " (first " + x.configs.length + " listed)" : ""}`],
      ["Flow (one configuration)", `${x.flow.pieces} rigid pieces, ${x.flow.mass_g} g, ${x.flow.bonds} bonds, ${x.flow.servable} servable`],
      ["Damage marks", `${x.n_torn} with torn flesh, ${x.n_testa} with seed coat left in the cavity`]]) kv.append(h("div", "k", k), h("div", "", v));
    det.append(kv);
    const list = h("div", "sdt-chips");
    x.configs.forEach((c, i) => { const b = h("button", "", "Draw " + (i + 1)); b.title = c.key; b.disabled = !c.iri;
      b.onclick = () => show([{ op: "state", target: c.iri }]); list.append(b); });
    det.append(h("div", "k", "Draw a configuration in 3D (its pieces drawn apart)"), list);
  } else {
    const A = T.auto, lab = (id) => (A.nodes.find((n) => n.id === id) || {}).label || id;
    det.append(h("h3", "", `${x.token}: ${lab(x.frm)} → ${lab(x.to)}`));
    const kv = h("div", "sdt-kv");
    kv.append(h("div", "k", "Kind"), h("div", "", x.mode === "CONTACT" ? "contact step: the simulator resolves it; a bond breaks when its load reaches its capacity"
      : "event step: the simulator executes the tool motion, the law decides the outcome"));
    kv.append(h("div", "k", "Law"), h("div", "mono", x.law || "—"));
    const bonds = Object.entries(x.bonds);
    kv.append(h("div", "k", "Guard"), h("div", "", bonds.length ? bonds.map(([k, b]) => `${k}: breaks at ${b.torque_cap_Nm[0] === b.torque_cap_Nm[1] ? b.torque_cap_Nm[0] : b.torque_cap_Nm.join("–")} N·m (${b.n}×)`).join("; ")
      : "no bond: the outcome is the law's"));
    kv.append(h("div", "k", "Resets (branches)"), h("div", "", Object.entries(x.branches).map(([b, n]) => `${b} ${n}×`).join(" · ")));
    det.append(kv);
    const list = h("div", "sdt-chips");
    for (const c of x.changes) { const b = h("button", "", "Play: " + c.branch); b.disabled = !c.iri; b.title = c.id;
      b.onclick = () => show([{ op: "animate", target: c.iri }]); list.append(b); }
    det.append(h("div", "k", "Play a change in 3D (new pieces move out of the old ones, removed pieces fade)"), list);
  }
}

/* --------------------------------------------------------------------------------------------- laws */
function lawsView() {
  const L = T.laws, box = h("div", "sdt-box");
  box.append(h("h3", "", "Material functions and seed release over ripeness"));
  box.append(h("p", "", "The crack that frees the seed runs along the weaker path: the seed–flesh interface, which softens by its own " +
    "process, or the flesh. Two views of how strong a path is: the strength view (the material's shear strength) and the energy view " +
    "(a crack driven through the flesh layer: √(2μG/h)). COMPUTED by food/avocado_materials.py."));
  box.append(chart(L.curves.stage, [
    ["interface, strength view", L.curves.tau_si_kPa, "--warn", ""], ["flesh, strength view", L.curves.tau_f_kPa, "--accent", ""],
    ["interface, energy view", L.curves.energy_tau_si_kPa, "--warn", "4 3"], ["flesh, energy view", L.curves.energy_tau_f_kPa, "--accent", "4 3"]],
    "effective strength (kPa, log)", true, [1, 10, 100, 1000]));
  const R = L.release;
  for (const form of ["strength", "energy"]) {
    box.append(h("h3", "", `Twisting the halves apart at ${R.limit_Nm.toFixed(2)} N·m: ${form} view (${R.n_fruit} register fruit)`));
    box.append(stack(R.stage, R[form]));
  }
  box.append(h("div", "sdt-legend", "green: clean (crack along the interface) · amber: torn (into the flesh) · red: stuck (the torque needed exceeds the limit)"));
  const ctl = h("div", "sdt-detail"); ctl.append(h("h3", "", "What if …"));
  const live = window.EXPLORER && !window.EXPLORER.isStatic();
  if (!live) ctl.append(h("p", "", "The static copy shows the register's values; the local explorer recomputes with moved constants."));
  const sliders = [["robot's twist limit (N·m)", "limit", T.limit, 0.1, 3, 0.05],
    ...L.constants.filter((c) => ["flesh_shear_ratio", "interface_strength_ripe", "interface_softening_stage", "crack_kappa_twist"].includes(c.key))
      .map((c) => [`${c.key} (${c.unit}) ${c.status}`, c.key, +(+c.value).toPrecision(3), +(c.register / 4).toPrecision(2), +(c.register * 4 || 1).toPrecision(2), +((c.register * 4 - c.register / 4) / 200).toPrecision(2)])];
  for (const [label, key, val, lo, hi, step] of sliders) {
    const row = h("div", "sdt-sl"), lab = h("label", "", label), out = h("output", "", String(val)), inp = document.createElement("input");
    Object.assign(inp, { type: "range", min: lo, max: hi, step, value: val, disabled: !live, id: "sdt-" + key }); inp.setAttribute("aria-label", label);
    inp.oninput = () => { out.textContent = inp.value; if (key === "limit") T.limit = +inp.value; else T.consts[key] = +inp.value; recompute(); };
    row.append(lab, out, inp); ctl.append(row);
  }
  box.append(ctl);
  return box;
}
function recompute() {
  clearTimeout(T.timer);
  T.timer = setTimeout(async () => {
    const r = await fetch("api/sdt/laws", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ consts: T.consts, limit: T.limit }) });
    const d = await r.json(); if (d.error) return;
    T.laws = d; const host = $("tab-sdt"), y = host.scrollTop; render(); host.scrollTop = y;
  }, 150);
}
function chart(X, series, ylab, log, ticks) {
  const W = 520, H = 230, m = { l: 44, r: 12, t: 16, b: 24 };
  const xs = (x) => m.l + (x - 1) / 4 * (W - m.l - m.r);
  const lg = (v) => Math.log10(Math.max(v, 0.5)), lo = lg(ticks[0]), hi = lg(ticks[ticks.length - 1]);
  const ys = (v) => H - m.b - (lg(v) - lo) / (hi - lo) * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H + 12}`, class: "sdt-chart", role: "img", "aria-label": ylab });
  for (const t of ticks) { svg.append(el("line", { x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t), stroke: css("--line"), "stroke-dasharray": "2 3" }));
    svg.append(el("text", { x: m.l - 5, y: ys(t) + 3, "text-anchor": "end", fill: css("--muted"), "font-size": 10 }, t)); }
  for (const t of [1, 2, 3, 4, 5]) svg.append(el("text", { x: xs(t), y: H - 7, "text-anchor": "middle", fill: css("--muted"), "font-size": 10 }, t));
  svg.append(el("text", { x: m.l, y: 11, fill: css("--muted"), "font-size": 10 }, ylab));
  svg.append(el("text", { x: (m.l + W - m.r) / 2, y: H + 6, "text-anchor": "middle", fill: css("--muted"), "font-size": 10 }, "ripeness stage"));
  const leg = h("div", "sdt-legend");
  for (const [name, Y, col, dash] of series) {
    svg.append(el("path", { d: X.map((x, i) => (i ? "L" : "M") + xs(x).toFixed(1) + " " + ys(Y[i]).toFixed(1)).join(""), fill: "none", stroke: css(col), "stroke-width": 2, "stroke-dasharray": dash }));
    const s = h("span"); const i = h("i"); i.style.borderTop = `2px ${dash ? "dashed" : "solid"} ${css(col)}`; s.append(i, name); leg.append(s);
  }
  const wrap = h("div"); wrap.append(svg, leg); return wrap;
}
function stack(X, R) {
  const W = 520, H = 90, m = { l: 44, r: 10, t: 6, b: 20 };
  const xs = (x) => m.l + (x - 1) / 4 * (W - m.l - m.r), ys = (v) => H - m.b - v * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "sdt-chart", role: "img", "aria-label": "clean, torn, stuck over ripeness" });
  const layers = [["clean", "--ok"], ["torn", "--warn"], ["stuck", "--bad"]];
  let base = X.map(() => 0);
  for (const [k, col] of layers) {
    const top = base.map((b, i) => b + R[k][i]);
    const d = X.map((x, i) => (i ? "L" : "M") + xs(x).toFixed(1) + " " + ys(top[i]).toFixed(1)).join("") +
      X.slice().reverse().map((x, i) => "L" + xs(x).toFixed(1) + " " + ys(base[X.length - 1 - i]).toFixed(1)).join("") + "Z";
    svg.append(el("path", { d, fill: css(col), opacity: 0.8 }));
    base = top;
  }
  for (const t of [1, 2, 3, 4, 5]) svg.append(el("text", { x: xs(t), y: H - 5, "text-anchor": "middle", fill: css("--muted"), "font-size": 10 }, t));
  for (const t of [0, 0.5, 1]) svg.append(el("text", { x: m.l - 5, y: ys(t) + 3, "text-anchor": "end", fill: css("--muted"), "font-size": 10 }, t));
  return svg;
}
})();
