/* Avocado explorer: the twin instance's part graph in 3D (whole, quarter cut, halves; peel the layers) and the
   preparation's pieces on a board (halves, quarters, peeled quarters, slices: the kitchen's piece meshes), explained in
   chapters whose every fact is the answer to a KnowRob entity query, and a KnowRob console whose visualization goals
   (show, focus, label, cut) light up the parts; a query whose answer shows pieces turns the view to the board. One page for both runtimes: with the local server (server.py) the
   queries are answered live by krrood; as a static export (window.AX_STATIC) it shows the recorded answers
   (run_queries.py). Values from the knowledge base are set as text, never as markup. */
(() => {
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const COL = { answer: "#3fd0b4", red: "#f07167", amber: "#f0b44c", green: "#6fcf7f", blue: "#6aa8ff", grey: "#a3abb3" };
const PALETTE = ["#3fd0b4", "#6aa8ff", "#f0b44c", "#f07167", "#b9a8ff", "#6fcf7f", "#e58ad6", "#9ad1e8", "#d6c26a", "#ff9f6b"];
const PEEL = ["cuticle", "epidermis", "hypodermis", "skin_parenchyma", "stone_cell_layer", "flesh_outer", "flesh_middle",
  "flesh_inner", "endocarp", "outer_testa", "inner_testa"];
const SKIN = new Set(["cuticle", "epidermis", "hypodermis", "skin_parenchyma", "stone_cell_layer", "stem_button", "lenticels"]);
let STATIC = !!window.AX_STATIC;
const D = { parts: null, questions: null, answers: null, status: null, change: null };
const S = { tab: "explain", cut: "none", peel: 0, ghostSkin: false, view: [], rowFilter: null, chapter: null, q: null, sel: null, result: null };

/* ------------------------------------------------------------------ data */
async function getJSON(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(path + ": " + r.status);
  return r.json();
}
const api = (p) => STATIC ? { questions: "data/queries.json", answers: "data/answers.json" }[p] : "api/" + p;

/* ------------------------------------------------------------------ three.js */
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setClearColor(0x000000, 0);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.002, 5);
camera.up.set(0, 0, 1);
const controls = new THREE.OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.12;
scene.add(new THREE.HemisphereLight(0xf4f1ea, 0x2a3540, 0.75));
const key = new THREE.DirectionalLight(0xffffff, 0.85); key.position.set(0.35, -0.5, 0.6); scene.add(key);
const fillLight = new THREE.DirectionalLight(0xbfd4ff, 0.35); fillLight.position.set(-0.5, 0.4, 0.2); scene.add(fillLight);
const loader = new THREE.GLTFLoader();
const STATES = {};          // cut state -> {group, meshes: key -> [mesh]}
const HALF_SHIFT = 0.042;

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(r.height, 1); camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);

function loadGLB(url) {
  return new Promise((res, rej) => loader.load(url, (g) => {
    let m = null; g.scene.traverse((o) => { if (o.isMesh && !m) m = o; });
    if (!m) return rej(new Error("no mesh in " + url));
    m.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0, side: THREE.DoubleSide });
    m.geometry.computeVertexNormals();
    res(m);
  }, undefined, rej));
}

const GEO = {};                   // glb file -> promise of a mesh (configurations clone it with their own material)
function glbOnce(file) { if (!GEO[file]) GEO[file] = loadGLB(file); return GEO[file]; }

/* ------------------------------------------------------------------ piece configurations (change_kb.py) */
// state(C) draws a configuration of the scene-graph template: each piece a group of its tissue meshes, in the fruit's
// frame, drawn apart along the direction of its centre of mass; a free seed lies below. animate(T) moves the old
// configuration's pieces into the new one (build/web/changes.json, written by change_kb.py).
const EXPLODE = 0.024;
const isCfg = (n) => String(n).startsWith("cfg:");
function pieceOffset(cfg, p) {
  const d = new THREE.Vector3(...(p.dir || [0, 0, 0])), n = d.length();
  if (p.name === "Seed" && !cfg.bonds.some((b) => b.a === "Seed" || b.b === "Seed") && cfg.pieces.length > 1)
    return new THREE.Vector3(0, 0, -0.075);
  if (n < 1e-4 || cfg.pieces.length < 2) return new THREE.Vector3();
  return d.clone().multiplyScalar(EXPLODE / n).add(d.multiplyScalar(1.6));   // farther pieces spread farther (slices)
}
async function buildConfig(st, iri) {
  const cfg = D.change && D.change.configs[iri];
  if (!cfg) throw new Error("unknown configuration " + iri);
  st.pieces = {};
  const jobs = [];
  for (const p of cfg.pieces) {
    const g = new THREE.Group(); g.position.copy(pieceOffset(cfg, p)); g.userData.home = g.position.clone();
    st.group.add(g); st.pieces[p.name] = g;
    for (const k of p.meshes) {
      const [piece, tissue] = k.split("/");
      const rec = D.parts.pieces && D.parts.pieces[piece] && D.parts.pieces[piece].tissues[tissue];
      if (!rec) continue;
      jobs.push(glbOnce(rec.file).then((m0) => {
        const m = new THREE.Mesh(m0.geometry, m0.material.clone()); m.userData.key = k;
        g.add(m); (st.meshes[k] = st.meshes[k] || []).push(m);
      }));
    }
  }
  await Promise.all(jobs);
  st.cfg = cfg; st.group.visible = false; scene.add(st.group);
  return st;
}

// the change animation: every piece of the new configuration starts where the piece it takes most of its material
// from lies in the old one and moves to its own place; the old configuration's removed pieces fade out
let anim = null;
async function playChange(iri) {
  const c = D.change && D.change.changes[iri]; if (!c) return;
  const from = await buildState("cfg:" + c.frm), to = await buildState("cfg:" + c.to);
  if (S.cut !== "cfg:" + c.to) await setCut("cfg:" + c.to);
  const items = [];
  for (const [name, g] of Object.entries(to.pieces)) {
    const src = c.parent[name] || name, fg = from.pieces[src];
    items.push({ g, a: fg ? fg.userData.home.clone() : g.userData.home.clone(), b: g.userData.home.clone() });
  }
  const ghosts = [];
  for (const name of c.removed) {
    const fg = from.pieces[name]; if (!fg) continue;
    const gh = fg.clone(true); gh.traverse((o) => { if (o.isMesh) { o.material = o.material.clone(); o.material.transparent = true; } });
    to.group.add(gh); ghosts.push(gh);
  }
  anim = { t0: performance.now(), items, ghosts, dur: reduced() ? 1 : 1300, note: `${c.token} → ${c.branch}` };
  $("status").dataset.change = c.id;
}
function stepAnim(t) {
  if (!anim) return;
  const a = Math.min((t - anim.t0) / anim.dur, 1), e = a < 0.5 ? 2 * a * a : 1 - Math.pow(-2 * a + 2, 2) / 2;
  for (const it of anim.items) it.g.position.lerpVectors(it.a, it.b, e);
  for (const gh of anim.ghosts) gh.traverse((o) => { if (o.isMesh) o.material.opacity = 1 - e; });
  if (a >= 1) { for (const gh of anim.ghosts) gh.parent.remove(gh); anim = null; placeLabels(); }
}
const reduced = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const BUILDING = {};
function buildState(name) {
  if (!BUILDING[name]) BUILDING[name] = buildStateOnce(name);
  return BUILDING[name];
}
async function buildStateOnce(name) {
  const st = { group: new THREE.Group(), meshes: {}, pivots: {} };
  if (name === "pieces") return buildBoard(st);
  if (isCfg(name)) { await buildConfig(st, name.slice(4)); STATES[name] = st; return st; }
  if (name === "halves") {
    for (const side of ["a", "b"]) {
      const p = new THREE.Group();
      p.rotation.y = side === "a" ? Math.PI / 2 : -Math.PI / 2;   // the cut face turned up, like an opened fruit
      p.position.y = side === "a" ? HALF_SHIFT : -HALF_SHIFT;
      st.pivots[side] = p; st.group.add(p);
    }
  }
  const jobs = [];
  for (const [k, p] of Object.entries(D.parts.parts)) {
    const m = p.meshes || {};
    let files = [];
    if (name === "none" && m.whole) files = [[m.whole, null]];
    if (name === "halves" && m.halves) files = m.halves.map((f, i) => [f, i ? "b" : "a"]).filter((x) => x[0]);
    if (name === "quarter" && m.quarter) files = m.quarter.map((f) => [f, null]);
    for (const [f, side] of files) {
      jobs.push(loadGLB(f).then((mesh) => {
        mesh.userData.key = k;
        (side ? st.pivots[side] : st.group).add(mesh);
        (st.meshes[k] = st.meshes[k] || []).push(mesh);
      }));
    }
    if (p.points) jobs.push(getJSON(p.points).then((d) => addLenticels(st, name, k, d)));
  }
  await Promise.all(jobs);
  st.group.visible = false; scene.add(st.group);
  STATES[name] = st;
  return st;
}

// the preparation's pieces on one board (export_meshes.py export_pieces): each piece a group placed by its matrix,
// each tissue a mesh keyed "<piece>/<tissue>" (the knowledge base's avo:pieceMesh)
async function buildBoard(st) {
  const jobs = [];
  const board = new THREE.Mesh(new THREE.PlaneGeometry(0.78, 0.56),
    new THREE.MeshStandardMaterial({ color: 0x27313a, roughness: 0.9, metalness: 0 }));
  board.position.set(0, 0.17, -0.0005); st.group.add(board);
  for (const [name, pc] of Object.entries(D.parts.pieces || {})) {
    const g = new THREE.Group(); g.matrixAutoUpdate = false; g.matrix.fromArray(pc.matrix); st.group.add(g);
    for (const [t, rec] of Object.entries(pc.tissues)) {
      const k = name + "/" + t;
      jobs.push(loadGLB(rec.file).then((mesh) => { mesh.userData.key = k; g.add(mesh); st.meshes[k] = [mesh]; }));
    }
  }
  await Promise.all(jobs);
  st.group.visible = false; scene.add(st.group);
  STATES.pieces = st;
  return st;
}
const hasPieces = () => !!(D.parts && D.parts.pieces && Object.keys(D.parts.pieces).length);
const isPiece = (k) => String(k).includes("/");

function addLenticels(st, name, k, d) {
  const sides = name === "halves" ? { a: [], b: [] } : { _: [] };
  for (const p of d.points) {
    if (name === "quarter" && p[0] > 0 && p[1] > 0) continue;
    if (name === "halves") sides[p[0] >= 0 ? "a" : "b"].push(...p); else sides._.push(...p);
  }
  for (const [side, arr] of Object.entries(sides)) {
    if (!arr.length) continue;
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(arr, 3));
    const pts = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xcfcbb8, size: 0.0011, sizeAttenuation: true }));
    pts.userData.key = k;
    (side === "_" ? st.group : st.pivots[side]).add(pts);
    (st.meshes[k] = st.meshes[k] || []).push(pts);
  }
}

function current() { return STATES[S.cut]; }

/* ------------------------------------------------------------------ appearance: peel, see-through skin, highlight */
function peeled(k) {
  const i = PEEL.indexOf(k);
  if (i >= 0 && i < S.peel) return true;
  if ((k === "lenticels") && S.peel >= 1) return true;
  if (k === "stem_button" && S.peel >= 5) return true;
  return false;
}

function viewColours() {
  // which meshes the current view commands light up (key -> hex colour), restricted to a chosen row if any; show/1
  // gives each target its own colour (named in the legend), show/2 the named colour
  const lit = new Map(), entries = [];
  const plain = S.view.filter((c) => c.op === "show" && !c.colour);
  const own = plain.length > 1 && plain.length <= PALETTE.length;
  for (const c of activeCommands()) {
    if (c.op !== "show") continue;
    const hex = c.colour ? COL[c.colour] : own ? PALETTE[plain.indexOf(c)] : COL.answer;
    for (const k of c.meshes || []) lit.set(k, hex);
    const label = c.role ? c.role : c.colour ? c.colour : own ? (c.name || "").replace(/_/g, " ") : "in the answer";
    if ((c.meshes || []).length && !entries.some((e) => e[0] === label)) entries.push([label, hex]);
  }
  lit.entries_ = entries;
  return lit;
}

function activeCommands() {
  let cmds = S.view;
  if (S.rowFilter) cmds = cmds.filter((c) => c.op === "cut" || (c.target && S.rowFilter.has(c.target)));
  if (isCfg(S.cut)) {                 // a configuration on screen: only its own pieces' and bonds' commands
    const here = S.cut.slice(4).split("#").pop();
    cmds = cmds.filter((c) => { const m = /^(cfg\d+)_/.exec(String(c.target || "").split("#").pop()); return !m || m[1] === here; });
  }
  return cmds;
}

function restyle() {
  const st = current(); if (!st) return;
  const lit = viewColours(), anyLit = lit.size > 0;
  for (const [k, list] of Object.entries(st.meshes)) {
    for (const m of list) {
      m.visible = !peeled(k);
      const mat = m.material;
      if (m.isPoints) { mat.opacity = anyLit && !lit.has(k) ? 0.08 : 1; mat.transparent = mat.opacity < 1; continue; }
      if (lit.has(k)) {
        mat.vertexColors = false; mat.color.set(lit.get(k));
        mat.emissive.set(lit.get(k)).multiplyScalar(0.18);
        mat.opacity = 1; mat.transparent = false; mat.depthWrite = true;
      } else {
        mat.vertexColors = true; mat.color.set(0xffffff); mat.emissive.set(0x000000);
        const ghost = anyLit || (S.ghostSkin && (SKIN.has(k) || String(k).endsWith("/skin")));
        mat.opacity = ghost ? (anyLit ? 0.07 : 0.16) : 1; mat.transparent = ghost; mat.depthWrite = !ghost;
      }
      mat.needsUpdate = true;
    }
  }
  if (S.sel && st.meshes[S.sel]) for (const m of st.meshes[S.sel]) if (!m.isPoints && !lit.has(S.sel)) {
    m.material.emissive.set(0x3fd0b4).multiplyScalar(0.35); m.material.opacity = 1; m.material.transparent = false; m.material.depthWrite = true;
  }
  legend(lit);
  placeLabels();
}

function legend(lit) {
  const el = $("legend");
  const used = lit.entries_ || [];
  if (!used.length) { el.hidden = true; return; }
  el.hidden = false; el.replaceChildren();
  for (const [label, hex] of used) {
    const s = document.createElement("span"), i = document.createElement("i");
    i.style.background = hex; s.append(i, document.createTextNode(label)); el.append(s);
  }
  const s = document.createElement("span"), i = document.createElement("i");
  i.style.background = "#3a4148"; s.append(i, document.createTextNode("not in the answer (faded)")); el.append(s);
}

async function setCut(name) {
  if (!["none", "quarter", "halves"].concat(hasPieces() ? ["pieces"] : []).includes(name) && !(isCfg(name) && hasPieces())) return;
  $("status").dataset.cut = name;
  const st = await buildState(name);
  for (const [n, s] of Object.entries(STATES)) s.group.visible = n === name;
  const changed = S.cut !== name;
  S.cut = name;
  for (const b of document.querySelectorAll("#cutSeg button")) b.classList.toggle("on", b.dataset.cut === name);
  restyle();
  if (changed && !S.focusing) frame(boxOf(Object.keys(st.meshes)), false);
}

/* ------------------------------------------------------------------ camera, labels */
function boxOf(keys) {
  const st = current(), box = new THREE.Box3();
  scene.updateMatrixWorld(true);                         // the halves' pivots turn before their first render
  for (const k of keys) for (const m of (st && st.meshes[k]) || []) if (m.visible || keys.length < 3) box.expandByObject(m);
  return box;
}

let tween = null;
function frame(box, animate = true) {
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), r = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.006);
  const dist = r / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.08;
  let dir = camera.position.clone().sub(controls.target);
  if (dir.lengthSq() < 1e-9) dir.set(0.55, -0.9, 0.42);
  if (S.cut === "halves") dir.set(0.0001, -0.35, 1);       // look down onto the opened halves
  else if (S.cut === "pieces" && !(dir.y < -0.3 && dir.z > 0.2)) dir.set(0.22, -0.9, 0.62);   // the board from the front
  else if (S.cut === "quarter" && !(dir.x > 0.2 && dir.y > 0.2)) dir.set(0.85, 0.8, 0.55);   // into the removed quadrant
  else if (isCfg(S.cut) && !S.cfgCam) { dir.set(0.3, -0.55, 0.95); S.cfgCam = true; }        // a configuration from above
  dir.normalize();
  const to = c.clone().add(dir.multiplyScalar(dist));
  if (!animate) { controls.target.copy(c); camera.position.copy(to); controls.update(); return; }
  tween = { t0: performance.now(), from: camera.position.clone(), to, tf: controls.target.clone(), tt: c };
}

function anchor(keys) {
  // the visible point of the parts nearest the camera: on the cut face or the surface the viewer sees
  const st = current(), eye = camera.position;
  let best = null, bd = Infinity;
  const v = new THREE.Vector3();
  for (const k of keys) for (const m of (st && st.meshes[k]) || []) {
    if (!m.visible || m.isPoints) continue;
    const pos = m.geometry.attributes.position, step = Math.max(1, Math.floor(pos.count / 400));
    m.updateWorldMatrix(true, false);
    for (let i = 0; i < pos.count; i += step) {
      v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld);
      const d = v.distanceToSquared(eye);
      if (d < bd) { bd = d; best = v.clone(); }
    }
  }
  return best;
}

function placeLabels() {
  const host = $("labels"); host.replaceChildren();
  const st = current(); if (!st) return;
  camera.updateMatrixWorld();          // the controls' change event comes before the frame's render: project with the
                                       // camera as it is now, not as it was last drawn
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const used = [];
  if (S.cut === "pieces" && D.parts.board) for (const r of D.parts.board.rows || []) {   // the board's row captions
    const v = new THREE.Vector3(...r.xyz).project(camera);
    if (v.z > 1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05) continue;
    const d = document.createElement("div"); d.className = "lab cap"; d.textContent = r.text;
    d.style.left = Math.max(4, (v.x + 1) / 2 * w) + "px"; d.style.top = ((1 - v.y) / 2 * h + 14) + "px"; host.append(d);
  }
  for (const c of activeCommands()) {
    if (c.op !== "label" || !(c.meshes || []).length) continue;
    const p = anchor(c.meshes); if (!p) continue;
    const v = p.project(camera);
    if (v.z > 1) continue;
    let x = (v.x + 1) / 2 * w, y = (1 - v.y) / 2 * h;
    for (let i = 0; i < 12 && used.some((u) => Math.abs(u[0] - x) < 70 && Math.abs(u[1] - y) < 18); i++) y -= 19;
    used.push([x, y]);
    const d = document.createElement("div"); d.className = "lab";
    const unit = (S.units || {})[c.var] || "";
    d.textContent = (c.title ? c.title.replace(/ \(.*\)$/, "") + ": " : c.name ? c.name.replace(/_/g, " ") + ": " : "") + c.text + (unit && /^[-0-9.]+$/.test(c.text) ? " " + unit : "");
    d.style.left = x + "px"; d.style.top = y + "px"; host.append(d);
  }
}

function loop(t) {
  if (tween) {
    const a = Math.min((t - tween.t0) / 650, 1), e = a < 0.5 ? 2 * a * a : 1 - Math.pow(-2 * a + 2, 2) / 2;
    camera.position.lerpVectors(tween.from, tween.to, e); controls.target.lerpVectors(tween.tf, tween.tt, e);
    if (a >= 1) tween = null;
  }
  stepAnim(t);
  controls.update();
  renderer.render(scene, camera);
  if (S.labelsDirty || tween || controls.__moving) placeLabels();
  requestAnimationFrame(loop);
}
controls.addEventListener("start", () => { controls.__moving = true; });
controls.addEventListener("end", () => { controls.__moving = false; placeLabels(); });
controls.addEventListener("change", () => { if (activeCommands().some((c) => c.op === "label")) placeLabels(); });

/* ------------------------------------------------------------------ picking */
const ray = new THREE.Raycaster();
function pick(ev) {
  const st = current(); if (!st) return null;
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera({ x: ((ev.clientX - r.left) / r.width) * 2 - 1, y: -((ev.clientY - r.top) / r.height) * 2 + 1 }, camera);
  const cands = [];
  for (const list of Object.values(st.meshes)) for (const m of list) if (m.visible && !m.isPoints && !(m.material.transparent && m.material.opacity < 0.5)) cands.push(m);
  const hit = ray.intersectObjects(cands, false)[0];
  return hit ? hit.object.userData.key : null;
}
let downAt = null;
canvas.addEventListener("pointerdown", (e) => { downAt = [e.clientX, e.clientY]; });
canvas.addEventListener("pointerup", (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const k = pick(e); select(k, true);
});
canvas.addEventListener("pointermove", (e) => {
  if (e.buttons) { $("hover").hidden = true; return; }
  const k = pick(e), h = $("hover");
  if (!k) { h.hidden = true; return; }
  const r = canvas.getBoundingClientRect();
  h.hidden = false; h.textContent = partName(k);
  h.style.left = (e.clientX - r.left + 14) + "px"; h.style.top = (e.clientY - r.top + 10) + "px";
});

/* ------------------------------------------------------------------ names and answers */
function partName(k) {
  if (isPiece(k)) { const [pc, t] = String(k).split("/"); return `${pc.replace(/_/g, " ")} · ${t.replace(/_/g, " ")}`; }
  const p = D.parts.parts[k]; return p ? p.path.split("/").pop().replace(/([a-z])([A-Z])/g, "$1 $2").replace(/_/g, " ") : k;
}
function shortIri(v) { const s = String(v); const t = s.includes("#") ? s.split("#").pop() : s.includes("://") ? s.split("/").pop() : s.split(":").pop(); return t.startsWith("status_") ? t.slice(7).replace(/_/g, "-") : t; }

function fill(template, columns, rows) {
  // {X} one value; {X*} every value of X among the rows that agree on the template's other variables
  const star = [...template.matchAll(/\{(\w+)\*\}/g)].map((m) => m[1]);
  const plain = [...template.matchAll(/\{(\w+)\}/g)].map((m) => m[1]);
  const idx = (v) => columns.indexOf(v);
  const groups = new Map();
  for (const r of rows) {
    const keyv = plain.map((v) => r[idx(v)]).join("\u0001");
    if (!groups.has(keyv)) groups.set(keyv, { row: r, lists: Object.fromEntries(star.map((s) => [s, []])) });
    const g = groups.get(keyv);
    for (const s of star) { const x = r[idx(s)]; if (!g.lists[s].includes(x)) g.lists[s].push(x); }
  }
  return [...groups.values()].map((g) => template.replace(/\{(\w+)(\*?)\}/g, (_m, v, st) =>
    st ? g.lists[v].join(", ") : (g.row[idx(v)] ?? ""))).sort((x, y) => x.localeCompare(y, undefined, { numeric: true }));
}

function decided(a) { return (a && (a.closed || a.open)) || null; }

function worldTag(w, label) {
  const t = document.createElement("span");
  const st = w ? w.status : "—";
  t.className = "tag " + (st === "ANSWERED" || st === "YES" ? "ok" : st === "UNKNOWN" ? "unk" : st === "NONE_FOUND" || st === "NO" ? "no" : "");
  t.textContent = `${label}: ${st}`;
  return t;
}

/* ------------------------------------------------------------------ view commands */
function viewState(cmds) {
  // which 3D state shows the view: the board when most of the meshes it names are pieces, else the cut it asks for,
  // else the whole fruit if it names parts while the board is up, else unchanged
  const an = cmds.find((c) => c.op === "animate"), stc = cmds.find((c) => c.op === "state");
  if (an && D.change && D.change.changes[an.target]) return "cfg:" + D.change.changes[an.target].to;
  if (stc && D.change && D.change.configs[stc.target]) return "cfg:" + stc.target;
  const keys = cmds.filter((c) => c.op !== "cut").flatMap((c) => c.meshes || []);
  const np = keys.filter(isPiece).length, cut = cmds.find((c) => c.op === "cut");
  if (hasPieces() && np > keys.length - np) return "pieces";
  if (cut) return cut.plane;
  if (keys.length - np > 0 && S.cut === "pieces") return "none";
  return S.cut;
}

async function applyView(cmds, opts = {}) {
  S.view = cmds || []; S.rowFilter = null;
  const target = viewState(S.view);
  if (target !== S.cut) { S.focusing = true; await setCut(target); S.focusing = false; }
  restyle();
  const an = S.view.find((c) => c.op === "animate");
  if (an) playChange(an.target);
  const focus = S.view.filter((c) => c.op === "focus").flatMap((c) => c.meshes || []);
  const shown = S.view.filter((c) => c.op === "show").flatMap((c) => c.meshes || []);
  if (focus.length) frame(boxOf(focus));
  else if (opts.frame !== false) frame(boxOf((shown.length && shown.length < 6 && S.cut !== "none") || (shown.length && S.cut === "pieces")
    ? shown : Object.keys(current().meshes)));
}

function clearView() { S.view = []; S.rowFilter = null; S.sel = null; restyle(); }

/* ------------------------------------------------------------------ Explain */
function answerOf(id) { return (D.answers.questions || []).find((x) => x.id === id); }
function question(id) { return D.questions.questions.find((x) => x.id === id); }

function renderExplain() {
  const host = $("tab-explain"); host.replaceChildren();
  const chs = D.questions.chapters;
  if (!S.chapter) S.chapter = chs[0].id;
  const bar = document.createElement("div"); bar.className = "chapters";
  chs.forEach((c, i) => {
    const b = document.createElement("button"); b.textContent = `${i + 1}. ${c.title}`;
    b.classList.toggle("on", c.id === S.chapter);
    b.onclick = () => { S.chapter = c.id; S.q = null; renderExplain(); openQuestion(c.questions[0]); };
    bar.append(b);
  });
  host.append(bar);
  const ch = chs.find((c) => c.id === S.chapter);
  const h = document.createElement("h3"); h.textContent = ch.title; host.append(h);
  const intro = document.createElement("div"); intro.className = "intro";
  for (const a of ch.about || []) {
    for (const t of (D.answers.comments || {})[a] || []) {
      const p = document.createElement("p"), b = document.createElement("b");
      b.textContent = shortIri(a).replace(/_/g, " ") + ". "; p.append(b, document.createTextNode(t)); intro.append(p);
    }
  }
  if (intro.children.length) {
    const src = document.createElement("p"); src.className = "small";
    src.textContent = "From the descriptions in the twin's part graph and the avocado module (with their sources). The questions below are answered by the knowledge base.";
    intro.append(src); host.append(intro);
  }
  for (const id of ch.questions) host.append(qaCard(id));
  const nav = document.createElement("div"); nav.className = "row";
  const i = chs.indexOf(ch);
  if (i > 0) { const b = document.createElement("button"); b.textContent = "← " + chs[i - 1].title; b.onclick = () => { S.chapter = chs[i - 1].id; renderExplain(); openQuestion(chs[i - 1].questions[0]); }; nav.append(b); }
  if (i < chs.length - 1) { const b = document.createElement("button"); b.className = "primary"; b.textContent = chs[i + 1].title + " →"; b.onclick = () => { S.chapter = chs[i + 1].id; renderExplain(); openQuestion(chs[i + 1].questions[0]); host.scrollTop = 0; }; nav.append(b); }
  host.append(nav);
}

function qaCard(id) {
  const q = question(id), a = answerOf(id);
  const card = document.createElement("div"); card.className = "qa" + (S.q === id ? " on" : ""); card.dataset.q = id;
  const qt = document.createElement("div"); qt.className = "q"; qt.textContent = q.text; card.append(qt);
  const ans = document.createElement("div"); ans.className = "a";
  const w = decided(a);
  if (!a) ans.textContent = "Not answered yet (run run_queries.py).";
  else if (!w || !w.shown.length) ans.textContent = "No part found.";
  else {
    const lines = fill(q.say || q.columns.map((c) => `{${c}}`).join(" · "), a.columns, w.shown);
    if (lines.length === 1) ans.textContent = cap(lines[0]) + ".";
    else { const ul = document.createElement("ul"); for (const l of lines) { const li = document.createElement("li"); li.textContent = l; ul.append(li); } ans.append(ul); }
  }
  card.append(ans);
  const meta = document.createElement("div"); meta.className = "meta";
  const show = document.createElement("button"); show.className = "primary"; show.textContent = "Show in 3D";
  show.onclick = () => openQuestion(id); meta.append(show);
  if (a) {
    meta.append(worldTag(a.open, "open world"), worldTag(a.closed, "closure"));
    const chk = document.createElement("span"); chk.className = "tag " + (a.agree ? "ok" : "no");
    chk.textContent = a.agree ? "= SPARQL gold" : "differs from gold"; meta.append(chk);
  }
  if (q.level === "hard") { const t = document.createElement("span"); t.className = "tag hard"; t.textContent = "reasoning"; t.title = q.why; meta.append(t); }
  const ask = document.createElement("button"); ask.textContent = "Open in KnowRob";
  ask.onclick = () => { setTab("knowrob"); runQuestion(id); }; meta.append(ask);
  card.append(meta);
  const det = document.createElement("details"); det.className = "query";
  const sum = document.createElement("summary"); sum.textContent = "KnowRob query · why this question";
  const why = document.createElement("div"); why.className = "small"; why.textContent = q.why + (a && a.note ? ` (${a.note})` : "");
  const pre = document.createElement("pre"); pre.className = "kq"; pre.textContent = (a && a.formatted) || pretty(q.query);
  det.append(sum, why, pre); card.append(det);
  return card;
}

function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }

function pretty(q) {
  // the conjuncts on their own lines (the structure of a query mirrors the structure of the thing)
  let out = "", depth = 0, quote = null;
  for (const ch of q) {
    if (quote) { out += ch; if (ch === quote) quote = null; continue; }
    if (ch === "'" || ch === '"') { quote = ch; out += ch; continue; }
    if (ch === "(" || ch === "[") depth++;
    if (ch === ")" || ch === "]") depth--;
    if (ch === "," && depth === 0) { out += ",\n"; continue; }
    out += ch;
  }
  return out.replace(/\n\s+/g, "\n");
}

function openQuestion(id) {
  S.q = id; S.units = question(id).units || {};
  for (const c of document.querySelectorAll(".qa")) c.classList.toggle("on", c.dataset.q === id);
  const a = answerOf(id);
  applyView(a ? a.view : []);
}

/* ------------------------------------------------------------------ Parts */
function renderParts() {
  const host = $("tab-explore"); host.replaceChildren();
  const P = D.parts.parts, kids = {};
  for (const [k, p] of Object.entries(P)) (kids[p.parent] = kids[p.parent] || []).push(k);
  const m = D.parts;
  const info = document.createElement("div"); info.className = "small";
  info.textContent = `Twin instance ${m.instance}: ${m.length_mm} × ${m.diameter_mm} mm, ${m.mass_g} g, ripeness stage ${m.ripeness_stage} of 5 (hidden truth of the simulation). Click a part here or in the 3D view.`;
  host.append(info);
  const h = document.createElement("h2"); h.textContent = "Part graph"; host.append(h);
  const tree = document.createElement("div"); tree.className = "tree";
  const walk = (parent, depth) => {
    for (const k of kids[parent] || []) {
      const p = P[k], d = document.createElement("div");
      d.style.paddingLeft = (6 + depth * 14) + "px"; d.classList.toggle("on", S.sel === k);
      const i = document.createElement("i"); i.style.background = p.colour || "transparent"; i.style.border = p.colour ? "" : "1px solid #3a4450";
      const t = document.createElement("span"); t.textContent = partName(k); if (!p.colour) t.className = "grp";
      d.append(i, t);
      if (p.mass_g) { const s = document.createElement("span"); s.className = "small"; s.textContent = ` ${(+p.mass_g).toFixed(p.mass_g < 1 ? 2 : 1)} g`; d.append(s); }
      d.onclick = () => select(k, false);
      tree.append(d); walk(k, depth + 1);
    }
  };
  walk("fruit", 0); host.append(tree);
  if (hasPieces()) {
    const h2 = document.createElement("h2"); h2.textContent = "Pieces on the board"; host.append(h2);
    const pi = document.createElement("div"); pi.className = "small";
    pi.textContent = `The kitchen's pieces after each preparation step (cram/meshes/${m.instance}, cut at the lab's stage ${D.parts.board ? D.parts.board.stage : "?"}): click one to light it up.`;
    host.append(pi);
    const list = document.createElement("div"); list.className = "tree";
    for (const [name, pc] of Object.entries(D.parts.pieces)) {
      const d = document.createElement("div"); d.style.paddingLeft = "6px";
      d.classList.toggle("on", S.sel && S.sel.startsWith(name + "/"));
      const i = document.createElement("i"); i.style.background = (pc.tissues.flesh_outer || pc.tissues.skin || pc.tissues.seed_coat || {}).colour || "#888";
      const t = document.createElement("span"); t.textContent = pc.label;
      const n = document.createElement("span"); n.className = "small"; n.textContent = " " + Object.keys(pc.tissues).map((x) => x.replace(/_/g, " ")).join(", ");
      d.append(i, t, n);
      d.onclick = () => { select(name + "/" + Object.keys(pc.tissues)[0], false); applyView([{ op: "show", target: name, name, meshes: Object.keys(pc.tissues).map((x) => name + "/" + x) }]); };
      list.append(d);
    }
    host.append(list);
  }
  if (S.sel) host.append(isPiece(S.sel) ? pieceCard(S.sel) : partCard(S.sel));
}

function pieceCard(k) {
  const [name, tissue] = String(k).split("/");
  const pc = D.parts.pieces[name] || { tissues: {} };
  const ind = { whole: "whole_fruit", seed: "loose_seed" }[name] || name;
  const card = document.createElement("div"); card.className = "card";
  const h = document.createElement("h3"); h.textContent = partName(k); card.append(h);
  const dl = document.createElement("dl");
  const row = (a, b) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = a; dd.textContent = b; dl.append(dt, dd); };
  row("piece", "inst:" + ind); row("tissue", "inst:" + ind + "_" + tissue); row("kitchen body", `avocado_${name}_${tissue}`);
  if (pc.derived_from) row("cut from", pc.derived_from.replace(/_/g, " "));
  card.append(dl);
  const r = document.createElement("div"); r.className = "row";
  const iri = "'inst:" + ind + "'";
  const asks = [["What is it made of?", `entity(T, [a, 'PieceTissue', ['isPieceTissueOf', ${iri}], ['ofTissue', X]]), show(T), label(T, X)`],
    ["Which step leaves it?", `entity(S, [a, 'PreparationStep', ['producesPiece', ${iri}]]), show(${iri}, amber), label(${iri}, S)`],
    ["On which routes is it served?", `entity(R, [a, 'PreparationRoute', ['hasFinalState', F]]), entity(F, [['hasPiece', ${iri}]]), show(${iri}, green), label(${iri}, R)`],
    ["Which outcomes leave it?", `entity(O, [a, 'Outcome', ['leavesPiece', ${iri}]]), show(${iri}, amber), label(${iri}, O)`]];
  for (const [label, q] of asks) {
    const b = document.createElement("button"); b.textContent = label;
    b.onclick = () => { setTab("knowrob"); $("kq").value = q; ask(q); };
    r.append(b);
  }
  card.append(r);
  return card;
}

function partCard(k) {
  const p = D.parts.parts[k], card = document.createElement("div"); card.className = "card";
  const h = document.createElement("h3"); h.textContent = partName(k); card.append(h);
  if (p.doc) { const d = document.createElement("div"); d.className = "small"; d.textContent = p.doc; card.append(d); }
  const dl = document.createElement("dl");
  const row = (a, b) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = a; dd.textContent = b; dl.append(dt, dd); };
  row("class", "avo:" + p.cls); row("USD prim", "/Food/Parts/" + p.path); row("visibility", p.observability);
  if (p.mass_g) row("mass", (+p.mass_g).toFixed(3) + " g (twin instance)");
  card.append(dl);
  const r = document.createElement("div"); r.className = "row";
  const iri = "'inst:" + k + "'";
  const asks = [["What is it part of?", `entity(${iri}, [['isPartOf', W]]), show(W, blue), label(W, 'contains it')`],
    ["What does it consist of?", `entity(P, [['isPartOf', ${iri}]]), show(P), cut(quarter)`],
    ["What lies inside it?", `entity(P, [['liesInside', ${iri}]]), show(P, blue), cut(quarter)`],
    ["Which steps work on it?", `entity(S, [a, 'PreparationStep', ['actsOn', ${iri}], ['stepIndex', I]]), show(${iri}, amber), label(${iri}, S)`],
    ["Which numbers describe it?", `entity(E, [a, 'RegisterEntry', ['aboutPart', ${iri}], ['hasEvidenceStatus', St]]), show(${iri}, amber)`]];
  for (const [label, q] of asks) {
    const b = document.createElement("button"); b.textContent = label;
    b.onclick = () => { setTab("knowrob"); $("kq").value = q; ask(q); };
    r.append(b);
  }
  card.append(r);
  return card;
}

function select(k, fromView) {
  S.sel = k;
  if (k && fromView && S.tab !== "explore") setTab("explore");
  if (S.tab === "explore") renderParts();
  restyle();
}

/* ------------------------------------------------------------------ KnowRob */
function renderKnowrob() {
  const host = $("tab-knowrob"); host.replaceChildren();
  const intro = document.createElement("div"); intro.className = "small";
  intro.textContent = STATIC
    ? "KnowRob entity queries over the avocado knowledge base. This static page shows the answers recorded by krrood; the local explorer (avocado_explorer/run.sh) answers any query live."
    : "KnowRob entity queries over the avocado knowledge base, answered live by krrood in two worlds: open (a missing fact proves nothing) and declared closure (the part graph and the steps declared complete). Visualization goals: show(X[, red|amber|green|blue|grey]), focus(X), label(X, Text), cut(none|quarter|halves), and for the structural changes state(C) (draw a piece configuration), animate(T) (play a change) and highlight(X, created|kept|reshaped|removed|broken|remnant|food). An answer that shows pieces (halves, quarters, slices, or what links to them: routes, states, scenes) turns the view to the board of pieces; one with state or animate to its configuration (click a row to switch).";
  host.append(intro);
  const ta = document.createElement("textarea"); ta.id = "kq"; ta.spellcheck = false; ta.setAttribute("aria-label", "KnowRob query");
  ta.value = S.lastQuery || "entity(P, [a, 'EdiblePart']), show(P, green), cut(quarter)";
  host.append(ta);
  const row = document.createElement("div"); row.className = "row";
  const go = document.createElement("button"); go.className = "primary"; go.textContent = "Ask"; go.disabled = STATIC;
  go.title = STATIC ? "This static page cannot reason: choose a competency question" : "Ctrl+Enter";
  go.onclick = () => ask(ta.value);
  const clr = document.createElement("button"); clr.textContent = "Clear highlight"; clr.onclick = clearView;
  row.append(go, clr); host.append(row);
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !STATIC) ask(ta.value); });
  const res = document.createElement("div"); res.id = "kres"; host.append(res);
  const h = document.createElement("h2"); h.textContent = "Competency questions"; host.append(h);
  for (const ch of D.questions.chapters) {
    const t = document.createElement("div"); t.className = "small"; t.style.margin = "8px 0 4px"; t.textContent = ch.title; host.append(t);
    const list = document.createElement("div"); list.className = "cqlist";
    for (const id of ch.questions) {
      const q = question(id), a = answerOf(id);
      const b = document.createElement("button"); b.classList.toggle("on", S.kq === id);
      const bi = document.createElement("b"); bi.textContent = id;
      const tx = document.createElement("span"); tx.textContent = q.text;
      b.append(bi, tx);
      if (q.level === "hard") { const tg = document.createElement("span"); tg.className = "tag hard"; tg.textContent = "reasoning"; b.append(tg); }
      if (a) { const tg = document.createElement("span"); tg.className = "tag " + (a.agree ? "ok" : "no"); tg.textContent = a.agree ? "✓ gold" : "≠ gold"; b.append(tg); }
      b.onclick = () => runQuestion(id);
      list.append(b);
    }
    host.append(list);
  }
  if (S.result) renderResult(S.result);
}

function runQuestion(id) {
  S.kq = id;
  const q = question(id);
  S.units = q.units || {};
  if (S.tab === "knowrob") { renderKnowrob(); setQuery((answerOf(id) || {}).formatted || q.query); }
  if (STATIC || !D.status || D.status.state !== "ready") {
    const a = answerOf(id); if (a) { S.result = Object.assign({ recorded: true }, a); renderResult(S.result); applyView(a.view); }
    return;
  }
  ask(q.query);
}

function setQuery(text) {      // the canonical indented form (kql, as in the WindVRB panes); the editor grows with it
  const ta = $("kq"); if (!ta) return;
  ta.value = text; ta.rows = Math.min(18, Math.max(4, text.split("\n").length + 1));
}

async function ask(query) {
  S.lastQuery = query;
  const known = D.questions.questions.find((x) => x.query === query);
  S.units = known ? known.units || {} : {};
  const res = $("kres"); if (res) res.textContent = "asking …";
  let a;
  try {
    const r = await fetch("api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query }) });
    a = await r.json();
  } catch (e) { a = { status: "ERROR", message: String(e), columns: [], view: [] }; }
  S.result = a; renderResult(a);
  if (a.formatted) { setQuery(a.formatted); S.lastQuery = a.formatted; }
  if (a.view) applyView(a.view);
}

function renderResult(a) {
  const host = $("kres"); if (!host) return; host.replaceChildren();
  const head = document.createElement("div"); head.className = "row";
  const st = document.createElement("span"); st.className = "tag " + (a.status === "ANSWERED" || a.status === "YES" ? "ok" : a.status === "UNKNOWN" ? "unk" : "no");
  st.textContent = a.status; head.append(st);
  if (a.recorded) { const t = document.createElement("span"); t.className = "tag"; t.textContent = "recorded " + (D.answers.answered || ""); head.append(t); }
  if (a.ms != null) { const t = document.createElement("span"); t.className = "small"; t.textContent = `${Math.round(a.ms)} ms`; head.append(t); }
  host.append(head);
  if (a.message) { const m = document.createElement("div"); m.className = "msg"; m.textContent = a.message; host.append(m); }
  if (a.unshown && a.unshown.length) { const m = document.createElement("div"); m.className = "small"; m.textContent = "Not drawn (no part mesh): " + a.unshown.join(", "); host.append(m); }
  const worlds = document.createElement("div"); worlds.className = "worlds";
  for (const [k, label, hint] of [["closed", "Declared closure", "the part graph and the steps' relations declared complete"], ["open", "Open world", "a missing fact proves nothing"]]) {
    const w = a[k]; if (!w) continue;
    const box = document.createElement("div"); box.className = "world";
    const h = document.createElement("h4"); h.append(document.createTextNode(label + " "), worldTag(w, "status"));
    const hs = document.createElement("span"); hs.className = "small"; hs.textContent = hint; h.append(hs); box.append(h);
    const rows = w.shown || [], und = w.shown_undetermined || [];
    if (!rows.length && !und.length) { const e = document.createElement("div"); e.className = "small"; e.textContent = "no rows"; box.append(e); }
    else {
      const t = document.createElement("table"), tr = t.createTHead().insertRow();
      for (const c of a.columns) { const th = document.createElement("th"); th.textContent = c; tr.append(th); }
      const tb = t.createTBody();
      const add = (r, full, undet) => {
        const row = tb.insertRow(); if (undet) row.className = "und";
        for (const v of r) row.insertCell().textContent = v;
        row.onclick = () => {
          const on = row.classList.contains("on");
          for (const x of tb.querySelectorAll("tr")) x.classList.remove("on");
          if (on) { S.rowFilter = null; } else { row.classList.add("on"); S.rowFilter = new Set(full); }
          restyle();
          if (S.rowFilter) {
            const an = activeCommands().find((c) => c.op === "animate"), stc = activeCommands().find((c) => c.op === "state");
            if (an) playChange(an.target);
            else if (stc && D.change && D.change.configs[stc.target]) setCut("cfg:" + stc.target).then(restyle);
            const ks = activeCommands().flatMap((c) => c.meshes || []); if (ks.length) frame(boxOf(ks));
          }
        };
      };
      rows.forEach((r, i) => add(r, w.rows[i], false));
      und.forEach((r, i) => add(r, w.undetermined[i], true));
      box.append(t);
      if (und.length) { const n = document.createElement("div"); n.className = "small"; n.textContent = `${und.length} undetermined (italic): they rest on a negation this world does not decide.`; box.append(n); }
    }
    worlds.append(box);
  }
  host.append(worlds);
  if (a.core) { const d = document.createElement("details"); d.className = "query"; const s = document.createElement("summary"); s.textContent = "query without the visualization goals"; const p = document.createElement("pre"); p.className = "kq"; p.textContent = pretty(a.core); d.append(s, p); host.append(d); }
}

/* ------------------------------------------------------------------ tabs, toolbar, start */
function setTab(t) {
  S.tab = t;
  for (const b of document.querySelectorAll(".tabs button")) b.classList.toggle("on", b.dataset.tab === t);
  for (const s of document.querySelectorAll(".tab")) s.classList.toggle("on", s.id === "tab-" + t);
  document.querySelector(".app").classList.toggle("wide", t === "sdt");
  if (t === "sdt" && window.renderSDT) window.renderSDT();
  if (t === "explain") renderExplain(); else if (t === "explore") renderParts(); else renderKnowrob();
}
for (const b of document.querySelectorAll(".tabs button")) b.onclick = () => setTab(b.dataset.tab);
for (const b of document.querySelectorAll("#cutSeg button")) b.onclick = () => setCut(b.dataset.cut);
$("peel").oninput = (e) => { S.peel = +e.target.value; $("peelName").textContent = S.peel ? "to the " + partName(PEEL[S.peel] || "cotyledon_1").toLowerCase() : "none"; restyle(); };
$("ghostSkin").onchange = (e) => { S.ghostSkin = e.target.checked; restyle(); };
$("reset").onclick = () => { clearView(); S.peel = 0; $("peel").value = 0; $("peelName").textContent = "none"; frame(boxOf(Object.keys(current().meshes))); };

async function status() {
  if (STATIC) { D.status = { state: "static" }; return; }
  try { D.status = await getJSON("api/status"); }
  catch (e) { STATIC = true; D.status = { state: "static" }; }
}

function showStatus() {
  const dot = $("dot"), st = $("status");
  if (STATIC) { dot.className = "dot off"; st.textContent = `Recorded answers (${D.answers.agree}/${D.answers.total} equal their SPARQL gold, ${D.answers.answered}); open the local explorer to ask your own queries.`; return; }
  const s = D.status;
  if (s.state === "ready") { dot.className = "dot ok"; st.textContent = `Knowledge base ready: krrood, ${s.kb ? s.kb.classes + " classes, " + s.kb.triples_abox + " A-box triples" : ""} (loaded in ${s.loaded_s} s). Queries are answered live.`; }
  else if (s.state === "failed") { dot.className = "dot bad"; st.textContent = "Knowledge base failed: " + (s.error || "").split("\n")[0] + " (recorded answers shown)"; }
  else { dot.className = "dot"; st.textContent = "Loading the knowledge base …"; }
}

// the SDT tab (web/sdt.js) drives the same 3D view: state(C), animate(T)
window.EXPLORER = { applyView: (cmds) => applyView(cmds), data: () => D, setTab: (t) => setTab(t), isStatic: () => STATIC };

async function start() {
  resize(); requestAnimationFrame(loop);
  await status();
  [D.parts, D.questions, D.answers] = await Promise.all([getJSON("parts.json"), getJSON(api("questions")), getJSON(api("answers"))]);
  try { D.change = await getJSON("changes.json"); } catch (e) { D.change = null; }   // change_kb.py (optional)
  showStatus();
  if (!STATIC && D.status.state === "loading") {
    const t = setInterval(async () => { await status(); showStatus(); if (D.status.state !== "loading") { clearInterval(t); if (S.tab === "knowrob") renderKnowrob(); } }, 1000);
  }
  $("credit").textContent = `${D.parts.instance} · ${Object.values(D.parts.parts).filter((p) => p.meshes && p.meshes.whole).length} part meshes` +
    (hasPieces() ? ` · ${Object.keys(D.parts.pieces).length} pieces` : "") + " · drag to turn, scroll to zoom";
  const pb = document.querySelector('#cutSeg button[data-cut="pieces"]'); if (pb) pb.hidden = !hasPieces();
  await setCut("none");
  frame(boxOf(Object.keys(current().meshes)), false);
  const qp = new URLSearchParams(location.search);
  if (qp.get("ch")) S.chapter = qp.get("ch");
  const tab = qp.get("tab") || "explain";
  setTab(tab);
  if (tab === "knowrob" && qp.get("q")) runQuestion(qp.get("q"));
  else if (tab === "explain") openQuestion(qp.get("q") || D.questions.chapters.find((c) => c.id === S.chapter).questions[0]);
  buildState("quarter"); buildState("halves");     // preload the cuts
  if (hasPieces()) buildState("pieces");
}
start().catch((e) => { $("status").textContent = "Could not start: " + e.message; $("dot").className = "dot bad"; console.error(e); });
})();
