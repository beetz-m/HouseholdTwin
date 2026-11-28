/**
 * The avocado KnowRob pane (plugin avocado-knowrob): a side panel in the scene page of the avocado lab's scenes, where
 * a KnowRob entity query is answered over the avocado knowledge base in both worlds (open, declared closure), with
 * the competency questions by chapter. The query's visualization goals act on the kitchen scene's own bodies:
 *   show(X)           each target in its own colour, named in the pane
 *   show(X, red|amber|green|blue|grey)                     focus(X)   move the camera onto X
 *   label(X, Text)    a label above X (labels on one body are joined)
 * The server gives each X as body-name patterns (avocado_*skin, spoon.stl, pr2/r_gripper_*); this pane matches them
 * against the scene's free objects and URDF links, keeping the bodies present in the shown frame.
 */

import * as THREE from 'three';
import { ViewerEvent } from '../../protocol.js';
import { SidePanel } from '../../panels/panel-host.js';
import { ownMeshes } from '../../scene/scene-highlights.js';
import { layersInFooter } from './layers-button.js';
import { DesignatorPane, LabLayout } from './designator-pane.js';
import { StructurePanes } from './structure-panes.js';
import { PerceptionPane } from './perception-pane.js';
import { TheoryPane } from './theory-pane.js';
import { SourcesPane, PhysicsPane } from './knowledge-panes.js';
import { AicorPane } from './aicor-pane.js';
import { ScenarioPane } from './scenario-pane.js';

const NAME = 'avocado-knowrob';
const STYLE_SHEET = new URL('avocado-knowrob.css', import.meta.url).href;
const COLOURS = { red: 0xd33a2c, amber: 0xe0a100, green: 0x1f9d55, blue: 0x2b7bd6, grey: 0x8a96a0, violet: 0x8b6cff };
const PALETTE = [0x00b8a0, 0x2b7bd6, 0xe0a100, 0xd33a2c, 0x8b6cff, 0x1f9d55, 0xd45fc0, 0x4fb8d8, 0xb59a2a, 0xff8040];
const STATUS_TEXT = {
  ANSWERED: 'answered', NONE_FOUND: 'none found', UNKNOWN: 'undetermined', REJECTED: 'rejected', YES: 'yes', NO: 'no',
  NOT_REPRESENTED: 'not represented', NOT_UNIQUE: 'not unique', NOT_READY: 'knowledge base not ready',
};
const HIDDEN_BELOW = -10;   // the recorder parks absent bodies at z = -50

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const hexCss = (hex) => `#${hex.toString(16).padStart(6, '0')}`;
const globRe = (p) => new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`);

// %% the scene's bodies by name

function sceneBodies(content) {
  // name -> [object]: free objects by their name (their key is a uuid), URDF links by their link name
  const out = new Map();
  content.traverse((o) => {
    const name = o.userData?.objectKey !== undefined ? o.name : (o.isURDFLink ? o.urdfName : undefined);
    if (name) { if (!out.has(name)) out.set(name, []); out.get(name).push(o); }
  });
  return out;
}

function present(object) {
  const p = new THREE.Vector3();
  object.getWorldPosition(p);
  return p.z > HIDDEN_BELOW;
}

// %% the scene view: tints, boxes, labels, focus

class SceneMarks {
  constructor(view, bus) {
    this.view = view;
    this.bus = bus;
    this.tinted = [];
    this.sprites = [];
    this.boxes = [];
  }

  clear() {
    for (const [mesh, material] of this.tinted) mesh.material = material;
    for (const s of this.sprites) { s.parent?.remove(s); s.material.map?.dispose(); s.material.dispose(); }
    for (const b of this.boxes) { b.parent?.remove(b); b.geometry.dispose(); b.material.dispose(); }
    this.tinted = []; this.sprites = []; this.boxes = [];
    this.view.requestRender();
  }

  resolve(patterns) {
    const bodies = sceneBodies(this.view.content), res = patterns.map(globRe), out = [];
    for (const [name, objects] of bodies) {
      if (!res.some((r) => r.test(name))) continue;
      for (const o of objects) if (present(o)) out.push(o);
    }
    return out;
  }

  keysOf(objects) {
    return [...new Set(objects.map((o) => o.userData?.objectKey ?? o.urdfName).filter(Boolean))];
  }

  bounds(objects) {
    const box = new THREE.Box3();
    for (const o of objects) box.expandByObject(o);
    return box;
  }

  tint(objects, hex) {
    for (const part of objects) {
      for (const mesh of ownMeshes(part)) {
        const known = this.tinted.find(([m]) => m === mesh);
        const original = known ? known[1] : mesh.material;
        if (!known) this.tinted.push([mesh, original]);
        const tintOne = (m) => {
          const c = m.clone();
          if (c.emissive) { c.emissive.setHex(hex); c.emissiveIntensity = 0.6; }
          if (c.color) c.color.lerp(new THREE.Color(hex), 0.6);
          return c;
        };
        mesh.material = Array.isArray(original) ? original.map(tintOne) : tintOne(original);
      }
    }
    const box = this.bounds(objects);
    if (!box.isEmpty()) {
      const helper = new THREE.Box3Helper(box, hex);
      helper.material.depthTest = false;
      helper.renderOrder = 998;
      this.view.scene.add(helper);
      this.boxes.push(helper);
    }
  }

  label(objects, text, stackIndex) {
    const box = this.bounds(objects);
    if (box.isEmpty()) return;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const font = '600 30px system-ui, sans-serif';
    ctx.font = font;
    const shown = text.length > 90 ? `${text.slice(0, 87)}…` : text;
    const w = Math.ceil(ctx.measureText(shown).width) + 28;
    canvas.width = w; canvas.height = 48;
    ctx.font = font;
    ctx.fillStyle = 'rgba(10,20,28,0.85)';
    ctx.fillRect(0, 0, w, 48);
    ctx.fillStyle = '#f2f6f8';
    ctx.textBaseline = 'middle';
    ctx.fillText(shown, 14, 25);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    // screen-sized labels (an avocado is 7 cm, the camera may stand 15 cm or 3 m away), stacked upwards on the screen
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true,
                                                                sizeAttenuation: false }));
    sprite.renderOrder = 999;
    const h = 0.032;
    sprite.scale.set(h * (w / 48), h, 1);
    sprite.center.set(0.5, -0.25 - 1.2 * stackIndex);
    const c = box.getCenter(new THREE.Vector3());
    sprite.position.set(c.x, c.y, box.max.z);
    this.view.scene.add(sprite);
    this.sprites.push(sprite);
  }

  apply(view, opts = {}) {
    // opts.autoFocus (default true): without a focus goal, the camera frames everything the view shows, so that the
    // answers are visible however small they are (an avocado is 7 cm in a 19 m apartment)
    const autoFocus = opts.autoFocus ?? true;
    this.clear();
    const shown = [];
    const legend = [];
    const plain = view.filter((c) => c.op === 'show' && !c.colour);
    const own = plain.length > 1 && plain.length <= PALETTE.length;
    const focus = [];
    const labels = new Map();   // the objects a label is on (by key set) -> texts
    for (const c of view) {
      const objects = this.resolve(c.bodies ?? []);
      if (!objects.length) continue;
      if (c.op === 'show') {
        const hex = c.colour ? COLOURS[c.colour] : own ? PALETTE[plain.indexOf(c)] : PALETTE[0];
        this.tint(objects, hex);
        shown.push(...this.keysOf(objects));
        const name = c.colour ? c.colour : own ? c.name : 'in the answer';
        if (!legend.some(([n]) => n === name)) legend.push([name, hex]);
      }
      if (c.op === 'label') {
        const sig = this.keysOf(objects).sort().join('|');
        if (!labels.has(sig)) labels.set(sig, { objects, texts: [] });
        const n = (c.name ?? '').replace(/_/g, ' '), x = String(c.text ?? '');
        const t = !n || n === x ? x : `${n}: ${x}`;
        if (!labels.get(sig).texts.includes(t)) labels.get(sig).texts.push(t);
      }
      if (c.op === 'focus') focus.push(...this.keysOf(objects));
    }
    let i = 0;
    for (const { objects, texts } of labels.values()) this.label(objects, texts.join(' · '), i++);
    if (focus.length) this.bus.publish(ViewerEvent.FOCUS_REQUESTED, [...new Set(focus)]);
    else if (autoFocus && shown.length) this.bus.publish(ViewerEvent.FOCUS_REQUESTED, [...new Set(shown)]);
    this.view.requestRender();
    return legend;
  }
}

// %% the pane

class KnowRobPane {
  constructor(document, context, marks) {
    this.doc = document;
    this.api = context.api;
    this.marks = marks;
    this.element = el(document, 'section', 'avo-knowrob');
    this.onAnswer = [];            // the structure panes expand what an answer names
    const head = el(document, 'div', 'akr-head');
    head.append(el(document, 'strong', null, 'KnowRob · avocado'));
    this.state = el(document, 'span', 'akr-state', 'knowledge base: …');
    head.append(this.state);
    this.element.append(head);
    this.element.append(el(document, 'p', 'akr-note',
      'KnowRob entity queries over the avocado knowledge base (generated from the twin: part graph, register, steps, '
      + 'outcomes, instruments), answered by krrood. The answers light up the kitchen\'s bodies: the avocado\'s pieces '
      + '(one body per tissue group: skin, three flesh bands, endocarp, seed coat), the knife, the spoon, the board, the grippers.'));
    const box = el(document, 'div', 'akr-box');
    this.input = el(document, 'textarea');
    this.input.rows = 5;
    this.input.spellcheck = false;
    this.input.value = "entity(S, [['usesInstrument', 'inst:spoon'], ['actsOn', P]]), show(P, green), show('inst:spoon', amber), label(P, S)";
    this.input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) this.ask(); });
    this.input.addEventListener('input', () => this.fit());
    const row = el(document, 'div', 'akr-row');
    const ask = el(document, 'button', 'akr-ask', 'Ask');
    ask.type = 'button';
    ask.addEventListener('click', () => this.ask());
    const clear = el(document, 'button', 'akr-clear', 'Clear view');
    clear.type = 'button';
    clear.addEventListener('click', () => { this.marks.clear(); this.legend.replaceChildren(); });
    this.time = el(document, 'span', 'akr-muted');
    row.append(ask, clear, this.time);
    box.append(this.input, row);
    this.element.append(box);
    this.legend = el(document, 'div', 'akr-legend');
    this.element.append(this.legend);
    this.answer = el(document, 'div', 'akr-answer');
    this.element.append(this.answer);
    this.element.append(el(document, 'h4', null, 'Competency questions'));
    this.presets = el(document, 'div', 'akr-presets');
    this.element.append(this.presets);
    const help = el(document, 'details', 'akr-help');
    help.append(el(document, 'summary', null, 'Language and visualization'));
    help.append(el(document, 'p', null, "KnowRob 3 entity queries (euROBIN D6.2): entity(X, [a, 'Class', ['property', Value], ...]), conjunctions with ',', "
      + "not(...), comparisons (M > 20), constants as 'inst:seed', classes without prefix in the avo namespace. Visualization goals, applied to every "
      + 'decided row: show(X), show(X, red|amber|green|blue|grey), focus(X), label(X, Text). A part shows as its tissue body; a step as the parts it acts on '
      + 'and the instruments it uses; an outcome as the parts it damages. Two worlds: open (a missing fact proves nothing) and declared closure '
      + '(the part graph, the steps\' parts, instruments and outcomes declared complete).'));
    this.element.append(help);
    this.loadQuestions();
    this.poll();
  }

  url(route) { return this.api.url(`/api/plugins/${NAME}/${route}`); }

  fit() {   // the editor grows with the query: its indentation mirrors the structure it describes
    this.input.rows = Math.min(18, Math.max(4, this.input.value.split('\n').length + 1));
  }

  setQuery(text) { this.input.value = text; this.fit(); }

  async poll() {
    try {
      const s = await this.api.json(this.url('status'));
      this.state.textContent = s.state === 'ready'
        ? `ready: krrood, ${s.kb?.classes ?? '?'} classes, ${s.kb?.triples_abox ?? '?'} facts (${s.loaded_s} s)`
        : s.state === 'failed' ? 'knowledge base failed' : 'knowledge base loading…';
      this.state.dataset.state = s.state;
      if (s.state === 'failed') this.state.title = s.error ?? '';
      if (s.state === 'loading') setTimeout(() => this.poll(), 1500);
    } catch (e) {
      this.state.textContent = `knowledge base: ${e.message}`;
    }
  }

  async loadQuestions() {
    const q = await this.api.json(this.url('questions'));
    this.presets.replaceChildren();
    for (const ch of q.chapters) {
      const det = el(this.doc, 'details', 'akr-chapter');
      det.open = ch.id === 'kitchen';
      det.append(el(this.doc, 'summary', null, ch.title));
      for (const p of ch.questions) {
        const b = el(this.doc, 'button', `akr-preset ${p.level}`);
        b.type = 'button';
        b.append(el(this.doc, 'span', 'pid', p.id), el(this.doc, 'span', 'txt', p.text), el(this.doc, 'span', 'why', p.why));
        if (p.checked) b.title = `recorded check: ${p.checked.agree ? 'equals' : 'DIFFERS FROM'} the SPARQL gold (open ${p.checked.open}, closure ${p.checked.closed})`;
        b.addEventListener('click', () => { this.setQuery(p.query); this.ask(); });
        det.append(b);
      }
      this.presets.append(det);
    }
  }

  sceneShown() {
    this.marks.clear();
    this.legend.replaceChildren();
    this.answer.replaceChildren();
  }

  async ask() {
    const query = this.input.value.trim();
    if (!query) return;
    this.answer.replaceChildren(el(this.doc, 'p', 'akr-muted', 'asking…'));
    let a;
    try {
      a = await this.api.postJson(this.url('ask'), { query });
    } catch (e) {
      this.answer.replaceChildren(el(this.doc, 'p', 'akr-msg', e.message));
      return;
    }
    this.time.textContent = a.ms !== undefined ? `${Math.round(a.ms)} ms` : '';
    if (a.formatted) this.setQuery(a.formatted);       // the canonical indented form (kql, as in the WindVRB panes)
    this.render(a);
    for (const f of this.onAnswer) { try { f(a); } catch (e) { console.warn(e); } }
    this.renderPaneHits();
    const legend = a.view?.length ? this.marks.apply(a.view) : (this.marks.clear(), []);
    this.legend.replaceChildren(...legend.map(([n, hex]) => {
      const s = el(this.doc, 'span', 'akr-key');
      const i = el(this.doc, 'i'); i.style.background = hexCss(hex);
      s.append(i, this.doc.createTextNode(String(n).replace(/_/g, ' ')));
      return s;
    }));
  }

  renderPaneHits() {     // which structure panes the answer reached, with a button to each
    const counts = this.structure?.counts ?? {};
    const hits = Object.entries(counts).filter(([, n]) => n > 0);
    if (!hits.length) return;
    const p = el(this.doc, 'p', 'akr-panes');
    p.append(this.doc.createTextNode('in the panes: '));
    for (const [key, n] of hits) {
      const b = el(this.doc, 'button', 'akr-panebtn', `${key[0].toUpperCase()}${key.slice(1)} (${n})`);
      b.type = 'button';
      b.addEventListener('click', () => this.showPane?.(key));
      p.append(b);
    }
    this.answer.prepend(p);
  }

  render(a) {
    const d = this.doc;
    const out = [];
    const worlds = el(d, 'div', 'akr-worlds');
    const chip = (label, w) => {
      const st = w?.status ?? a.status;
      const c = el(d, 'span', `akr-chip ${st}`, `${label}: ${STATUS_TEXT[st] ?? st}`);
      if (w?.undetermined?.length) c.textContent += ` (${w.undetermined.length} undetermined)`;
      return c;
    };
    worlds.append(chip('open world', a.open), chip('declared closure', a.closed));
    out.push(worlds);
    if (a.message) out.push(el(d, 'p', 'akr-msg', a.message));
    const decided = a.closed ?? a.open;
    const table = (rows, caption) => {
      const wrap = el(d, 'div', 'akr-table');
      const t = el(d, 'table');
      if (caption) t.append(el(d, 'caption', null, caption));
      const hr = el(d, 'tr');
      for (const c of a.columns) hr.append(el(d, 'th', null, c));
      t.append(hr);
      for (const r of rows.slice(0, 200)) {
        const tr = el(d, 'tr');
        for (const v of r) tr.append(el(d, 'td', null, String(v)));
        t.append(tr);
      }
      wrap.append(t);
      if (rows.length > 200) wrap.append(el(d, 'p', 'akr-muted', `${rows.length - 200} more rows`));
      return wrap;
    };
    if (decided?.shown?.length) out.push(table(decided.shown, `${decided.shown.length} row(s), ${a.closed ? 'declared closure' : 'open world'}`));
    if (decided?.shown_undetermined?.length) {
      const det = el(d, 'details', 'akr-und');
      det.append(el(d, 'summary', null, `${decided.shown_undetermined.length} undetermined: no world decides their negation`));
      det.append(table(decided.shown_undetermined));
      out.push(det);
    }
    if (a.open && a.closed && a.open.status !== a.closed.status) {
      out.push(el(d, 'p', 'akr-note', `The closure decides what the open world leaves open: open ${STATUS_TEXT[a.open.status] ?? a.open.status}, closure ${STATUS_TEXT[a.closed.status] ?? a.closed.status}.`));
    }
    if (a.view?.length) {
      const absent = a.view.filter((c) => (c.bodies ?? []).length && !this.marks.resolve(c.bodies).length).map((c) => c.name);
      const v = el(d, 'p', 'akr-muted', `view: ${a.view.length} command(s)`);
      if (a.unshown?.length) v.textContent += `; no body in the kitchen model: ${a.unshown.slice(0, 6).join(', ')}`;
      if (absent.length) v.textContent += `; not present in this frame: ${[...new Set(absent)].slice(0, 6).join(', ')}`;
      out.push(v);
    }
    this.answer.replaceChildren(...out);
  }
}

// %% registration

// %% research tasks (tasks.json; ?task=<id>): CRAMERA opened for one question by the hub artifact

const TASKS = new URL('tasks.json', import.meta.url).href;
const TAB_OF = { knowrob: NAME, intention: `${NAME}-intention`, realization: `${NAME}-realization`, causal: `${NAME}-causal`, perception: `${NAME}-perception`, theory: `${NAME}-theory`, scenario: `${NAME}-scenario`, sources: `${NAME}-sources`, physics: `${NAME}-physics`, aicor: `${NAME}-aicor` };

async function waitFor(cond, ms = 90000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if (await cond()) return true; await new Promise((r) => setTimeout(r, 500)); }
  return false;
}

async function applyTask(id, ctx) {
  const { context, pane, designators, structure, perception, document } = ctx;
  let task;
  try { task = (await (await fetch(TASKS)).json()).tasks.find((t) => t.id === id); } catch (e) { return; }
  if (!task) return;
  const banner = el(document, 'div', 'atk-banner');
  banner.append(el(document, 'span', 'atk-group', task.group), el(document, 'strong', null, task.title), el(document, 'span', 'atk-q', task.question));
  designators.element.prepend(banner);
  if (task.open_designators) { designators.open = new Set(task.open_designators); designators.sig = null; designators.render?.(); }
  if (task.frame === 'end') {
    for (const x of document.querySelectorAll('input[type=range]')) { x.value = x.max; x.dispatchEvent(new Event('input', { bubbles: true })); x.dispatchEvent(new Event('change', { bubbles: true })); }
  }
  const tab = TAB_OF[task.tab];
  if (tab) context.panels.show(tab);
  if (task.vignette_scene) { await waitFor(async () => ctx.scenario?.data?.vignette); ctx.scenario?.go(task.vignette_scene); }
  if (task.perception) await perception.configure(task.perception);
  if (task.aicor) { await ctx.aicor.ready; ctx.aicor.configure(task.aicor); }
  const kbReady = async () => { try { return (await context.api.json(context.api.url(`/api/plugins/${NAME}/status`))).state === 'ready'; } catch (e) { return false; } };
  if (task.query) {
    await waitFor(kbReady);
    pane.setQuery(task.query);
    await pane.ask();
    if (tab) context.panels.show(tab);
  }
  if (task.structure_question) {
    await waitFor(async () => structure.ready && structure.questionList);
    const [p, i] = task.structure_question;
    const q = structure.questionList[p]?.[i];
    if (q) { pane.setQuery(q.query); await pane.ask(); if (tab) context.panels.show(tab); }
  }
}

export function register(context) {
  const document = context.view.renderer.domElement.ownerDocument;
  const style = document.createElement('link');
  style.rel = 'stylesheet';
  style.href = STYLE_SHEET;
  document.head.append(style);
  layersInFooter(document);                  // the Layers menu as a button in the playback footer
  const marks = new SceneMarks(context.view, context.bus);
  const pane = new KnowRobPane(document, context, marks);
  context.panels.add(new SidePanel(NAME, 'Avocado KnowRob', pane.element));
  // the lab layout on avocado scenes: SDT scene left; right the action designators (top card) and KnowRob (tabs)
  const designators = new DesignatorPane(document, context, marks, pane, () => context.panels.show(NAME));
  const layout = new LabLayout(document, context, designators);
  // the Intention, Realization and Causal panes, next to KnowRob (user decision 2026-11-28: tabs on the right)
  const structure = new StructurePanes(document, context, pane);
  pane.structure = structure;
  for (const [key, label] of [['intention', 'Intention'], ['realization', 'Realization'], ['causal', 'Causal']]) {
    context.panels.add(new SidePanel(`${NAME}-${key}`, label, structure.panes[key].element));
  }
  pane.showPane = (key) => context.panels.show(`${NAME}-${key}`);
  const perception = new PerceptionPane(document, context);
  context.panels.add(new SidePanel(`${NAME}-perception`, 'Avocado perception', perception.element));
  const theory = new TheoryPane(document, context);
  context.panels.add(new SidePanel(`${NAME}-theory`, 'Theory', theory.element));
  const aicor = new AicorPane(document, context);
  context.panels.add(new SidePanel(`${NAME}-aicor`, 'AICOR', aicor.element));
  const scenario = new ScenarioPane(document, context);
  scenario.ask = async (q) => { context.panels.show(NAME); pane.setQuery(q); await pane.ask(); };
  context.panels.add(new SidePanel(`${NAME}-scenario`, 'Scenario', scenario.element));
  context.panels.add(new SidePanel(`${NAME}-sources`, 'Sources', new SourcesPane(document, context).element));
  context.panels.add(new SidePanel(`${NAME}-physics`, 'Physics', new PhysicsPane(document, context).element));
  const taskId = new URLSearchParams(document.defaultView?.location.search ?? '').get('task');
  let taskDone = false;
  context.panels.add(new SidePanel(`${NAME}-eql`, 'EQL', layout.eql));
  context.bus.subscribe(ViewerEvent.SCENE_LOADED, (scene) => {
    pane.sceneShown();
    designators.setScene(scene?.name);
    scenario.setScene(scene?.name);
    const names = [...sceneBodies(context.view.content).keys()];
    const avocado = names.some((n) => n.startsWith('avocado_'));
    layout.set(avocado);
    // the default tab on avocado scenes; after the viewer's own panels have taken the scene
    if (avocado && !taskId) setTimeout(() => context.panels.show(NAME), 400);
    if (avocado && taskId && !taskDone) {
      taskDone = true;
      setTimeout(() => applyTask(taskId, { context, pane, designators, structure, perception, aicor, scenario, document }), 600);
    }
  });
  return pane;
}
