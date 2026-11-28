/**
 * The action designator pane of the avocado lab (plugin avocado-knowrob), in the top card of the right column on
 * avocado scenes (the EQL pane moves to a tab of its own). Each designator of the lab is shown in the KnowRob entity
 * syntax with its roles (lit in the 3D view on demand), task model (goal, preconditions, effects, motion phases,
 * parameters with their sources, failures with cue and recovery), whether it can be performed now and why not, a
 * Perform button that sends it to the live lab, and KnowRob questions about it that the KnowRob pane answers. Below:
 * the run so far (execution monitoring: expected vs measured, verdict; the log).
 */

const NAME = 'avocado-knowrob';
const ROLE_COLOUR = { object: 'green', tool: 'amber', arm: 'blue', 'holding-arm': 'violet', location: 'grey', sensor: 'red', robot: 'grey' };

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

export class DesignatorPane {
  constructor(document, context, marks, knowrob, showKnowRob) {
    this.doc = document;
    this.api = context.api;
    this.marks = marks;
    this.knowrob = knowrob;
    this.showKnowRob = showKnowRob;
    this.library = [];
    this.state = null;
    this.open = new Set(['cut']);
    this.followRunning = true;
    this.sceneLive = true;      // a recording is shown: designators without Perform (the live lab is another world)
    this.lastLit = null;
    this.element = el(document, 'section', 'avo-designators');
    const head = el(document, 'div', 'adp-head');
    head.append(el(document, 'strong', null, 'Action designators · avocado lab'));
    this.status = el(document, 'span', 'adp-status', 'lab: …');
    head.append(this.status);
    this.element.append(head);
    const opts = el(document, 'label', 'adp-opt');
    const cb = el(document, 'input'); cb.type = 'checkbox'; cb.checked = true;
    cb.addEventListener('change', () => { this.followRunning = cb.checked; });
    opts.append(cb, document.createTextNode(" light the running designator's roles"));
    this.element.append(opts);
    this.list = el(document, 'div', 'adp-list');
    this.element.append(this.list);
    this.element.append(el(document, 'h4', null, 'The run'));
    this.run = el(document, 'div', 'adp-run');
    this.element.append(this.run);
    this.load();
  }

  url(route) { return this.api.url(`/api/plugins/${NAME}/${route}`); }

  async load() {
    try { this.library = await this.api.json(this.url('designators')); } catch (e) { this.list.textContent = `designators: ${e.message}`; return; }
    await this.poll();
  }

  async poll() {
    if (!this.timer) this.timer = setInterval(() => { if (this.element.isConnected) this.poll(); }, 1500);
    try { this.state = await this.api.json(this.url('designators/state')); } catch (e) { this.state = { live: false, reason: e.message }; }
    this.render();
  }

  setScene(name) { this.sceneLive = name === '__live__'; this.sig = null; if (this.state) this.render(); }

  render() {
    const raw = this.state ?? { live: false };
    const s = this.sceneLive ? raw : { ...raw, live: false, recording: true };
    this.status.textContent = s.live ? (s.busy ? `lab: performing ${s.busy}${s.queued ? ` · ${s.queued} queued` : ''}` : 'lab: ready (live)')
      : s.recording ? 'a recording: designators shown, Perform only in the live view' : 'no live lab: designators shown, Perform off';
    this.status.dataset.state = s.live ? (s.busy ? 'busy' : 'ready') : 'off';
    const sig = JSON.stringify([s.live, s.busy, s.available, [...this.open]]);
    if (sig !== this.sig) { this.sig = sig; this.renderList(); }
    this.renderRun();
    if (this.followRunning && s.busy && s.busy !== this.lastLit) {
      const d = this.library.find((x) => x.name === s.busy);
      if (d) this.light(d, undefined, false);         // following a run does not move the camera
      this.lastLit = s.busy;
    }
    if (!s.busy) this.lastLit = null;
  }

  renderList() {
    const d = this.doc, s = this.sceneLive ? (this.state ?? {}) : { live: false };
    this.list.replaceChildren();
    for (const des of this.library) {
      const avail = s.live ? (s.available?.[des.name] ?? 'yes') : 'no: no live lab';
      const ok = String(avail).startsWith('yes');
      const running = s.busy === des.name;
      const card = el(d, 'div', `adp-card${running ? ' running' : ''}`);
      const row = el(d, 'div', 'adp-row');
      const tog = el(d, 'button', 'adp-tog', this.open.has(des.name) ? '▾' : '▸');
      tog.type = 'button';
      tog.addEventListener('click', () => { this.open.has(des.name) ? this.open.delete(des.name) : this.open.add(des.name); this.sig = null; this.render(); });
      const title = el(d, 'span', 'adp-type', des.type);
      const chip = el(d, 'span', `adp-chip ${running ? 'running' : ok ? 'ok' : 'no'}`, running ? 'performing' : ok ? 'can be performed' : 'not now');
      if (!ok) chip.title = String(avail).replace(/^no:\s*/, '');
      const lit = el(d, 'button', 'adp-btn', 'Show roles');
      lit.type = 'button';
      lit.addEventListener('click', () => this.light(des));
      const go = el(d, 'button', 'adp-go', 'Perform');
      go.type = 'button'; go.disabled = !ok || Boolean(s.busy);
      go.title = ok ? `send ${des.type} to the lab` : String(avail).replace(/^no:\s*/, 'Not now: ');
      go.addEventListener('click', () => this.perform(des));
      row.append(tog, title, chip, lit, go);
      card.append(row);
      if (!ok && s.live) card.append(el(d, 'div', 'adp-why', String(avail).replace(/^no:\s*/, 'not now: ')));
      if (this.open.has(des.name)) card.append(this.details(des));
      this.list.append(card);
    }
  }

  details(des) {
    const d = this.doc, box = el(d, 'div', 'adp-details');
    box.append(el(d, 'pre', 'adp-entity', des.text));
    const roles = el(d, 'table', 'adp-table');
    const hr = el(d, 'tr'); ['role', 'filler', ''].forEach((h) => hr.append(el(d, 'th', null, h))); roles.append(hr);
    for (const r of des.roles) {
      const tr = el(d, 'tr');
      const sw = el(d, 'i', `adp-sw c-${ROLE_COLOUR[r.role] ?? 'grey'}`);
      const td = el(d, 'td'); td.append(sw, d.createTextNode(r.role));
      tr.append(td, el(d, 'td', null, r.filler + (r.iri ? `  (inst:${r.iri})` : '')));
      const b = el(d, 'button', 'adp-mini', 'show'); b.type = 'button';
      b.disabled = !r.bodies?.length;
      b.addEventListener('click', () => this.light(des, r.role));
      const tdb = el(d, 'td'); tdb.append(b); tr.append(tdb);
      roles.append(tr);
    }
    box.append(roles);
    if (des.goal) box.append(this.kv('goal', des.goal));
    if (des.pre?.length) box.append(this.kv('preconditions', des.pre.join(' · ')));
    if (des.effects?.length) box.append(this.kv('effects', des.effects.join(' · ')));
    if (des.phases?.length) {
      const ol = el(d, 'ol', 'adp-phases');
      for (const p of des.phases) ol.append(el(d, 'li', null, p));
      const w = el(d, 'div'); w.append(el(d, 'div', 'adp-k', 'motion phases'), ol); box.append(w);
    }
    if (des.params?.length) {
      const t = el(d, 'table', 'adp-table');
      const h = el(d, 'tr'); ['parameter', 'value', 'basis'].forEach((x) => h.append(el(d, 'th', null, x))); t.append(h);
      for (const p of des.params) { const tr = el(d, 'tr'); tr.append(el(d, 'td', null, p.name), el(d, 'td', null, String(p.value)), el(d, 'td', null, p.note ?? '')); t.append(tr); }
      box.append(t);
    }
    if (des.failures?.length) {
      const t = el(d, 'table', 'adp-table');
      const h = el(d, 'tr'); ['failure', 'cue', 'recovery'].forEach((x) => h.append(el(d, 'th', null, x))); t.append(h);
      for (const f of des.failures) { const tr = el(d, 'tr'); tr.append(el(d, 'td', null, f.name), el(d, 'td', null, f.cue), el(d, 'td', null, f.recovery)); t.append(tr); }
      box.append(t);
    }
    if (des.model || des.sources?.length) box.append(this.kv('model', `${des.model ?? ''}${des.sources?.length ? `  [${des.sources.join(', ')}]` : ''}`));
    if (des.queries?.length) {
      const q = el(d, 'div', 'adp-queries');
      q.append(el(d, 'div', 'adp-k', 'ask KnowRob'));
      for (const x of des.queries) {
        const b = el(d, 'button', 'adp-mini', x.text); b.type = 'button'; b.title = x.query;
        b.addEventListener('click', () => { this.showKnowRob(); this.knowrob.setQuery(x.query); this.knowrob.ask(); });
        q.append(b);
      }
      box.append(q);
    }
    return box;
  }

  kv(k, v) {
    const w = el(this.doc, 'div', 'adp-kv');
    w.append(el(this.doc, 'span', 'adp-k', k), el(this.doc, 'span', null, v));
    return w;
  }

  light(des, onlyRole, autoFocus = true) {
    const view = [];
    for (const r of des.roles) {
      if (onlyRole && r.role !== onlyRole) continue;
      if (!r.bodies?.length) continue;
      view.push({ op: 'show', bodies: r.bodies, colour: ROLE_COLOUR[r.role] ?? 'grey', name: r.role });
      view.push({ op: 'label', bodies: r.bodies, name: r.role, text: r.filler });
    }
    this.marks.apply(view, { autoFocus });
  }

  async perform(des) {
    let r;
    try { r = await this.api.postJson(this.url('designators/perform'), { name: des.name }); } catch (e) { r = { ok: false, message: e.message }; }
    if (r && r.ok === false) this.status.textContent = r.message ?? 'not performed';
    this.poll();
  }

  renderRun() {
    const d = this.doc, s = this.sceneLive ? (this.state ?? {}) : { live: false };
    if (!s.live) { this.run.replaceChildren(el(d, 'p', 'adp-muted', 'Start the live lab (cram/avocado_lab.sh) to perform designators; a recording shows its plan in the Plan tab.')); return; }
    const sig = JSON.stringify([s.monitoring, s.log?.slice(0, 8)]);
    if (sig === this.runSig) return;
    this.runSig = sig;
    const out = [];
    if (s.monitoring?.length) {
      const t = el(d, 'table', 'adp-table');
      const h = el(d, 'tr'); ['designator', 'expected', 'measured', 'verdict'].forEach((x) => h.append(el(d, 'th', null, x))); t.append(h);
      for (const m of s.monitoring) {
        const tr = el(d, 'tr');
        const v = String(m.verdict ?? '');
        const tag = el(d, 'span', `adp-verdict ${v.startsWith('as') ? 'ok' : v.split(' ')[0]}`, v);
        const tdv = el(d, 'td'); tdv.append(tag);
        tr.append(el(d, 'td', null, m.step ?? ''), el(d, 'td', null, m.expected ?? ''), el(d, 'td', null, m.measured ?? ''), tdv);
        t.append(tr);
      }
      out.push(t);
    }
    const log = (s.log ?? []).slice(0, 8);
    if (log.length) {
      const ul = el(d, 'ul', 'adp-log');
      for (const l of log) ul.append(el(d, 'li', null, `${l.clock ?? ''}  ${l.name}: ${l.state}${l.detail ? ' — ' + l.detail : ''}`));
      out.push(ul);
    }
    if (!out.length) out.push(el(d, 'p', 'adp-muted', 'Nothing performed yet in this lab session.'));
    this.run.replaceChildren(...out);
  }
}

// %% the lab layout: designators in the top card of the right column, EQL in a tab, KnowRob in the tabs below

export class LabLayout {
  constructor(document, context, designators) {
    this.doc = document;
    this.designators = designators;
    this.eql = el(document, 'div', 'adp-eql');
    this.note = el(document, 'p', 'adp-muted', 'On avocado scenes the EQL pane is here; elsewhere it is in the card above the tabs.');
    this.eql.append(this.note);
    this.on = false;
  }

  set(on) {
    const slot = this.doc.getElementById('query-slot');
    if (!slot || on === this.on) return;
    if (on) {
      this.moved = [...slot.childNodes];
      for (const n of this.moved) this.eql.append(n);
      this.note.remove();
      this.wasHidden = slot.hidden;
      slot.hidden = false;
      slot.append(this.designators.element);
      slot.classList.add('adp-slot');
    } else {
      this.designators.element.remove();
      for (const n of this.moved ?? []) slot.append(n);
      this.eql.prepend(this.note);
      slot.hidden = this.wasHidden;
      slot.classList.remove('adp-slot');
    }
    this.on = on;
  }
}
