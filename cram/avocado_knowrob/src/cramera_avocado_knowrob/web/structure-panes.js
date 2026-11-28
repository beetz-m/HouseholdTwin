/**
 * The Intention, Realization and Causal panes of the avocado lab (plugin avocado-knowrob; OKF action ontology
 * 01-intentional-causal-structure). Each pane is a compact outline of knowledge-base individuals of the live A-box
 * (avocado_explorer/live_kb.py from the lab's /api/structure): one line per element, details on demand.
 *   Intention    the mission, goals to enforce and risks to prevent (bound, predicted, what happened), strategies,
 *                objective, decision
 *   Realization  the chosen plan; per designator its motion phases, the parameters chosen for this run (and the
 *                belief they come from) and the guards on the motion
 *   Causal       the believed avocado (belief variables with their 90 % interval), its state, the causal laws
 * Queries drive them: every KnowRob answer (asked here or in the KnowRob tab) expands and colours the nodes it names,
 * and its show/label/focus goals light the referents in the 3D view. Values are set as text, never as markup.
 */

const NAME = 'avocado-knowrob';
const HEX = { red: '#d33a2c', amber: '#e0a100', green: '#1f9d55', blue: '#2b7bd6', grey: '#8a96a0', violet: '#8b6cff', answer: '#00b8a0' };
const TITLES = { intention: 'Intention · what is to be achieved, maintained, prevented', realization: 'Realization · how the intention is carried out', causal: 'Causal · the avocado as the robot believes it' };

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
};
const pct = (p) => (p === null || p === undefined ? '–' : Number(p).toFixed(2));
const words = (s) => String(s ?? '').replace(/_/g, ' ');

export class StructurePanes {
  constructor(document, context, knowrob) {
    this.doc = document;
    this.api = context.api;
    this.knowrob = knowrob;
    this.data = null;
    this.version = null;
    this.open = new Set();
    this.hits = new Map();          // iri -> colour (the last answer)
    this.panes = {};
    for (const key of ['intention', 'realization', 'causal']) {
      const p = el(document, 'section', `asp-pane asp-${key}`);
      const head = el(document, 'div', 'asp-head');
      head.append(el(document, 'strong', null, TITLES[key]));
      const st = el(document, 'span', 'asp-status', '…');
      head.append(st);
      const qs = el(document, 'details', 'asp-questions');
      qs.append(el(document, 'summary', null, 'Ask'));
      const body = el(document, 'div', 'asp-body');
      p.append(head, qs, body);
      this.panes[key] = { element: p, status: st, questions: qs, body };
    }
    knowrob.onAnswer.push((a) => this.applyAnswer(a));
    this.poll();
    setInterval(() => this.poll(), 2500);
  }

  url(route) { return this.api.url(`/api/plugins/${NAME}/${route}`); }

  async poll() {
    let d;
    try { d = await this.api.json(this.url('structure')); } catch (e) { d = { error: e.message }; }
    this.ns = d.live_ns ?? this.ns;
    this.inst = d.inst_ns ?? this.inst;
    if (d.questions && !this.questionsShown) { this.renderQuestions(d.questions); this.questionsShown = true; this.questionList = d.questions; }
    const st = d.structure;
    this.ready = Boolean(st) && d.loaded === st.version;
    const status = !st ? (d.error ?? 'waiting for the live lab') : d.loaded === st.version ? `live · knowledge base ${st.version}` : 'live · knowledge base updating…';
    for (const p of Object.values(this.panes)) p.status.textContent = status;
    if (st && st.version !== this.version) { this.data = st; this.version = st.version; this.render(); }
  }

  renderQuestions(q) {
    for (const [key, list] of Object.entries(q)) {
      const box = this.panes[key].questions;
      for (const x of list) {
        const b = el(this.doc, 'button', 'asp-q', x.text);
        b.type = 'button'; b.title = x.query;
        b.addEventListener('click', () => { this.knowrob.setQuery(x.query); this.knowrob.ask(); });
        box.append(b);
      }
    }
  }

  // %% outline nodes

  iri(id) { return this.ns + id; }

  node(parent, ids, head, details, cls = '') {
    const d = this.doc, n = el(d, 'div', `asp-node ${cls}`);
    n.dataset.ids = ids.filter(Boolean).join(' ');
    const h = el(d, 'div', 'asp-line');
    const tog = el(d, 'span', 'asp-tog', '▸');
    h.append(tog, ...head);
    const body = el(d, 'div', 'asp-details');
    details(body);
    n.append(h, body);
    const key = ids[0];
    const set = (open) => { body.hidden = !open; tog.textContent = open ? '▾' : '▸'; if (open) this.open.add(key); else this.open.delete(key); };
    set(this.open.has(key));
    h.addEventListener('click', () => set(body.hidden));
    n._set = set;
    parent.append(n);
    return n;
  }

  kv(body, k, v) {
    if (v === null || v === undefined || v === '' || (Array.isArray(v) && !v.length)) return;
    const r = el(this.doc, 'div', 'asp-kv');
    r.append(el(this.doc, 'span', 'asp-k', k), el(this.doc, 'span', null, Array.isArray(v) ? v.map(words).join(', ') : v));
    body.append(r);
  }

  tag(text, cls) { return el(this.doc, 'span', `asp-tag ${cls ?? ''}`, text); }

  section(body, title) { body.append(el(this.doc, 'h5', 'asp-sec', title)); }

  render() {
    const D = this.data;
    for (const p of Object.values(this.panes)) p.body.replaceChildren();
    this.renderIntention(D.intention, this.panes.intention.body);
    this.renderRealization(D.realization, this.panes.realization.body);
    this.renderCausal(D.causal, this.panes.causal.body);
    this.paint();
  }

  verdict(b, goal) {
    if (b.predicted === null || b.predicted === undefined) return this.tag('no prediction yet', 'muted');
    return this.tag(`${goal ? '≥' : '≤'} ${pct(goal ? b.min : b.max)} · predicted ${pct(b.predicted)}`, b.met ? 'ok' : 'bad');
  }

  renderIntention(I, body) {
    const m = I.mission;
    this.node(body, [this.iri(m.id)], [el(this.doc, 'span', 'asp-name', m.label), this.tag(m.servings, 'muted')],
      (d) => { this.kv(d, 'servings', m.servings); this.kv(d, 'bounds', m.source); }, 'asp-top');
    this.section(body, 'Goals to enforce');
    for (const g of I.goals) {
      const head = [el(this.doc, 'span', 'asp-name', words(g.effect)), this.verdict(g, true)];
      if (g.audit) head.push(this.tag(words(g.audit), g.audit === 'achieved' ? 'ok' : 'bad'));
      this.node(body, [this.iri(g.id), g.outcome && this.inst + g.outcome], head, (d) => {
        this.kv(d, 'goal', g.text); this.kv(d, 'outcome', g.outcome && words(g.outcome)); this.kv(d, 'tissue', g.parts);
        this.kv(d, 'depends on', g.depends); this.kv(d, 'observed', g.observed);
      });
    }
    this.section(body, 'Risks to prevent');
    for (const r of I.risks) {
      const head = [el(this.doc, 'span', 'asp-name', words(r.effect)), this.verdict(r, false)];
      if (r.hard) head.push(this.tag('safety rule', 'hard'));
      if (r.audit) head.push(this.tag(words(r.audit), r.audit === 'prevented' ? 'ok' : 'bad'));
      this.node(body, [this.iri(r.id), r.outcome && this.inst + r.outcome], head, (d) => {
        this.kv(d, 'risk', r.text); this.kv(d, 'threatens', r.parts); this.kv(d, 'made likely by', r.depends);
        const strat = I.strategies.filter((s) => r.strategies.includes(s.id)).map((s) => `${s.dimension}: ${s.setting}`);
        this.kv(d, 'prevented by', strat.join(' · '));
        const laws = (this.data.causal.laws || []).filter((l) => l.risks.includes(r.id)).map((l) => words(l.id.replace(/^law_/, '')));
        this.kv(d, 'decided by (causal)', laws); this.kv(d, 'observed', r.observed);
      });
    }
    this.section(body, 'Strategies');
    for (const s of I.strategies) {
      this.node(body, [this.iri(s.id)], [el(this.doc, 'span', 'asp-name', s.dimension), this.tag(s.setting, 'muted')], (d) => {
        this.kv(d, 'how', s.text); this.kv(d, 'keeps under bound', s.risks.map((x) => x.replace(/^risk_/, '')));
      });
    }
    this.section(body, 'Objective and decision');
    this.node(body, [this.iri(I.objective.id)], [el(this.doc, 'span', 'asp-name', 'objective')], (d) => this.kv(d, 'maximise', I.objective.text));
    if (I.decision) {
      this.node(body, [this.iri(I.decision.id)], [el(this.doc, 'span', 'asp-name', 'decision'), this.tag(I.decision.chosen, 'muted')],
        (d) => { this.kv(d, 'chosen', I.decision.chosen); this.kv(d, 'why', I.decision.why); });
    }
  }

  renderRealization(R, body) {
    const p = R.plan;
    this.node(body, [this.iri(p.id)], [el(this.doc, 'span', 'asp-name', 'plan'), this.tag(p.text, 'muted')], (d) => {
      this.kv(d, 'plan', p.text);
      if (p.compared) this.kv(d, 'compared', `${p.compared} plans by mental simulation, ${p.feasible} meet every bound`);
      this.kv(d, 'expected quality', p.utility === null ? null : pct(p.utility));
      for (const [k, v] of Object.entries(p.dims || {})) this.kv(d, words(k), String(v));
    }, 'asp-top');
    this.section(body, 'Designators: motion phases, parameters, guards');
    for (const des of R.designators) {
      const head = [el(this.doc, 'span', 'asp-name', des.type)];
      if (des.current) head.push(this.tag('current', 'hard'));
      const ids = [this.inst + des.step, ...des.phases.flatMap((ph) => [this.iri(ph.id), ...ph.params.map((x) => this.iri(x.id)), ...ph.guards.map((x) => this.iri(x.id))])];
      this.node(body, ids, head, (d) => {
        const ol = el(this.doc, 'ol', 'asp-phases');
        for (const ph of des.phases) {
          const li = el(this.doc, 'li', null, ph.text);
          for (const x of ph.params) li.append(el(this.doc, 'div', 'asp-param', `${x.name} = ${x.value}${x.belief.length ? `  (from ${x.belief.map((b) => words(b.replace(/^belief_/, ''))).join(', ')})` : ''}`));
          for (const g of ph.guards) li.append(el(this.doc, 'div', 'asp-guard', `guard: ${g.text}${g.risk ? `  → prevents ${words(g.risk.replace(/^risk_/, ''))}` : ''}`));
          ol.append(li);
        }
        d.append(ol);
      });
    }
  }

  renderCausal(C, body) {
    const top = C.detected ? `belief after ${C.observations ?? '?'} observation steps · effective sample size ${C.ess ?? '?'}` : 'not detected yet: no belief (detect the avocado)';
    body.append(el(this.doc, 'p', 'asp-muted', top));
    if (C.belief.length) this.section(body, 'Believed avocado');
    for (const b of C.belief) {
      const span = el(this.doc, 'span', 'asp-bar');
      const lo = Number(b.p05), hi = Number(b.p95), m = Number(b.mean);
      if (Number.isFinite(lo) && Number.isFinite(hi) && hi > lo) {
        const range = hi - lo, pad = range * 0.25, a = lo - pad, z = hi + pad;
        const seg = el(this.doc, 'i', 'asp-int'); seg.style.left = `${((lo - a) / (z - a)) * 100}%`; seg.style.width = `${(range / (z - a)) * 100}%`;
        const dot = el(this.doc, 'b', 'asp-mean'); dot.style.left = `${((m - a) / (z - a)) * 100}%`;
        span.append(seg, dot);
      }
      this.node(body, [this.iri(b.id), b.hidden && this.inst + b.hidden],
        [el(this.doc, 'span', 'asp-name', words(b.variable)), el(this.doc, 'span', 'asp-num', `${pct(b.mean)} ± ${pct(b.sd)} ${b.unit ?? ''}`), span],
        (d) => { this.kv(d, '90 % interval', `${pct(b.p05)} – ${pct(b.p95)} ${b.unit ?? ''}`); this.kv(d, 'estimates', b.hidden && words(b.hidden)); this.kv(d, 'describes', words(b.part)); });
    }
    if (C.state.length) this.section(body, 'State');
    for (const s of C.state) this.node(body, [this.iri(s.id)], [el(this.doc, 'span', 'asp-name', words(s.attribute)), this.tag(words(s.value), 'muted')], (d) => this.kv(d, 'of', words(s.part)));
    this.section(body, 'Causal laws of the believed world');
    for (const l of C.laws) {
      this.node(body, [this.iri(l.id)], [el(this.doc, 'span', 'asp-name', words(l.id.replace(/^law_/, ''))), this.tag(l.risks.map((r) => words(r.replace(/^risk_/, ''))).join(', ') || '—', 'muted')], (d) => {
        this.kv(d, 'law', l.text); this.kv(d, 'reads', l.inputs); this.kv(d, 'decides', l.risks.map((r) => r.replace(/^risk_/, ''))); this.kv(d, 'acts in', l.parts);
      });
    }
  }

  // %% answers drive the panes

  applyAnswer(a) {
    this.hits = new Map();
    const decided = a.closed ?? a.open;
    for (const row of decided?.rows ?? []) for (const v of row) if (typeof v === 'string' && v.startsWith('http')) this.hits.set(v, this.hits.get(v) ?? 'answer');
    for (const c of a.view ?? []) if (c.op === 'show' && c.target) this.hits.set(c.target, c.colour ?? 'answer');
    this.paint(true);
  }

  paint(expand = false) {
    const counts = {};
    for (const [key, p] of Object.entries(this.panes)) {
      let n = 0, first = null;
      for (const node of p.body.querySelectorAll('.asp-node')) {
        const ids = (node.dataset.ids || '').split(' ');
        const hit = ids.map((i) => this.hits.get(i)).find(Boolean);
        node.classList.toggle('hit', Boolean(hit));
        node.style.setProperty('--hit', hit ? HEX[hit] ?? HEX.answer : 'transparent');
        if (hit) { n += 1; first = first ?? node; if (expand) node._set(true); }
      }
      counts[key] = n;
      if (expand && first && p.element.isConnected && p.element.offsetParent) first.scrollIntoView({ block: 'nearest' });
    }
    this.counts = counts;
  }
}
