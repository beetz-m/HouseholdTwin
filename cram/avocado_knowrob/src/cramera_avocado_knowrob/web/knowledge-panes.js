/**
 * Two panes of the avocado lab (plugin avocado-knowrob):
 *   SourcesPane  knowledge mined from biology and health/medical sources (knowledge/mined/avocado_candidates.json):
 *                each candidate fact with its quote, source, strength, caveats and what it would change in the twin
 *                (register value, risk, safety rule, strategy, causal law, step, knowledge base). The review gate:
 *                accept / reject / check with a note, kept in knowledge/mined/reviews.json. Nothing enters the register
 *                or the knowledge base without an accept, and not automatically then either.
 *   PhysicsPane  the physics simulation behind the avocado's mechanics: the Isaac Sim FEM squeeze (PhysX volume
 *                deformable avocados at ripeness stages 1..5, test_reports/avocado_squeeze.json) that calibrates the
 *                belief's stiffness model, and the reduced-order process mechanics the lab runs.
 * Values are set as text, never as markup.
 */

const NAME = 'avocado-knowrob';
const SVGNS = 'http://www.w3.org/2000/svg';

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
};
const svg = (doc, tag, attrs) => { const e = doc.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v)); return e; };

const TARGET = { register: 'register value', risk: 'new risk', safety_rule: 'safety rule', strategy: 'strategy', causal_law: 'causal law', step: 'plan step', knowledge_base: 'knowledge base' };
const DECISION = { accept: 'accepted', reject: 'rejected', check: 'to check' };

export class SourcesPane {
  constructor(document, context) {
    this.doc = document;
    this.api = context.api;
    this.filter = { topic: 'all', decision: 'all' };
    const d = document;
    this.element = el(d, 'section', 'ath-pane');
    const head = el(d, 'div', 'asp-head');
    head.append(el(d, 'strong', null, 'Sources · knowledge mined from biology and health'));
    this.status = el(d, 'span', 'asp-status', 'loading…');
    head.append(this.status);
    this.element.append(head, el(d, 'p', 'akr-note', 'Candidate facts about avocados from peer-reviewed papers, official bodies and extension services, '
      + 'each with its quote and what it would change in the twin. Nothing enters the register or the knowledge base without your accept.'));
    this.filters = el(d, 'div', 'akr-row');
    this.summary = el(d, 'div', 'ath-chips');
    this.list = el(d, 'div', 'ath-live');
    this.element.append(this.filters, this.summary, this.list);
    this.ready = this.load();
  }

  url(r) { return this.api.url(`/api/plugins/${NAME}/${r}`); }

  async load() {
    try { this.data = await this.api.json(this.url('mined')); } catch (e) { this.data = { error: e.message }; }
    this.renderFilters();
    this.render();
  }

  renderFilters() {
    const d = this.doc;
    this.filters.replaceChildren();
    const sel = (key, opts) => {
      const s = el(d, 'select');
      for (const [v, t] of opts) { const o = el(d, 'option', null, t); o.value = v; s.append(o); }
      s.value = this.filter[key];
      s.addEventListener('change', () => { this.filter[key] = s.value; this.render(); });
      return s;
    };
    const subs = [...new Set((this.data?.candidates ?? []).map((c) => `${c.topic}/${c.subtopic}`))].sort();
    this.filters.append(el(d, 'span', 'asp-k', 'show'),
      sel('topic', [['all', 'all topics'], ['biology', 'biology'], ['health', 'health'], ...subs.map((s) => [s, s.replace('/', ': ').replace(/_/g, ' ')])]),
      sel('decision', [['all', 'any decision'], ['open', 'not yet reviewed'], ['accept', 'accepted'], ['reject', 'rejected'], ['check', 'to check']]));
  }

  render() {
    const d = this.doc, t = this.data ?? {};
    if (t.error) { this.status.textContent = 'failed'; this.list.replaceChildren(el(d, 'p', 'akr-msg', t.error)); return; }
    const cands = t.candidates ?? [], rv = t.reviews ?? {};
    const n = (k) => Object.values(rv).filter((r) => r.decision === k).length;
    this.status.textContent = `${cands.length} candidates · ${n('accept')} accepted · ${n('reject')} rejected · ${cands.length - Object.keys(rv).length} open`;
    this.summary.replaceChildren();
    const byT = {};
    for (const c of cands) byT[c.suggests?.target] = (byT[c.suggests?.target] ?? 0) + 1;
    for (const [k, v] of Object.entries(byT)) this.summary.append(el(d, 'span', 'ath-rel', `${TARGET[k] ?? k}: ${v}`));
    const f = this.filter;
    const shown = cands.filter((c) => (f.topic === 'all' || c.topic === f.topic || `${c.topic}/${c.subtopic}` === f.topic)
      && (f.decision === 'all' || (f.decision === 'open' ? !rv[c.id] : rv[c.id]?.decision === f.decision)));
    this.list.replaceChildren(...shown.map((c) => this.card(c, rv[c.id])));
  }

  card(c, r) {
    const d = this.doc, box = el(d, 'div', `ath-card${r ? ` ${r.decision === 'accept' ? 'ok' : r.decision === 'reject' ? 'bad' : ''}` : ''}`);
    const top = el(d, 'div', 'ath-row');
    top.append(el(d, 'span', 'ath-n', c.id), el(d, 'span', 'asp-k', `${c.topic} · ${c.subtopic.replace(/_/g, ' ')}`),
      el(d, 'span', 'adp-chip', c.strength), el(d, 'span', 'adp-chip', c.source?.kind ?? ''));
    if (r) top.append(el(d, 'span', `asp-tag ${r.decision === 'accept' ? 'ok' : r.decision === 'reject' ? 'hard' : 'muted'}`, DECISION[r.decision]));
    box.append(top, el(d, 'div', 'asp-name', c.claim));
    const val = c.value !== null && c.value !== undefined ? `${c.value}${c.unit ? ` ${c.unit}` : ''}` : c.range ? `${c.range[0]}–${c.range[1]}${c.unit ? ` ${c.unit}` : ''}` : null;
    if (val) box.append(el(d, 'div', 'ath-mono', `value: ${val} · ${c.species_or_cultivar}`));
    const q = el(d, 'blockquote', 'asr-quote', c.quote);
    box.append(q);
    const src = el(d, 'div', 'akr-muted');
    src.append(d.createTextNode(`${c.source?.citation ?? ''} `));
    if (/^https:\/\//.test(c.source?.url ?? '')) { const a = el(d, 'a', null, 'source'); a.href = c.source.url; a.target = '_blank'; a.rel = 'noopener'; src.append(a); }
    box.append(src);
    const ch = el(d, 'div', 'asr-change');
    ch.append(el(d, 'strong', null, `→ ${TARGET[c.suggests?.target] ?? c.suggests?.target}: ${c.suggests?.key ?? ''}. `), d.createTextNode(c.suggests?.change ?? ''));
    box.append(ch);
    if (c.conflicts_with) box.append(el(d, 'div', 'akr-msg', `conflicts with: ${c.conflicts_with}`));
    if (c.caveats) box.append(el(d, 'div', 'akr-muted', `caveats: ${c.caveats}`));
    const row = el(d, 'div', 'akr-row');
    const note = el(d, 'input', 'asr-note'); note.placeholder = 'note (optional)'; note.value = r?.note ?? '';
    for (const [k, label] of [['accept', 'Accept'], ['check', 'Check later'], ['reject', 'Reject'], ['undecided', 'Undo']]) {
      const b = el(d, 'button', k === 'accept' ? 'adp-go' : 'adp-btn', label); b.type = 'button';
      if (k === 'undecided' && !r) continue;
      b.addEventListener('click', async () => {
        try {
          const res = await this.api.postJson(this.url('mined/review'), { id: c.id, decision: k, note: note.value });
          if (res.ok) { this.data.reviews = res.reviews; this.render(); }
        } catch (e) { box.append(el(d, 'p', 'akr-msg', e.message)); }
      });
      row.append(b);
    }
    row.append(note);
    box.append(row);
    return box;
  }
}

export class PhysicsPane {
  constructor(document, context) {
    this.doc = document;
    this.api = context.api;
    const d = document;
    this.element = el(d, 'section', 'ath-pane');
    const head = el(d, 'div', 'asp-head');
    head.append(el(d, 'strong', null, 'Physics · simulated mechanics of the avocado'));
    this.status = el(d, 'span', 'asp-status', 'loading…');
    head.append(this.status);
    this.body = el(d, 'div', 'ath-live');
    this.element.append(head, this.body);
    this.ready = this.load();
  }

  async load() {
    let t;
    try { t = await this.api.json(this.api.url(`/api/plugins/${NAME}/physics`)); } catch (e) { t = { error: e.message }; }
    this.render(t);
  }

  render(t) {
    const d = this.doc;
    this.body.replaceChildren();
    if (t.error) { this.status.textContent = 'failed'; this.body.append(el(d, 'p', 'akr-msg', t.error)); return; }
    const fem = t.fem;
    this.status.textContent = `Isaac Sim FEM · ${fem.lanes.length} ripeness stages`;
    this.body.append(el(d, 'h5', 'asp-sec', 'Squeeze test in Isaac Sim (PhysX FEM volume deformable)'),
      el(d, 'p', 'akr-note', `A Hass avocado (${Number(fem.L_mm).toFixed(0)} × ${Number(fem.D_mm).toFixed(0)} mm) squeezed between a fixed and a force-limited plate, `
        + 'force steps 0.5 to 8 N, one lane per ripeness stage. The flesh modulus per stage comes from the register (Farinas 2021 endpoints, 2.29 → 0.16 MPa). '
        + 'The curves calibrate the stiffness model of the robot\'s ripeness belief, which the SqueezeTest designator updates.'));
    this.body.append(this.chart(fem.lanes));
    const tb = el(d, 'table', 'adp-table');
    const h = el(d, 'tr'); ['stage', 'E (MPa)', 'k at 4 N (N/mm)', 'indentation at 8 N (mm)'].forEach((x) => h.append(el(d, 'th', null, x))); tb.append(h);
    for (const l of fem.lanes) {
      const tr = el(d, 'tr');
      const at8 = l.curve.find((c) => c.F === 8)?.d_fruit_mm;
      tr.append(el(d, 'td', 'ath-num', l.stage), el(d, 'td', 'ath-num', l.E_MPa.toFixed(2)), el(d, 'td', 'ath-num', l.k_secant_4N_N_per_mm?.toFixed(2) ?? '—'),
        el(d, 'td', 'ath-num', at8 !== undefined ? at8.toFixed(2) : '—'));
      tb.append(tr);
    }
    this.body.append(tb);
    this.body.append(el(d, 'p', 'akr-muted', `Model limits: ${fem.avocado}. Rig compliance: ${fem.rig_compliance_mm}. `
      + 'Soft lanes converge at about 4000 Hz / 250 iterations; stiff lanes stay below Hertz contact theory (about 0.6–0.8). '
      + 'No fracture, cutting or seed adhesion in the FEM.'));
    this.body.append(el(d, 'h5', 'asp-sec', 'Reduced-order mechanics in the lab'));
    const ul = el(d, 'ul', 'apc-list');
    for (const s of ['Squeeze: Hertz-type stiffness from the flesh modulus; bruise when F exceeds bruise_force_ratio × penetrometer force (calibrated by the FEM above)',
      'Cut round the seed: blade force against flesh resistance per stage; partly scored when the force limit stalls the blade',
      'Twist apart: torque against the scored flesh and the seed adhesion; torn when the flesh does not release at the seed',
      'Remove the seed: spoon lever force; the seed coat stays in the cavity when it adheres to the flesh',
      'Ripening and browning over time: rate × Q10 temperature factor; browning ΔE = k √t under the treatment'])
      ul.append(el(d, 'li', null, s));
    this.body.append(ul, el(d, 'p', 'akr-note', 'Next (planned): the motion study, with force and torque profiles per motion phase, '
      + 'predicted bands over the believed avocados against measured ones, and feedback loops that regulate cutting, twisting, squeezing and spooning.'));
  }

  chart(lanes) {
    const d = this.doc, W = 390, H = 210, m = { l: 40, r: 80, t: 14, b: 32 };
    const xmax = Math.ceil(Math.max(...lanes.flatMap((l) => l.curve.map((c) => c.d_fruit_mm))) * 2) / 2, ymax = 8;
    const X = (v) => m.l + (v / xmax) * (W - m.l - m.r), Y = (v) => H - m.b - (v / ymax) * (H - m.t - m.b);
    const s = svg(d, 'svg', { viewBox: `0 0 ${W} ${H}`, class: 'aph-chart', role: 'img', 'aria-label': 'force over indentation per ripeness stage' });
    for (let v = 0; v <= ymax; v += 2) {
      s.append(svg(d, 'line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'aph-grid' }));
      const tx = svg(d, 'text', { x: m.l - 5, y: Y(v) + 3, 'text-anchor': 'end', class: 'aph-tick' }); tx.textContent = v; s.append(tx);
    }
    for (let v = 0; v <= xmax + 1e-9; v += 0.5) {
      const tx = svg(d, 'text', { x: X(v), y: H - m.b + 13, 'text-anchor': 'middle', class: 'aph-tick' }); tx.textContent = v; s.append(tx);
    }
    const xl = svg(d, 'text', { x: (m.l + W - m.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'aph-tick' }); xl.textContent = 'indentation (mm)'; s.append(xl);
    const yl = svg(d, 'text', { x: m.l - 5, y: m.t - 4, 'text-anchor': 'end', class: 'aph-tick' }); yl.textContent = 'F (N)'; s.append(yl);
    lanes.forEach((l, i) => {
      const pts = [[0, 0], ...l.curve.map((c) => [c.d_fruit_mm, c.F])];
      const col = `hsl(${100 - i * 15} 55% ${40 + i * 4}%)`;
      s.append(svg(d, 'polyline', { points: pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 1.8 }));
      // legend at the right edge, one row per stage, tied to the curve's end by colour
      const ly = m.t + 4 + i * 13;
      s.append(svg(d, 'line', { x1: W - m.r + 6, x2: W - m.r + 18, y1: ly, y2: ly, stroke: col, 'stroke-width': 2.2 }));
      const tx = svg(d, 'text', { x: W - m.r + 22, y: ly + 3, class: 'aph-tick' }); tx.textContent = `stage ${l.stage}`; s.append(tx);
    });
    return s;
  }
}
