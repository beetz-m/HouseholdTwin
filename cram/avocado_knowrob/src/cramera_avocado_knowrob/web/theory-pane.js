/**
 * The Theory pane of the avocado lab (plugin avocado-knowrob): the microtheory's action axioms (theory/axioms.py) and
 * their audit on what the robot actually did (cram/avocado_theory_live.py).
 *   Live audit      every executed step (also those a mission runs): the relations before and after (abstraction
 *                   alpha of the simulated kitchen), and whether the precondition held, which guarded branch explains
 *                   the change, whether the guard selected that branch, and that nothing else changed (frame)
 *   Axioms          precondition, guard and branches per action, in the interval language holds / occurs / meets
 *   Stored audit    1350 simulated episodes with their counterexamples: same relations and action, different outcome,
 *                   where only the hidden attributes decide (why the robot needs a belief, not just the relations)
 * Polls the plugin's theory route every 3 s while shown. Values are set as text, never as markup.
 */

const NAME = 'avocado-knowrob';

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
};

export class TheoryPane {
  constructor(document, context) {
    this.doc = document;
    this.api = context.api;
    this.data = null;
    this.sig = null;
    const d = document;
    this.element = el(d, 'section', 'ath-pane');
    const head = el(d, 'div', 'asp-head');
    head.append(el(d, 'strong', null, 'Theory · do the axioms hold?'));
    this.status = el(d, 'span', 'asp-status', 'loading…');
    head.append(this.status);
    this.element.append(head, el(d, 'p', 'akr-note', 'The action axioms of the avocado microtheory, checked on every step the robot executes: '
      + 'did the precondition hold, which guarded branch explains the change, and did nothing else change?'));
    this.live = el(d, 'div', 'ath-live');
    this.facts = el(d, 'div', 'ath-facts');
    this.axioms = el(d, 'details', 'ath-sec');
    this.axioms.append(el(d, 'summary', null, 'The axioms'));
    this.axBody = el(d, 'div', 'ath-axioms');
    this.axioms.append(this.axBody);
    this.stored = el(d, 'details', 'ath-sec');
    this.stored.append(el(d, 'summary', null, 'The stored audit and its counterexamples'));
    this.stBody = el(d, 'div');
    this.stored.append(this.stBody);
    this.element.append(this.facts, this.live, this.axioms, this.stored);
    this.ready = this.poll();
    setInterval(() => { if (this.element.isConnected && this.element.offsetParent !== null) this.poll(); }, 3000);
  }

  async poll() {
    let d;
    try { d = await this.api.json(this.api.url(`/api/plugins/${NAME}/theory`)); } catch (e) { d = { error: e.message }; }
    const sig = JSON.stringify([d.error, d.live, d.steps?.length, d.facts]);
    if (sig === this.sig) return;
    this.sig = sig;
    this.data = d;
    this.render();
  }

  render() {
    const d = this.doc, t = this.data ?? {};
    if (t.error) { this.status.textContent = 'failed'; this.live.replaceChildren(el(d, 'p', 'akr-msg', t.error)); return; }
    this.status.textContent = t.live ? `live · ${t.held}/${t.audited} steps hold` : 'no live run';
    // the relations now
    this.facts.replaceChildren();
    if (t.live) {
      this.facts.append(el(d, 'h5', 'asp-sec', 'Relations that hold now (abstraction of the simulated kitchen)'));
      const w = el(d, 'div', 'ath-chips');
      for (const f of t.facts ?? []) w.append(el(d, 'span', 'ath-rel', f));
      this.facts.append(w);
    } else if (t.note) this.facts.append(el(d, 'p', 'akr-muted', t.note));
    // the live audit, newest first
    this.live.replaceChildren(el(d, 'h5', 'asp-sec', 'Live audit of the executed steps'));
    if (!t.steps?.length) this.live.append(el(d, 'p', 'akr-muted', t.live ? 'No action step since the last reset. Perform a designator or a mission.' : 'Start the lab to audit steps live.'));
    for (const s of [...(t.steps ?? [])].reverse()) this.live.append(this.stepCard(s));
    // the axioms
    this.axBody.replaceChildren();
    for (const a of t.axioms ?? []) this.axBody.append(this.axiomCard(a));
    // the stored audit
    this.stBody.replaceChildren();
    const s = t.stored;
    if (s) {
      const tb = el(d, 'table', 'adp-table');
      for (const [k, v] of [['episodes', s.episodes], ['steps audited', s.steps], ['precondition violations', s.pre_violations],
        ['no branch explains the change', s.branch_mismatches], ['guard selected another branch', s.guard_mismatches],
        ['frame violations', s.frame_violations], ['counterexamples', s.counterexamples]]) {
        const tr = el(d, 'tr'); tr.append(el(d, 'td', null, k), el(d, 'td', 'ath-num', v)); tb.append(tr);
      }
      this.stBody.append(tb, el(d, 'p', 'akr-note', 'A counterexample is a pair of steps with the same relations and the same action but different outcomes: '
        + 'the relations alone do not determine the effect, the hidden attributes (ripeness, seed-coat adhesion, the force) do. '
        + `By action: ${Object.entries(s.by_action ?? {}).map(([a, n]) => `${a} ${n}`).join(', ')}.`));
      for (const x of (s.examples ?? []).slice(0, 4)) {
        const c = el(d, 'div', 'ath-card');
        c.append(el(d, 'div', 'ath-title', `${x.action} in {${x.state.join(', ')}}`));
        for (const o of x.outcomes) c.append(el(d, 'div', 'ath-mono', `→ ${o.length ? o.join(', ') : '(no change)'}`));
        this.stBody.append(c);
      }
    }
  }

  stepCard(s) {
    const d = this.doc, c = el(d, 'div', `ath-card ${s.verdict === 'holds' ? 'ok' : 'bad'}`);
    const top = el(d, 'div', 'ath-row');
    top.append(el(d, 'span', 'ath-n', `#${s.n}`), el(d, 'strong', null, s.designator),
      el(d, 'span', `asp-tag ${s.verdict === 'holds' ? 'ok' : 'hard'}`, s.verdict), el(d, 'span', 'akr-muted', `clock ${s.clock_h} h`));
    c.append(top);
    const attrs = Object.entries(s.attrs ?? {}).filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => `${k} = ${v}`).join(', ');
    if (attrs) c.append(el(d, 'div', 'ath-mono', attrs));
    const checks = el(d, 'div', 'ath-checks');
    const mark = (ok, text) => checks.append(el(d, 'span', `ath-check ${ok ? 'ok' : 'bad'}`, `${ok ? '✓' : '✗'} ${text}`));
    mark(s.pre_ok, 'precondition');
    mark(s.branches.length > 0, s.branches.length ? `branch: ${s.branches.join(' / ')}` : 'no branch');
    if (s.guard) mark(s.guard_ok, `guard selects ${s.guard}`);
    mark(s.frame_ok, 'frame');
    c.append(checks);
    c.append(el(d, 'div', 'ath-mono', `+ ${s.added.length ? s.added.join(', ') : '—'}`), el(d, 'div', 'ath-mono', `− ${s.removed.length ? s.removed.join(', ') : '—'}`));
    if (s.motion_failed) c.append(el(d, 'div', 'akr-msg', `the motion failed after the process step: ${s.detail}`));
    return c;
  }

  axiomCard(a) {
    const d = this.doc, c = el(d, 'div', 'ath-card');
    c.append(el(d, 'div', 'ath-title', `${a.name}${a.designator && a.designator !== a.name ? ` (${a.designator})` : ''}`));
    c.append(el(d, 'div', 'ath-mono', `pre: ${a.pre}`), el(d, 'div', 'ath-law', a.text));
    if (a.guard) c.append(el(d, 'div', 'akr-muted', `guard: ${a.guard}`));
    const br = el(d, 'details');
    br.append(el(d, 'summary', null, `${a.branches.length} branches`));
    for (const b of a.branches) br.append(el(d, 'div', 'ath-mono', `${b.name}: +{${b.add.join(', ')}} −{${b.rem.join(', ')}}`));
    c.append(br);
    return c;
  }
}
