/**
 * The Scenario pane of the avocado lab (plugin avocado-knowrob): the report's ten-scene breakfast scenario as the
 * recording ran it (cram/avocado_vignette_run.py -> scene.json 'vignette'). Per scene: its verdict (SHOWN: driven by
 * the twin's models; PARTLY: runs with a named simplification; NOT / NOT REACHED), what the robot and the person
 * said, what the twin computed (facts), and a button that moves the playback to the scene's first frame.
 * Values are set as text, never as markup.
 */

const NAME = 'avocado-knowrob';

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
};

export function seekFraction(document, f) {
  for (const x of document.querySelectorAll('input[type=range]')) {
    const lo = Number(x.min || 0), hi = Number(x.max || 0);
    if (!(hi > lo)) continue;
    x.value = String(lo + (hi - lo) * Math.min(1, Math.max(0, f)));
    x.dispatchEvent(new Event('input', { bubbles: true }));
    x.dispatchEvent(new Event('change', { bubbles: true }));
  }
}

// competency questions per scene, answered by KnowRob over the knowledge base (the scenario's A-box: live_kb.py)
export function sceneQuestions(id) {
  const i = Number(id.slice(1));
  const q = [['What did the robot and the person say?',
    `entity(S, [a, 'ScenarioScene', ['sceneIndex', ${i}], ['hasUtterance', U]]), entity(U, [['speaker', W], ['utteranceText', X]])`]];
  if (i === 3) q.push(['Which route, and with which predicted outcomes?',
    "entity(R, [a, 'RouteDecision', ['routeChosen', X], ['pTornHalving', TH], ['pStuckHalving', SH], ['pTornQuartering', TQ], ['pStuckQuartering', SQ]])"]);
  if (i === 4 || i === 10) q.push(['Which commitments does the robot hold?',
    "entity(C, [a, 'Commitment', ['commitmentAction', A], ['commitmentReason', W], ['stageLow', L], ['stageHigh', H]])"]);
  if (i === 4) q.push(['Which fruits has it handled?', "entity(E, [a, 'ExperienceRecord', ['handledStage', S], ['handledOutcome', O]])"]);
  return q;
}

export class ScenarioPane {
  constructor(document, context) {
    this.doc = document;
    this.api = context.api;
    this.scene = null;
    this.data = null;
    this.ask = null;                              // set by index.js: (query) -> the KnowRob pane answers it
    const d = document;
    this.element = el(d, 'section', 'asc-pane');
    const head = el(d, 'div', 'asp-head');
    head.append(el(d, 'strong', null, 'Scenario · breakfast in ten scenes'));
    this.status = el(d, 'span', 'asp-status', 'open a scenario recording');
    head.append(this.status);
    this.element.append(head, el(d, 'p', 'akr-note', 'The report\'s scenario as this run played it. SHOWN: the behaviour '
      + 'runs and is driven by the twin\'s models. PARTLY: it runs, with the simplification named. NOT: missing. '
      + 'Every number comes from the simulation; the laws for quartering, slicing and peeling are ILLUSTRATIVE.'));
    this.list = el(d, 'div', 'asc-list');
    this.element.append(this.list);
  }

  async setScene(name) {
    this.scene = name;
    if (!name) { this.status.textContent = 'no recording'; this.list.replaceChildren(); return; }
    let d;
    try { d = await this.api.json(this.api.url(`/api/plugins/${NAME}/vignette?scene=${encodeURIComponent(name)}`)); } catch (e) { d = { error: e.message }; }
    this.data = d;
    this.render();
  }

  go(id) {
    const s = this.data?.vignette?.find((x) => x.id === id);
    if (!s || !(s.frames > 1)) return;
    seekFraction(this.doc, s.f0 / (s.frames - 1));
    for (const c of this.list.children) {
      c.classList.toggle('asc-current', c.dataset.id === id);
      if (c.dataset.id === id) c.scrollIntoView({ block: 'nearest' });
    }
  }

  render() {
    const d = this.doc, D = this.data;
    this.list.replaceChildren();
    if (!D || D.error) { this.status.textContent = D?.error ?? 'no data'; return; }
    const v = D.vignette;
    const shown = v.filter((s) => s.verdict === 'SHOWN').length, partly = v.filter((s) => s.verdict === 'PARTLY').length;
    this.status.textContent = `${D.robot} · ${shown} shown, ${partly} partly, ${v.length - shown - partly} not`;
    for (const s of v) {
      const card = el(d, 'article', 'asc-scene');
      card.dataset.id = s.id;
      const top = el(d, 'div', 'asc-top');
      top.append(el(d, 'span', `asc-verdict asc-${s.verdict.split(' ')[0].toLowerCase()}`, s.verdict),
        el(d, 'strong', null, `${s.id.replace('S', 'Scene ')}. ${s.title}`));
      if (s.frames > 1 && s.verdict !== 'NOT REACHED') {
        const b = el(d, 'button', 'asc-go', 'Go');
        b.type = 'button';
        b.title = 'move the playback to this scene';
        b.addEventListener('click', () => this.go(s.id));
        top.append(b);
      }
      card.append(top);
      for (const l of s.lines || []) {
        const p = el(d, 'p', `asc-line asc-${l.who}`);
        p.append(el(d, 'span', 'asc-who', l.who === 'robot' ? 'Robot' : 'Person'), el(d, 'span', null, l.text));
        card.append(p);
      }
      if (s.note) card.append(el(d, 'p', 'asc-note', s.note));
      if (this.ask && s.verdict !== 'NOT REACHED') {
        const qs = el(d, 'div', 'asc-qs');
        for (const [label, q] of sceneQuestions(s.id)) {
          const b = el(d, 'button', 'asc-ask', `Ask KnowRob: ${label}`);
          b.type = 'button';
          b.addEventListener('click', () => this.ask(q));
          qs.append(b);
        }
        card.append(qs);
      }
      if (s.facts?.length) {
        const det = el(d, 'details', 'asc-facts');
        det.append(el(d, 'summary', null, `what the twin computed (${s.facts.length})`));
        const ul = el(d, 'ul');
        for (const f of s.facts) ul.append(el(d, 'li', 'mono', f));
        det.append(ul);
        card.append(det);
      }
      this.list.append(card);
    }
  }
}
