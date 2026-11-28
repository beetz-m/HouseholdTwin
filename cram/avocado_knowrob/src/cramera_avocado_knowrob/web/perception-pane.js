/**
 * The Perception pane of the avocado lab (plugin avocado-knowrob): upload an image of an avocado (or take a test image)
 * and ask questions about it, in two ways (cram/avocado_perception.py):
 *   Image only        the image without task knowledge (photo-to-node estimator for a whole fruit, generic cut-face
 *                     analysis for halves); register priors fill in what cannot be seen
 *   Guided by the task  the chosen designator, the intentional structure (its goals and risks with their bounds) and
 *                     the causal structure (the belief, the state) decide what to perceive, where (the cavity the SDT
 *                     template predicts), what to expect (the twin's colours at the believed ripeness) and settle
 *                     ambiguities by context; colour evidence is combined with the belief as prior
 * Every answer carries OBSERVED / ESTIMATED / PRIOR and what it rests on. Values are set as text, never as markup.
 */

const NAME = 'avocado-knowrob';
const DESIGNATORS = [['detect', 'DetectingAvocado'], ['squeeze', 'SqueezeTest'], ['wait', 'Waiting'], ['cut', 'CutRoundSeed'],
  ['twist', 'TwistApart'], ['spoon', 'RemoveSeed']];

const el = (doc, tag, cls, text) => {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
};

export class PerceptionPane {
  constructor(document, context) {
    this.doc = document;
    this.api = context.api;
    this.image = null;
    this.result = null;
    const d = document;
    this.element = el(d, 'section', 'apc-pane');
    const head = el(d, 'div', 'asp-head');
    head.append(el(d, 'strong', null, 'Perception · what the image shows'));
    this.status = el(d, 'span', 'asp-status', 'no image yet');
    head.append(this.status);
    this.element.append(head);

    // the image: upload, drop or a test image
    const drop = el(d, 'label', 'apc-drop');
    const file = el(d, 'input'); file.type = 'file'; file.accept = 'image/*';
    drop.append(file, el(d, 'span', null, 'Upload or drop an image of an avocado'));
    file.addEventListener('change', () => file.files[0] && this.read(file.files[0]));
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('on'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('on'));
    drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('on'); if (e.dataTransfer.files[0]) this.read(e.dataTransfer.files[0]); });
    this.samples = el(d, 'div', 'apc-samples');
    this.element.append(drop, this.samples);

    // the mode
    const modes = el(d, 'div', 'apc-modes');
    this.mode = 'image';
    for (const [m, label] of [['image', 'Image only'], ['guided', 'Guided by designator, intention and causal structure']]) {
      const b = el(d, 'button', `apc-mode${m === this.mode ? ' on' : ''}`, label);
      b.type = 'button'; b.dataset.mode = m;
      b.addEventListener('click', () => { this.mode = m; for (const x of modes.querySelectorAll('.apc-mode')) x.classList.toggle('on', x.dataset.mode === m); this.desRow.hidden = m !== 'guided'; this.analyze(); });
      modes.append(b);
    }
    this.desRow = el(d, 'div', 'apc-des');
    this.desRow.hidden = true;
    this.des = el(d, 'select');
    for (const [v, t] of DESIGNATORS) { const o = el(d, 'option', null, t); o.value = v; this.des.append(o); }
    this.des.value = 'spoon';
    this.des.addEventListener('change', () => this.analyze());
    this.desRow.append(el(d, 'span', 'asp-k', 'designator'), this.des);
    this.element.append(modes, this.desRow);

    // the result
    this.figure = el(d, 'div', 'apc-figure');
    this.img = el(d, 'img'); this.img.alt = 'the analysed image';
    const tog = el(d, 'label', 'apc-overlay');
    this.showOverlay = el(d, 'input'); this.showOverlay.type = 'checkbox'; this.showOverlay.checked = true;
    this.showOverlay.addEventListener('change', () => this.paintImage());
    tog.append(this.showOverlay, d.createTextNode(' show what was found (fruit outline, predicted cavity, brown in the cavity)'));
    this.figure.append(this.img, tog);
    this.figure.hidden = true;
    this.out = el(d, 'div', 'apc-out');
    const ask = el(d, 'form', 'apc-ask');
    this.q = el(d, 'input'); this.q.placeholder = 'Ask about the image, e.g. “is the seed still in?”, “how firm is it?”';
    const go = el(d, 'button', 'akr-ask', 'Ask'); go.type = 'submit';
    ask.append(this.q, go);
    ask.addEventListener('submit', (e) => { e.preventDefault(); this.ask(); });
    this.free = el(d, 'div', 'apc-free');
    this.element.append(this.figure, ask, this.free, this.out);
    this.samplesP = this.loadSamples();
  }

  url(route) { return this.api.url(`/api/plugins/${NAME}/${route}`); }

  async configure({ mode, designator, sample }) {     // a research task's setting (tasks.json)
    if (designator) this.des.value = designator;
    if (mode) {
      this.mode = mode;
      for (const x of this.element.querySelectorAll('.apc-mode')) x.classList.toggle('on', x.dataset.mode === mode);
      this.desRow.hidden = mode !== 'guided';
    }
    if (sample !== undefined) {
      const s = await (this.samplesP ?? this.loadSamples());
      if (s && s[sample]) this.image = s[sample].image;
    }
    await this.analyze();
  }

  async loadSamples() {
    try {
      const s = await this.api.json(this.url('perception/samples'));
      this.sampleList = s;
      this.samples.append(el(this.doc, 'span', 'asp-k', 'test images'));
      for (const x of s) {
        const b = el(this.doc, 'button', 'apc-sample'); b.type = 'button'; b.title = x.label;
        const im = el(this.doc, 'img'); im.src = x.image; im.alt = x.label;
        b.append(im);
        b.addEventListener('click', () => { this.image = x.image; this.analyze(); });
        this.samples.append(b);
      }
    } catch (e) { /* no samples: upload only */ }
    return this.sampleList;
  }

  read(file) {
    const r = new FileReader();
    r.onload = () => { this.image = r.result; this.analyze(); };
    r.readAsDataURL(file);
  }

  async analyze() {
    if (!this.image) return;
    this.status.textContent = 'analysing…';
    this.free.replaceChildren();
    try {
      this.result = await this.api.postJson(this.url('perception/analyze'), { image: this.image, mode: this.mode, designator: this.mode === 'guided' ? this.des.value : null });
    } catch (e) { this.result = { error: e.message }; }
    this.render();
  }

  paintImage() {
    const r = this.result;
    this.img.src = this.showOverlay.checked && r?.overlay ? r.overlay : this.image;
  }

  render() {
    const d = this.doc, r = this.result ?? {};
    this.figure.hidden = !this.image;
    this.paintImage();
    this.out.replaceChildren();
    if (r.error) { this.status.textContent = 'failed'; this.out.append(el(d, 'p', 'akr-msg', r.error)); return; }
    this.status.textContent = `${r.mode === 'guided' ? 'guided' : 'image only'} · ${r.view === 'halves' ? 'halves, cut face up' : 'a whole fruit'}`;
    if (r.mode === 'guided') {
      this.out.append(el(d, 'h5', 'asp-sec', `What ${this.des.selectedOptions[0].textContent} needs to perceive, and why`));
      const t = el(d, 'table', 'adp-table');
      const h = el(d, 'tr'); ['cue', 'for', 'why', 'seen'].forEach((x) => h.append(el(d, 'th', null, x))); t.append(h);
      for (const p of r.plan) {
        const tr = el(d, 'tr');
        tr.append(el(d, 'td', null, p.cue), el(d, 'td', null, p.about ? `${p.about.replace(/^(goal|risk)_/, '$1: ').replace(/_/g, ' ')}${p.bound ? ` (${p.bound})` : ''}` : '—'),
          el(d, 'td', null, p.why), el(d, 'td', null, p.answer ?? ''));
        t.append(tr);
      }
      this.out.append(t);
      if (r.simplifications?.length) {
        this.out.append(el(d, 'h5', 'asp-sec', 'How the knowledge simplified perception'));
        const ul = el(d, 'ul', 'apc-list');
        for (const s of r.simplifications) ul.append(el(d, 'li', null, s));
        this.out.append(ul);
      }
    }
    this.out.append(el(d, 'h5', 'asp-sec', 'Questions about the image'));
    for (const a of r.answers ?? []) this.out.append(this.answerRow(a));
  }

  answerRow(a) {
    const d = this.doc, row = el(d, 'div', 'apc-answer');
    const q = el(d, 'div', 'apc-q');
    q.append(el(d, 'span', 'asp-name', a.question), el(d, 'span', `asp-tag ${a.status === 'OBSERVED' ? 'ok' : a.status === 'PRIOR' ? 'muted' : a.status === '-' ? 'muted' : 'hard'}`, a.status));
    row.append(q, el(d, 'div', null, a.answer));
    if (a.rests_on) row.append(el(d, 'div', 'asp-muted', `rests on: ${a.rests_on}`));
    return row;
  }

  async ask() {
    const text = this.q.value.trim();
    if (!text || !this.result?.id) return;
    let a;
    try {
      a = await this.api.postJson(this.url('perception/ask'), { id: this.result.id, mode: this.result.mode, designator: this.result.designator, question: text });
    } catch (e) { a = { question: text, answer: e.message, status: '-' }; }
    this.free.prepend(this.answerRow(a));
    this.q.value = '';
  }
}
