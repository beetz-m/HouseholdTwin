"""
The avocado lab's hub: the top-level page (published as a private Artifact) that opens CRAMERA configured for one
research task at a time. Generated from the plugin's tasks.json, the same file the plugin reads for ?task=<id>, so the
hub's links and the configurations agree. Writes hub/build/avocado_lab_hub.html (edit this script or tasks.json).

    python3 cram/avocado_knowrob/hub/build_hub.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent / "src/cramera_avocado_knowrob/web/tasks.json"
OUT = HERE / "build/avocado_lab_hub.html"

EXTRA = [  # entries that are not CRAMERA tasks
    {"id": "explorer", "group": "Review", "title": "Avocado explorer: anatomy and KnowRob", "kind": "explorer",
     "question": "The fruit's parts in 3D (whole, quarter cut, twisted apart), explained in chapters whose every fact is "
                 "a KnowRob answer.", "source": "explorer"},
    {"id": "motion", "group": "Ground", "title": "Motions, predictions and feedback", "kind": "planned",
     "question": "How each motion is predicted to change the avocado, which constraints enforce or prevent which "
                 "effects, and how feedback loops regulate cutting, twisting, squeezing and spooning.",
     "source": "live", "planned": "in preparation: real feedback loops in the process model, a timeline strip under "
                                  "the 3D view"},
]
GROUPS = [("Act", "The robot works on the fruit"), ("Understand", "Why it acts as it does"),
          ("Ground", "What the knowledge rests on: axioms, sources, physics"), ("Perceive", "What it sees"), ("Review", "Look back and explore")]
TAB_NAME = {"knowrob": "KnowRob", "intention": "Intention", "realization": "Realization", "causal": "Causal",
            "perception": "Avocado perception", "theory": "Theory", "sources": "Sources", "physics": "Physics"}

PAGE = r"""<title>Avocado Lab Hub</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Source+Sans+3:wght@400;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
/* layout: a working launcher - one column of task groups beside a narrow setup rail; cards are the only boxed objects */
:root {
  --bg: #f3f5ee; --surface: #ffffff; --ink: #1d2418; --muted: #5d6656; --line: #d9dfd0;
  --skin: #2f4a22; --flesh: #a9c24a; --seed: #7a4a26; --accent: #3d6b2a; --planned: #8a7a3c;
  --display: "Bricolage Grotesque", "Segoe UI", system-ui, sans-serif;
  --body: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #141a12; --surface: #1c2419; --ink: #e8eedf; --muted: #a2ad97; --line: #313d2b;
  --skin: #9cc27a; --flesh: #c3d86a; --seed: #c48a5c; --accent: #a9d57c; --planned: #d3c27a; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #141a12; --surface: #1c2419; --ink: #e8eedf; --muted: #a2ad97; --line: #313d2b;
  --skin: #9cc27a; --flesh: #c3d86a; --seed: #c48a5c; --accent: #a9d57c; --planned: #d3c27a; color-scheme: dark }
body { background: var(--bg); color: var(--ink); font: 16px/1.5 var(--body); }
.wrap { max-width: 1120px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 28px 56px; display: grid; gap: 28px; }
header { display: grid; gap: 6px; }
.mark { display: flex; gap: 12px; align-items: center; }
.fruit { width: 34px; height: 44px; flex: none; }
h1 { font: 700 clamp(28px, 4vw, 40px)/1.1 var(--display); margin: 0; letter-spacing: -.01em; text-wrap: balance; }
.lede { margin: 0; color: var(--muted); max-width: 68ch; }
.grid { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 28px; align-items: start; }
@media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
.groups { display: grid; gap: 26px; min-width: 0; }
.group h2 { font: 600 13px/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--accent); margin: 0 0 4px; }
.group p.sub { margin: 0 0 10px; color: var(--muted); font-size: 14.5px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 15px 13px;
  display: grid; grid-template-rows: auto 1fr auto; gap: 8px; min-width: 0; }
.card h3 { font: 600 17px/1.25 var(--display); margin: 0; text-wrap: balance; }
.card p { margin: 0; font-size: 14.5px; color: var(--muted); }
.meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font: 12px/1.4 var(--mono); color: var(--muted); }
.chip { border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px; }
.chip.live { border-color: var(--accent); color: var(--accent); }
.chip.rec { border-color: var(--seed); color: var(--seed); }
.chip.plan { border-color: var(--planned); color: var(--planned); }
.open { justify-self: start; display: inline-flex; gap: 6px; align-items: center; font: 600 14px var(--body);
  color: var(--surface); background: var(--accent); border-radius: 7px; padding: 6px 12px; text-decoration: none; }
.open:hover { filter: brightness(1.08); }
.open:focus-visible, button:focus-visible, input:focus-visible { outline: 2px solid var(--flesh); outline-offset: 2px; }
.card.planned { border-style: dashed; }
.card.planned .open { display: none; }
aside { display: grid; gap: 16px; position: sticky; top: calc(env(safe-area-inset-top, 0px) + 16px); }
aside section { display: grid; gap: 8px; }
aside h2 { font: 600 13px/1.2 var(--mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 0; }
label.port { display: grid; grid-template-columns: 1fr 96px; gap: 8px; align-items: center; font-size: 14px; }
input { font: 14px var(--mono); color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 5px 7px; min-width: 0; }
pre { margin: 0; font: 12.5px/1.5 var(--mono); background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
  padding: 9px 10px; overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.cmd { display: grid; gap: 6px; }
button.copy { justify-self: start; font: 600 13px var(--body); color: var(--ink); background: transparent; border: 1px solid var(--line);
  border-radius: 6px; padding: 3px 10px; cursor: pointer; }
.note { font-size: 13.5px; color: var(--muted); margin: 0; }
a { color: var(--accent); }
footer { color: var(--muted); font-size: 13.5px; max-width: 75ch; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>

<div class="wrap">
  <header>
    <div class="mark">
      <svg class="fruit" viewBox="0 0 34 44" aria-hidden="true">
        <path d="M17 2c-6 0-8 9-11 16S2 40 17 42s14-14 11-21S23 2 17 2z" fill="var(--skin)"/>
        <path d="M17 9c-4 0-6 8-8 13s-2 15 8 16 10-10 8-15-4-14-8-14z" fill="var(--flesh)"/>
        <ellipse cx="17" cy="28" rx="6" ry="7.5" fill="var(--seed)"/>
      </svg>
      <h1>Avocado Lab Hub</h1>
    </div>
    <p class="lede">Each card opens CRAMERA on this computer, configured for one research question about a PR2 preparing a
      Hass avocado: the right scene or live run, the right pane, and the question already asked.
      Start the lab first (right); the page itself cannot see whether it runs.</p>
  </header>
  <div class="grid">
    <div class="groups" id="groups"></div>
    <aside>
      <section>
        <h2>On this computer</h2>
        <label class="port">Viewer (CRAMERA) <input id="p-viewer" inputmode="numeric" value="8714"></label>
        <label class="port">Live run <input id="p-live" inputmode="numeric" value="8772"></label>
        <label class="port">Lab page <input id="p-panel" inputmode="numeric" value="8773"></label>
        <label class="port">Avocado explorer <input id="p-explorer" inputmode="numeric" value="8774"></label>
        <p class="note">The links use these ports. Change them if you started the lab with other ports.</p>
      </section>
      <section class="cmd">
        <h2>Start the lab</h2>
        <pre id="c-lab">cd ~/Documents/HouseholdTwin
nohup cram/avocado_lab.sh &gt; /tmp/avocado_lab.log 2&gt;&amp;1 &amp;</pre>
        <button class="copy" data-for="c-lab" type="button">Copy</button>
        <p class="note">About 30 s until the log says “avocado lab: open”. Live tasks need it; recordings need only the viewer it starts.</p>
      </section>
      <section class="cmd">
        <h2>Start the explorer</h2>
        <pre id="c-exp">cd ~/Documents/HouseholdTwin
avocado_explorer/run.sh</pre>
        <button class="copy" data-for="c-exp" type="button">Copy</button>
      </section>
      <section>
        <h2>The lab page</h2>
        <p class="note"><a id="l-panel" href="http://127.0.0.1:8773/">Commands, missions and the robot's answers</a></p>
      </section>
    </aside>
  </div>
  <footer>Simulation: a kinematic PR2 in the IAI apartment kitchen; forces, torques and outcomes come from the avocado
    process model on a hidden true fruit, many parameters ILLUSTRATIVE. Knowledge: the avocado OWL module reasoned by
    krrood, KnowRob queries in the euROBIN entity syntax. Code: beetz-m/HouseholdTwin (private).</footer>
</div>

<script type="application/json" id="tasks">__TASKS__</script>
<script>
(() => {
  const data = JSON.parse(document.getElementById('tasks').textContent);
  const ports = { viewer: 'p-viewer', live: 'p-live', panel: 'p-panel', explorer: 'p-explorer' };
  const get = (k) => (document.getElementById(ports[k]).value || '').replace(/[^0-9]/g, '');
  try { const saved = JSON.parse(localStorage.getItem('avocado-hub-ports') || '{}'); for (const [k, id] of Object.entries(ports)) if (saved[k]) document.getElementById(id).value = saved[k]; } catch (e) {}
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
  function href(t) {
    const host = 'http://127.0.0.1:';
    if (t.source === 'explorer') return host + get('explorer') + '/';
    const where = t.source === 'recording' ? 'scene=' + encodeURIComponent(t.scene) : 'live=' + encodeURIComponent(host + get('live'));
    return host + get('viewer') + '/?' + where + '&task=' + encodeURIComponent(t.id);
  }
  function render() {
    const host = document.getElementById('groups'); host.replaceChildren();
    for (const [g, sub] of data.groups) {
      const items = data.tasks.filter((t) => t.group === g);
      if (!items.length) continue;
      const sec = el('section', 'group');
      sec.append(el('h2', null, g), el('p', 'sub', sub));
      const cards = el('div', 'cards');
      for (const t of items) {
        const c = el('article', 'card' + (t.kind === 'planned' ? ' planned' : ''));
        c.append(el('h3', null, t.title), el('p', null, t.question));
        const meta = el('div', 'meta');
        if (t.kind === 'planned') meta.append(el('span', 'chip plan', 'planned'), el('span', null, t.planned));
        else if (t.source === 'explorer') meta.append(el('span', 'chip', 'standalone page'));
        else {
          meta.append(el('span', 'chip ' + (t.source === 'live' ? 'live' : 'rec'), t.source === 'live' ? 'live run' : 'recording: ' + t.scene));
          if (t.tab) meta.append(el('span', null, 'opens ' + (data.tabs[t.tab] || t.tab)));
        }
        const a = el('a', 'open', 'Open');
        a.href = href(t); a.target = '_blank'; a.rel = 'noopener';
        c.append(meta, a);
        cards.append(c);
      }
      sec.append(cards); host.append(sec);
    }
    document.getElementById('l-panel').href = 'http://127.0.0.1:' + get('panel') + '/';
  }
  for (const id of Object.values(ports)) document.getElementById(id).addEventListener('input', () => {
    try { localStorage.setItem('avocado-hub-ports', JSON.stringify(Object.fromEntries(Object.keys(ports).map((k) => [k, get(k)])))); } catch (e) {}
    render();
  });
  for (const b of document.querySelectorAll('button.copy')) b.addEventListener('click', () => {
    const t = document.getElementById(b.dataset.for).textContent;
    const done = () => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
    try { navigator.clipboard.writeText(t).then(done, () => sel(b.dataset.for)); } catch (e) { sel(b.dataset.for); }
  });
  function sel(id) { const r = document.createRange(); r.selectNodeContents(document.getElementById(id)); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }
  render();
})();
</script>
"""


def main():
    tasks = json.loads(TASKS.read_text())["tasks"] + EXTRA
    data = dict(tasks=tasks, groups=GROUPS, tabs=TAB_NAME)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(PAGE.replace("__TASKS__", json.dumps(data).replace("<", "\\u003c")))
    print(OUT, len(tasks), "tasks")


if __name__ == "__main__":
    main()
