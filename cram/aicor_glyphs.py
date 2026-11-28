"""The manipmap graphical language as SVG, VENDORED from ~/ResearchSpace/studios/ManipulationVRB/glyphs.py
(copied 2026-11-28; edit it there and copy it over). The avocado AICOR view (avocado_aicor.py) draws with it.

The map's graphical language as SVG for the web (mirror of the manipmap TikZ library).

Kinds: statement, assertion, evidence, counterexample, executive, model, scope frame (closed / open).
Statuses (line style, never colour alone): conjecture dashed, undecided dotted, corroborated filled,
proven double border, refuted red with a corner cross, untested assertion dashed.
Relations: proven from, rests on, supports, refutes, specializes, composes, uses model, solves, guards.
Colours come from CSS custom properties, so every diagram follows the page theme.
"""
from html import escape as E

STATUS_STYLE = {
    "conjecture": 'fill="none" stroke="var(--g-line)" stroke-width="1.4" stroke-dasharray="6 4"',
    "undecided": 'fill="none" stroke="var(--g-line)" stroke-width="1.4" stroke-dasharray="1.5 3.5"',
    "corroborated": 'fill="var(--good-s)" stroke="var(--good)" stroke-width="1.8"',
    "proven": 'fill="var(--good-s)" stroke="var(--good)" stroke-width="1.4"',
    "refuted": 'fill="none" stroke="var(--crit)" stroke-width="1.8"',
    "plain": 'fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3"',
}


def defs(uid):
    return (f'<defs>'
            f'<marker id="{uid}-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--g-line)"/></marker>'
            f'<marker id="{uid}-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--ink)"/></marker>'
            f'<marker id="{uid}-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--crit)"/></marker>'
            f'<marker id="{uid}-t" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="10" markerHeight="10" orient="auto"><path d="M1 1L11 6L1 11z" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.2"/></marker>'
            f'<marker id="{uid}-b" viewBox="0 0 4 12" refX="2" refY="6" markerWidth="4" markerHeight="12" orient="auto"><path d="M2 0V12" stroke="var(--ink)" stroke-width="2.4"/></marker>'
            f'</defs>')


def svg(uid, w, h, body, label):
    return (f'<svg class="gl" viewBox="0 0 {w} {h}" role="img" aria-label="{E(label)}" '
            f'xmlns="http://www.w3.org/2000/svg">{defs(uid)}{body}</svg>')


def text(x, y, s, cls="t", size=13, anchor="start", weight=None, mono=False):
    w = f' font-weight="{weight}"' if weight else ""
    f = ' font-family="var(--fm)"' if mono else ""
    return f'<text class="{cls}" x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"{w}{f}>{E(s)}</text>'


def lines(x, y, rows, size=12.5, gap=16, cls="t", first_bold=False, anchor="start"):
    out = []
    for k, r in enumerate(rows):
        out.append(text(x, y + k * gap, r, cls, size, anchor, 700 if (first_bold and k == 0) else None))
    return "".join(out)


def statement(x, y, w, h, status="plain", rows=(), size=12.5):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" {STATUS_STYLE[status]}/>']
    if status == "proven":
        out.append(f'<rect x="{x+4}" y="{y+4}" width="{w-8}" height="{h-8}" rx="1" fill="none" stroke="var(--good)" stroke-width="1.2"/>')
    if status == "refuted":
        cx, cy = x + w - 10, y + 10
        out.append(f'<path d="M{cx-4} {cy-4}l8 8M{cx+4} {cy-4}l-8 8" stroke="var(--crit)" stroke-width="1.8"/>')
    if rows:
        out.append(lines(x + 12, y + 20, rows, size, first_bold=True))
    return "".join(out)


def assertion(x, y, w, h, label, untested=True, size=12):
    d = ' stroke-dasharray="6 4"' if untested else ""
    pts = f"{x+10},{y} {x+w},{y} {x+w-10},{y+h} {x},{y+h}"
    return (f'<polygon points="{pts}" fill="none" stroke="var(--g-line)" stroke-width="1.4"{d}/>'
            + text(x + w / 2, y + h / 2 + 4, label, "t", size, "middle"))


def evidence(x, y, w, h, label, size=12):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3"/>'
            + text(x + w / 2, y + h / 2 + 4, label, "t", size, "middle"))


def counterexample(cx, cy, r=11):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="var(--paper)" stroke="var(--crit)" stroke-width="1.8"/>'
            f'<path d="M{cx-4.5} {cy-4.5}l9 9M{cx+4.5} {cy-4.5}l-9 9" stroke="var(--crit)" stroke-width="1.8"/>')


def executive(x, y, w, h, rows=(), size=12.5, center=True):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="var(--paper)" stroke="var(--ink)" stroke-width="2.4"/>']
    if rows:
        if center:
            out.append(lines(x + w / 2, y + h / 2 - (len(rows) - 1) * 8 + 4, rows, size, first_bold=True, anchor="middle"))
        else:
            out.append(lines(x + 12, y + 20, rows, size, first_bold=True))
    return "".join(out)


def model(x, y, w, h, rows=(), size=12):
    return (f'<path d="M{x} {y+h}V{y}H{x+34}l7 7H{x+w}V{y+h}Z" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3"/>'
            + (lines(x + 12, y + 24, rows, size, first_bold=True) if rows else ""))


def scope(x, y, w, h, open_right=False, tick=10, width=2):
    left = f'M{x+tick} {y}H{x}V{y+h}H{x+tick}'
    right = (f'M{x+w+tick} {y}H{x+w}V{y+h}H{x+w+tick}' if open_right else f'M{x+w-tick} {y}H{x+w}V{y+h}H{x+w-tick}')
    return f'<path d="{left}{right}" fill="none" stroke="var(--ink)" stroke-width="{width}"/>'


def bowtie(cx, cy, s=7):
    return (f'<path d="M{cx-s} {cy-s*.85}L{cx} {cy}L{cx-s} {cy+s*.85}Z M{cx+s} {cy-s*.85}L{cx} {cy}L{cx+s} {cy+s*.85}Z" '
            f'fill="var(--g-line)"/>')


REL = {
    "proven": ('stroke="var(--ink)" stroke-width="1.4"', "k"),
    "rests": ('stroke="var(--g-line)" stroke-width="1"', None),
    "supports": ('stroke="var(--g-line)" stroke-width="1.4"', "a"),
    "refutes": ('stroke="var(--crit)" stroke-width="1.8"', "r"),
    "specializes": ('stroke="var(--g-line)" stroke-width="1.4"', "t"),
    "composes": ('stroke="var(--g-line)" stroke-width="1.4"', "a"),
    "uses": ('stroke="var(--g-line)" stroke-width="1.4" stroke-dasharray="4 3"', "a"),
    "solves": ('stroke="var(--ink)" stroke-width="3"', "k"),
    "guards": ('stroke="var(--g-line)" stroke-width="1.4"', "b"),
    "tree": ('stroke="var(--g-line)" stroke-width="1.3"', "a"),
    "line": ('stroke="var(--g-line)" stroke-width="1.3"', None),
}


def rel(uid, d, kind="supports"):
    style, m = REL[kind]
    mk = f' marker-end="url(#{uid}-{m})"' if m else ""
    out = f'<path d="{d}" fill="none" {style}{mk}/>'
    if kind == "composes":
        # diamond at the middle is drawn by the caller with diamond()
        pass
    return out


def diamond(cx, cy, s=5):
    return f'<path d="M{cx-s} {cy}L{cx} {cy-s*.7}L{cx+s} {cy}L{cx} {cy+s*.7}Z" fill="var(--g-line)"/>'


# ---------------------------------------------------------------- problem lanes
def achieve(x, y, length):
    return (f'<path d="M{x} {y}H{x+length-6}" stroke="var(--rule)" stroke-width="1.4"/>'
            f'<path d="M{x+length} {y-6}l6 6l-6 6l-6 -6z" fill="var(--accent)"/>')


def maintain(x, y, length):
    return f'<rect x="{x}" y="{y-5}" width="{length}" height="10" rx="2" fill="var(--tint)" stroke="var(--g-line)" stroke-width="1.3"/>'


def prevent(x, y, length):
    return (f'<rect x="{x}" y="{y-5}" width="{length}" height="10" rx="2" fill="var(--crit-s)" stroke="var(--crit)" '
            f'stroke-width="1.4" stroke-dasharray="5 3"/>')


def kpi(uid, x, y, length):
    return (f'<path d="M{x+2} {y}H{x+length-2}" stroke="var(--g-line)" stroke-width="1.4" '
            f'marker-start="url(#{uid}-a)" marker-end="url(#{uid}-a)"/>')


# ---------------------------------------------------------------- choice points and trees
def decision(cx, cy, hw, label, size=13):
    return (f'<polygon points="{cx-hw},{cy} {cx},{cy-28} {cx+hw},{cy} {cx},{cy+28}" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>'
            + text(cx, cy + 4, label, "t", size, "middle", 700))


def condition(cx, cy, r=10):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>'


def choice(cx, cy, s=10):
    return f'<rect x="{cx-s}" y="{cy-s}" width="{2*s}" height="{2*s}" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.7"/>'


def leaf(x, y, w, h, rows, kind="plain", size=12.5, accent=False):
    if kind == "theory":
        st = 'fill="var(--tint)" stroke="var(--g-line)" stroke-width="1.3"'
    elif kind == "none":
        st = 'fill="var(--paper)" stroke="var(--rule)" stroke-width="1.3"'
    elif kind == "conjecture":
        st = 'fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3" stroke-dasharray="6 4"'
    else:
        st = 'fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3"'
    if accent:
        st = 'fill="var(--paper)" stroke="var(--accent)" stroke-width="2.2"'
    cls = "q" if kind == "none" else "t"
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" {st}/>' + lines(x + 14, y + 22, rows, size, cls=cls, first_bold=True)
