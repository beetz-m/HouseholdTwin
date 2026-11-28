# vendored from ~/WORK/cramera-wind-transport/knowledge_ui/kql.py (WindVRB knowledge UI; same author), unchanged except this
# line: the parser and canonical printer of the KnowRob-3 entity query language (format_source). Only format_source is
# used here; the answers come from krrood (avokb.py).
"""The euROBIN entity-oriented query language (D6.2 3.3.1, as extended in our studio eql.pl): parser, translator and answer-substitution
solver. No eval: the source is tokenised and parsed here; only the grammar below is accepted.

    query   ::= conj { ';' conj }
    conj    ::= goal { ',' goal }
    goal    ::= '(' query ')' | entity(E, Desc) | triple(S, P, O) | instance_of(E, T) | related(E, P, V)
              | count(query, N) | term OP term                 OP in = \\= < =< > >=
    Desc    ::= '[' an|a ',' kind { ',' pair } ']'  (or a bare list of pairs, as eql.pl tolerates)
    pair    ::= '[' type ',' T ']' | '[' prop ',' value ']' | '[' prop ',' Desc ']'

The translation to the relational goal follows eql.pl exactly (eql_goal/desc_goal/pair_goal); the solver evaluates that relational goal,
which is what the page shows beneath the query. Answers are answer substitutions (EQ1-EQ10); see CONSTRUCTS for each construct's origin.
"""
from __future__ import annotations
import copy, re, time
from dataclasses import dataclass

CMP = {"=": lambda a, b: a == b, "\\=": lambda a, b: a != b, "<": lambda a, b: a < b, "=<": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
TOKEN = re.compile(r"""\s*(?:(?P<qat>'(?:[^'\\]|\\.)*')|(?P<num>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(?P<var>[A-Z_][A-Za-z0-9_]*)|(?P<at>[a-z][A-Za-z0-9_]*)|(?P<op>\\=|=<|>=|=|<|>)|(?P<p>[(),\[\];.]))""")
MAX_SOURCE = 4000

SUGARS_TXT = ["sugar 1: default namespace ('KLT' means 'wt:KLT')", "sugar 2: [an, 'KLT', ...] for [an, object, [type, 'KLT'], ...]", "sugar 3: spaced form [an object [type 'Cup']]", "sugar 4: the (referential, exactly one answer)"]
CONSTRUCTS = [
    ("entity(E, [an, object|action, ...])", "D6.2 3.3.1, 4.2"), ("[type, T]", "D6.2 3.3.1; eql.pl instance_of/2 (subsumption-aware)"), ("[attr, Value], [rel, Value]", "D6.2 3.3.1; eql.pl related/3"),
    ("[rel, [an, object, ...]] (nesting, fresh entity)", "D6.2 3.3.1; EQ2; eql.pl desc_goal/3"), ("Uppercase = unbound variable, atoms/'quoted' = constants", "D6.2 3.3.1, 3.3.3; EQ3"), (", conjunction, join on shared variables", "D6.2 3.3.3; EQ4"),
    ("; disjunction, union", "D6.2 3.3.3; EQ5"), ("triple(S, P, O)", "D6.2 3.3.2; eql.pl triple -> related/3"), ("instance_of(E, T), related(E, P, V) as plain goals", "eql.pl (plain relational goals pass through), studio/README.md"),
    ("Ground query as truth value", "EQ6"), ("[an, action, ...]", "D6.2 4.2; JAIR 05_compilation (object, Arm etc.)"), ("X = Y", "JAIR 05_compilation.tex (Arm = left)"), ("[object, Obj] on actions", "JAIR 05_compilation.tex (object role)"),
    ("Top-level ontology relation P(S, O), e.g. holdsArticle(Lane, Article)", "eql.pl eql_goal(Other, Other): plain goals pass through; the name-as-predicate form with the wt: property is proposed"),
    ("triple(S, P, O) and related(S, P, O) as equivalent goals", "D6.2 3.3.2; eql.pl"), ("instance_of(X, 'wt:KLT') top-level", "eql.pl (plain relational goal)"),
    (SUGARS_TXT[0], "our extension, accepted by the user 2026-11-09; desugars to the full type constant (type position only, and instance_of)"), (SUGARS_TXT[1], "our extension, accepted by the user 2026-11-09; rule: after the determiner a lowercase word is D6.2's kind (object, action, ...), anything else is a class"), (SUGARS_TXT[2], "our extension, accepted by the user 2026-11-09; the form of the EQ1 axioms file, accepted as an alternative"), (SUGARS_TXT[3], "our extension, accepted by the user 2026-11-09; ccram referential determiner (decisions D1-D3 in the conceptual-cram skill), not in D6.2/JAIR; reports the count when not exactly one"),
    ("Query printed canonically (one nesting level per indentation step)", "proposed: this interface"),
    ("not(Goal) negation, safe queries", "proposed: closed structure of SEMANTICS.md; EQ10 lists it as non-monotone"),
    ("subclass_of(X, Y), T-box question", "proposed: answered on the full ontology, labelled"),
    ("Computed predicates at top level: reachableBy(X, R), withinPayload(X, R), heldNow(X)", "proposed: this interface"),
    ("Plan state = choice of G", "EQ8 (context-sensitive querying is the choice of G)"), ("UNKNOWN for no match in the open world", "embodied-query-language.md (Unknown); EQ9 gives the empty answer set"),
    ("NOT REPRESENTED when a term is absent from the ontology", "proposed: this interface"), ("Comparison goals such as Stock =< Point, also < > >= \\=", "proposed: Prolog-based semantics of D6.2 3.3.3, not listed there"), ("count(Query, N) aggregation", "proposed: D6.2 3.1 names aggregation as a goal, gives no syntax"),
    ("twin:Node, twin:Action, twin:Motion types", "proposed: this interface, entities of the SDT and plan"), ("twin attributes kind, category, x, y, z, size, denotes, label, status, agent, holder, location, partOf", "proposed: this interface"),
    ("[tag, Var, Expr] in a description or value; tag(Var, Desc) at top level", "our extension, accepted by the user 2026-11-09; modelled on ccram (:tag NAME ...), ConceptualCRAM/ccram/lang.py; no tag form found in eql.pl, EQ axioms, JAIR, cram or kb (searched 2026-11-09)"),
    ("computed relations reachableBy, withinPayloadOf, distanceToMmUr20, inLane, held", "proposed: procedural attachments (KnowRob 3 3.1, not D6.2)"),
    ("Three-valued (Kleene) propagation of unknown through ',', ';', not and count", "accepted by the user 2026-11-11 (decision 6); this interface, BL-12; SEMANTICS.md, Three-valued evaluation"),
    ("Property names: 'ns:local' is exactly that property; a bare name is wt: if declared there, else an interface attribute, else the one namespace that declares it; ambiguous is REJECTED", "our extension of sugar 1 (default namespace) to property names, BL-12, 2026-11-11; SEMANTICS.md, Property names"),
    ("Declared closure per (class, property, scope), shown with its source; fill-rate closure otherwise", "accepted by the user 2026-11-11 (decision 5); declared_closure.pl; SEMANTICS.md, Declared closure"),
    ("'the' with no referent: NO, or UNKNOWN under open closure; NOT_UNIQUE only for two or more", "this interface, 2026-11-11 (engine defect fixed); SEMANTICS.md, Accepted extensions"),
    ("Situated fluents: onCarrier from recorded poses; stock and hasState stay pre-run, labelled", "proposed: this interface, BL-8; SEMANTICS.md, Situated fluents"),
]
TAG_ROW = "[tag, Var, Expr] in a description or value; tag(Var, Desc) at top level"
PROPOSED = {"cmp": "Comparison goals such as Stock =< Point, also < > >= \\=", "count": "count(Query, N) aggregation", "twin": "twin:Node, twin:Action, twin:Motion types", "absent": "NOT REPRESENTED when a term is absent from the ontology"}
KLEENE_ROW = "Three-valued (Kleene) propagation of unknown through ',', ';', not and count"
NAMES_ROW = "Property names: 'ns:local' is exactly that property; a bare name is wt: if declared there, else an interface attribute, else the one namespace that declares it; ambiguous is REJECTED"
DECLARED_ROW = "Declared closure per (class, property, scope), shown with its source; fill-rate closure otherwise"


class Rejected(Exception):
    pass


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Const:
    value: object


@dataclass(frozen=True)
class Comp:
    name: str
    args: tuple


class Parser:
    def __init__(self, src):
        self.toks, i = [], 0
        while i < len(src):
            if src[i:].strip() == "": break
            m = TOKEN.match(src, i)
            if not m: raise Rejected(f"cannot read the query near {src[i:i+20]!r}")
            self.toks.append((m.lastgroup, m.group(m.lastgroup))); i = m.end()
        self.p = 0; self.spaced = False

    def peek(self):
        return self.toks[self.p] if self.p < len(self.toks) else (None, None)

    def take(self, kind, val=None):
        k, v = self.peek()
        if k == kind and (val is None or v == val):
            self.p += 1; return v
        return None

    def expect(self, val):
        if self.take("p", val) is None: raise Rejected(f"expected {val!r}, found {self.peek()[1]!r}")

    def term(self):
        if self.take("p", "[") is not None:
            items = []
            if self.take("p", "]") is not None: return items
            while True:
                items.append(self.term())
                if self.take("p", ",") is not None: continue
                if self.peek() == ("p", "]"): break
                if self.peek()[0] is not None:          # spaced form [an object [type 'Cup']]: sugar 3
                    self.spaced = True; continue
                break
            self.expect("]"); return items
        k, v = self.peek()
        if k == "var": self.p += 1; return Var(v)
        if k == "num": self.p += 1; return Const(float(v))
        if k == "qat": self.p += 1; return Const(v[1:-1].replace("\\'", "'"))
        if k == "at":
            self.p += 1
            if self.take("p", "(") is not None:
                args = [self.term_or_query()]
                while self.take("p", ",") is not None: args.append(self.term_or_query())
                self.expect(")")
                return Comp(v, tuple(args))
            return Const(v)
        raise Rejected(f"unexpected token {v!r}")

    def term_or_query(self):
        # count's first argument is a whole query; other arguments are terms. Parenthesised query or a goal
        if self.peek() == ("p", "("):
            self.p += 1; q = self.query(); self.expect(")"); return q
        t = self.term()
        return self.maybe_cmp(t)

    def maybe_cmp(self, t):
        k, v = self.peek()
        if k == "op":
            self.p += 1; return Comp("cmp", (v, t, self.term()))
        return t

    def query(self):
        a = self.conj()
        while self.take("p", ";") is not None: a = Comp(";", (a, self.conj()))
        return a

    def conj(self):
        a = self.goal()
        while self.take("p", ",") is not None: a = Comp(",", (a, self.goal()))
        return a

    def goal(self):
        if self.peek() == ("p", "("):
            self.p += 1; q = self.query(); self.expect(")"); return q
        return self.maybe_cmp(self.term())


def parse(src):
    return parse_ex(src)[0]


def parse_ex(src):
    if len(src) > MAX_SOURCE: raise Rejected(f"query longer than {MAX_SOURCE} characters")
    p = Parser(src); q = p.query()
    p.take("p", ".")
    if p.p != len(p.toks): raise Rejected(f"unexpected input after the query: {p.peek()[1]!r}")
    return q, p.spaced


# ---- sugar: fixed desugarings, all proposed (see CONSTRUCTS) ----------------------------
DEFAULT_NS = "wt"
NAMESPACED = ("wt:", "twin:", "cux:", "aicor:", "proc:", "prod:", "sdt:", "hdl:")


def _is_det(x): return isinstance(x, Const) and x.value in ("an", "a", "the")


def _kind_like(x):
    """D6.2's kind position: a lowercase word (object, action, event, ...). Anything else after the determiner is a class (sugar 2)."""
    return isinstance(x, Const) and isinstance(x.value, str) and re.fullmatch(r"[a-z][A-Za-z0-9_]*", x.value) is not None


def desugar(t, flags, in_type=False, the_ids=None):
    """Surface term -> core term. flags records the sugars used; the_ids, the descriptions introduced by `the`."""
    the_ids = flags.setdefault("the_ids", set())
    if isinstance(t, Const):
        if in_type and isinstance(t.value, str) and not t.value.startswith(NAMESPACED) and re.fullmatch(r"[A-Z][A-Za-z0-9_]*", t.value):
            flags["namespace"] = True; return Const(f"{DEFAULT_NS}:{t.value}")
        return t
    if isinstance(t, list):
        if t and _is_det(t[0]):
            det, rest = t[0], t[1:]
            is_the = det.value == "the"
            pairs = None
            if rest and not _kind_like(rest[0]):                     # [an, 'KLT', ...] -> [an, object, [type, 'KLT'], ...]
                flags["class"] = True
                core = [Const("an" if is_the else det.value), Const("object"), [Const("type"), desugar(rest[0], flags, in_type=True)], *[desugar(x, flags) for x in rest[1:]]]
            else:
                core = [Const("an" if is_the else det.value), *[desugar(x, flags) for x in rest]]
            if is_the: flags["the"] = True; the_ids.add(id(core))
            return core
        return [desugar(x, flags, in_type=(i == 1 and len(t) == 2 and t[0] == Const("type"))) for i, x in enumerate(t)]
    if isinstance(t, Comp):
        if t.name == "instance_of" and len(t.args) == 2:
            return Comp(t.name, (desugar(t.args[0], flags), desugar(t.args[1], flags, in_type=True)))
        return Comp(t.name, tuple(desugar(a, flags) for a in t.args))
    return t


# ---- the canonical pretty-printer: indentation mirrors the nesting of the description ------
INDENT = "    "


def pretty(t):
    return _p_query(t).rstrip()


def _const(c):
    if isinstance(c.value, float): return str(int(c.value)) if c.value.is_integer() and abs(c.value) < 1e15 else repr(c.value)
    s = str(c.value)
    return s if re.fullmatch(r"[a-z][A-Za-z0-9_]*", s) else "'" + s.replace("'", "\\'") + "'"


def _p_term(t, level):
    if isinstance(t, Var): return t.name
    if isinstance(t, Const): return _const(t)
    if isinstance(t, list):
        if _is_desc_like(t): return _p_desc(t, level)
        return "[" + ", ".join(_p_term(x, level) for x in t) + "]"
    if isinstance(t, Comp) and t.name == "cmp": return f"{_p_term(t.args[1], level)} {t.args[0]} {_p_term(t.args[2], level)}"
    if isinstance(t, Comp) and t.name in (",", ";"): return "(" + _p_query(t).rstrip().replace("\n", "\n"+INDENT*(level+1)) + ")"
    if isinstance(t, Comp): return f"{t.name}(" + ", ".join(_p_term(a, level) for a in t.args) + ")"
    return str(t)


def _is_desc_like(t):
    return isinstance(t, list) and len(t) >= 2 and _is_det(t[0])


def _p_desc(d, level):
    head, rest = (d[:2], d[2:]) if _is_desc_like(d) else ([], d)
    h = ", ".join(_p_term(x, level) for x in head)
    if not rest: return f"[{h}]"
    inner = INDENT*(level+1)
    lines = ",\n".join(inner + _p_pair(p, level+1) for p in rest)
    return f"[{h},\n{lines}\n{INDENT*level}]"


def _p_pair(p, level):
    if isinstance(p, list) and len(p) == 2 and _is_desc_like(p[1]):
        return "[" + _p_term(p[0], level) + ", " + _p_desc(p[1], level) + "]"
    if isinstance(p, list) and len(p) == 3 and p[0] == Const("tag"):
        return "[tag, " + _p_term(p[1], level) + ", " + _p_term(p[2], level) + "]"
    if isinstance(p, list) and len(p) == 2 and isinstance(p[1], list) and len(p[1]) == 3 and p[1][0] == Const("tag"):
        return "[" + _p_term(p[0], level) + ", [tag, " + _p_term(p[1][1], level) + ", " + _p_term(p[1][2], level) + "]]"
    return _p_term(p, level)


def _p_goal(g):
    if isinstance(g, Comp) and g.name in ("entity", "tag") and len(g.args) == 2:
        return f"{g.name}({_p_term(g.args[0], 0)}, {_p_term(g.args[1], 0)})"
    if isinstance(g, Comp) and g.name == "count" and len(g.args) == 2:
        inner = _p_goal(g.args[0])
        if isinstance(g.args[0], Comp) and g.args[0].name in (",", ";"): inner = "(" + inner + ")"
        return "count(" + inner + f", {_p_term(g.args[1], 0)})"
    if isinstance(g, Comp) and g.name == ",": return _p_conj(g)
    if isinstance(g, Comp) and g.name == ";": return "(" + _p_query(g) + ")"
    return _p_term(g, 0)


def _conjuncts(g):
    return _conjuncts(g.args[0]) + _conjuncts(g.args[1]) if isinstance(g, Comp) and g.name == "," else [g]


def _p_conj(g):
    return ",\n".join(_p_goal(c) for c in _conjuncts(g))


def _disjuncts(g):
    return _disjuncts(g.args[0]) + _disjuncts(g.args[1]) if isinstance(g, Comp) and g.name == ";" else [g]


def _p_query(q):
    return " ;\n".join(_p_conj(d) if isinstance(d, Comp) and d.name == "," else _p_goal(d) for d in _disjuncts(q))


def sugarize(t):
    """Core -> the normal written form: type shorthand and default namespace (accepted sugars). [an, action, ...] keeps its kind; twin: types keep their prefix."""
    if isinstance(t, list):
        t = [sugarize(x) for x in t]
        if len(t) >= 3 and _is_det(t[0]) and t[1] == Const("object") and isinstance(t[2], list) and len(t[2]) == 2 and t[2][0] == Const("type") and isinstance(t[2][1], Const):
            c = t[2][1].value
            return [t[0], Const(c[3:] if c.startswith("wt:") else c), *t[3:]]
        return t
    if isinstance(t, Comp):
        if t.name == "instance_of" and len(t.args) == 2 and isinstance(t.args[1], Const) and str(t.args[1].value).startswith("wt:"):
            return Comp(t.name, (sugarize(t.args[0]), Const(t.args[1].value[3:])))
        return Comp(t.name, tuple(sugarize(a) for a in t.args))
    return t


def format_source(src, core=False):
    """Canonical indented form: the sugared form by default; core=True prints the desugared core."""
    t = parse(src)
    return pretty(desugar(t, {})) if core else pretty(sugarize(t))


# ---- translation (eql.pl: eql_goal, desc_goal, pair_goal) --------------------------------
class Translator:
    def __init__(self, the_ids=None): self.n = 0; self.tagged = False; self.the_ids = the_ids or set(); self.the_vars = []

    def fresh(self):
        self.n += 1; return Var(f"_C{self.n}")

    def goal(self, q):
        if isinstance(q, Comp) and q.name in (",", ";"): return Comp(q.name, (self.goal(q.args[0]), self.goal(q.args[1])))
        if isinstance(q, Comp) and q.name == "entity" and len(q.args) == 2:
            E, D = q.args
            if not isinstance(D, list): raise Rejected("entity/2 needs a description list")
            return self.desc(E, D)
        if isinstance(q, Comp) and q.name == "tag" and len(q.args) == 2:
            self.tagged = True
            if not isinstance(q.args[0], Var) or not isinstance(q.args[1], list): raise Rejected("tag(Var, Description): the first argument must be a variable")
            return self.desc(q.args[0], q.args[1])
        if isinstance(q, Comp) and q.name == "triple" and len(q.args) == 3:
            return Comp("related", q.args)
        if isinstance(q, Comp) and q.name in ("instance_of", "related") and len(q.args) == ({"instance_of": 2, "related": 3}[q.name]):
            return q
        if isinstance(q, Comp) and q.name == "count" and len(q.args) == 2:
            return Comp("count", (self.goal(q.args[0]), q.args[1]))
        if isinstance(q, Comp) and q.name == "cmp":
            return q
        if isinstance(q, Comp) and q.name in ("not", "subclass_of"):
            if q.name == "not" and len(q.args) != 1: raise Rejected("not/1 takes one goal")
            if q.name == "subclass_of" and len(q.args) != 2: raise Rejected("subclass_of/2 takes (Sub, Super)")
            return Comp(q.name, (self.goal(q.args[0]),)) if q.name == "not" else q
        if isinstance(q, Comp):
            if len(q.args) not in (1, 2): raise Rejected(f"{q.name}/{len(q.args)}: a top-level predicate takes one or two arguments")
            return Comp("pred", (q.name, *q.args))
        raise Rejected("a query is entity(...), triple(...), instance_of(...), related(...), count(...) or a comparison")

    @staticmethod
    def _is_desc(X):
        return isinstance(X, list) and len(X) >= 2 and isinstance(X[0], Const) and X[0].value in ("an", "a")

    def desc(self, E, D):
        if id(D) in self.the_ids: self.the_vars.append(E)
        pairs = list(D)
        if len(pairs) >= 2 and isinstance(pairs[0], Const) and pairs[0].value in ("an", "a"):
            pairs = pairs[2:]
        return self.pairs(E, pairs)

    def pairs(self, E, pairs):
        if not pairs: return Comp("true", ())
        for p in pairs:
            if not (isinstance(p, list) and (len(p) == 2 or (len(p) == 3 and p[0] == Const("tag")))): raise Rejected("every descriptor is [key, value] or [tag, Var, Expr]")
        g = self.pair(E, pairs[0])
        for p in pairs[1:]:
            g = Comp(",", (g, self.pair(E, p)))
        return g

    def pair(self, E, pair):
        if len(pair) == 3:                          # [tag, Var, Expr] as a descriptor: Var co-refers with the described entity
            self.tagged = True
            T, X = pair[1], pair[2]
            if not isinstance(T, Var): raise Rejected("[tag, Var, Expr]: the tag must be a variable")
            eq = Comp("cmp", ("=", T, E))
            return Comp(",", (eq, self.desc(T, X))) if self._is_desc(X) else Comp(",", (eq, Comp("cmp", ("=", T, X))))
        key, V = pair
        if key == Const("type"): return Comp("instance_of", (E, V))
        if isinstance(V, list) and len(V) == 3 and V[0] == Const("tag"):
            self.tagged = True
            T, X = V[1], V[2]
            if not isinstance(T, Var): raise Rejected("[tag, Var, Expr]: the tag must be a variable")
            if self._is_desc(X): return Comp(",", (Comp("related", (E, key, T)), self.desc(T, X)))
            return Comp(",", (Comp("related", (E, key, T)), Comp("cmp", ("=", T, X))))
        if isinstance(V, list) and len(V) >= 2 and isinstance(V[0], Const) and V[0].value in ("an", "a"):
            C = self.fresh()
            return Comp(",", (Comp("related", (E, key, C)), self.desc(C, V)))
        if isinstance(V, list): raise Rejected("a list value is only allowed as a nested [an, ...] description")
        return Comp("related", (E, key, V))


def render(t):
    if isinstance(t, Var): return t.name
    if isinstance(t, Const):
        return ("'%s'" % t.value) if isinstance(t.value, str) and not re.fullmatch(r"[a-z][A-Za-z0-9_]*", t.value) else (repr(t.value) if isinstance(t.value, float) else str(t.value))
    if isinstance(t, Comp):
        if t.name == "pred": return f"{t.args[0]}({', '.join(render(a) for a in t.args[1:])})"
        if t.name == "cmp": return f"{render(t.args[1])} {t.args[0]} {render(t.args[2])}"
        if t.name in (",", ";"): return f"{render(t.args[0])}{t.name} {render(t.args[1])}"
        return f"{t.name}({', '.join(render(a) for a in t.args)})"
    return str(t)


def variables(t, out=None):
    out = [] if out is None else out
    if isinstance(t, Comp) and t.name == "count":   # the counted goal's variables are local to the count
        variables(t.args[1], out); return out
    if isinstance(t, Var):
        if t.name not in out: out.append(t.name)
    elif isinstance(t, Comp):
        for a in t.args: variables(a, out)
    elif isinstance(t, list):
        for a in t: variables(a, out)
    return out


# ---- answer substitution over G --------------------------------------------------------
def solve(g, store, theta):
    if g.name == "true":
        yield theta; return
    if g.name == ",":
        for t1 in solve(g.args[0], store, theta): yield from solve(g.args[1], store, t1)
        return
    if g.name == ";":
        yield from solve(g.args[0], store, theta); yield from solve(g.args[1], store, theta); return
    if g.name == "instance_of":
        E, T = g.args
        for e, t in store.types(val(E, theta), val(T, theta)):
            t2 = unify(E, e, theta)
            t2 = None if t2 is None else unify(T, t, t2)
            if t2 is not None: yield t2
        return
    if g.name == "related":
        S, P, O = g.args
        for s, p, o in store.related(val(S, theta), val(P, theta), val(O, theta)):
            t2 = unify(S, s, theta); t2 = None if t2 is None else unify(P, p, t2); t2 = None if t2 is None else unify(O, o, t2)
            if t2 is not None: yield t2
        return
    if g.name == "pred":
        p, O = store.predicate(g.args[0], len(g.args)-1)
        S = g.args[1]; O2 = g.args[2] if len(g.args) == 3 else Const(O)
        for s, _, o in store.related(val(S, theta), p, val(O2, theta)):
            t2 = unify(S, s, theta); t2 = None if t2 is None else unify(O2, o, t2)
            if t2 is not None: yield t2
        return
    if g.name == "not":
        for v in variables(g.args[0]):
            if v not in theta and not v.startswith("_"): raise Rejected(f"unsafe query: not(...) uses unbound variable {v}; bind it in an earlier positive goal")
        if next(solve(g.args[0], store, theta), None) is None: yield theta
        return
    if g.name == "subclass_of":
        X, Y = g.args
        for x, y in store.tbox(val(X, theta), val(Y, theta)):
            t2 = unify(X, x, theta); t2 = None if t2 is None else unify(Y, y, t2)
            if t2 is not None: yield t2
        return
    if g.name == "cmp":
        op, A, B = g.args
        a, b = val(A, theta), val(B, theta)
        if a is None and b is None: raise Rejected(f"{op} needs at least one bound side")
        if a is None and op == "=":
            t2 = unify(A, b, theta)
            if t2 is not None and b is not None: yield t2
            return
        if b is None and op == "=":
            t2 = unify(B, a, theta)
            if t2 is not None: yield t2
            return
        if a is None or b is None:
            names = [x.name for x, w in ((A, a), (B, b)) if isinstance(x, Var) and w is None]
            raise Rejected(f"comparison {render(A)} {op} {render(B)}: unbound variable {', '.join(names)}; bind it in an earlier goal")
        try:
            if CMP[op](a, b): yield theta
        except TypeError:
            return
        return
    if g.name == "count":
        n = len({key(t) for t in solve(g.args[0], store, theta)})
        t2 = unify(g.args[1], float(n), theta)
        if t2 is not None: yield t2
        return
    raise Rejected(f"goal {g.name} is not known")


def val(t, theta):
    if isinstance(t, Const): return t.value
    return theta.get(t.name)


# ---- three-valued evaluation (Kleene, proposed; SEMANTICS.md "Three-valued evaluation") -----
# solve3 yields (theta, "T") for solutions (the same thetas as solve) and (theta, "U") where the value is undetermined. False is the absence of a yield.
class Ctx:
    def __init__(self, store, goal):
        self.store = store; self.typed = store.typed_map(goal); self.reasons = []; self.bounds = []

    def branch(self, goal):
        """A disjunct sees the restrictions of the enclosing conjunction and its own, not those of the other disjunct. Reasons and bounds are shared."""
        c = copy.copy(self); c.typed = dict(self.typed)
        for k, v in self.store.typed_map(goal).items(): c.typed[k] = set(c.typed.get(k, set())) | v
        return c

    def note(self, r):
        if r and r not in self.reasons: self.reasons.append(r)

    def message(self):
        shown = self.reasons[:4]; rest = len(self.reasons)-len(shown)
        return "; ".join(shown) + (f"; and {rest} more" if rest > 0 else "")


def _unbound(g, theta):
    return [v for v in variables(g) if v not in theta and not v.startswith("_")]


def solve3(g, ctx, theta, v_in="T"):
    if g.name == ",":
        for t1, v1 in solve3(g.args[0], ctx, theta, v_in):
            if v1 == "U" and _unbound(g.args[1], t1):        # U and a goal over a variable the unknown left unbound: undetermined, not enumerated
                yield t1, "U"; continue
            for t2, v2 in solve3(g.args[1], ctx, t1, v1):
                yield t2, ("U" if "U" in (v1, v2) else "T")
        return
    if g.name == ";":
        yield from solve3(g.args[0], ctx.branch(g.args[0]), theta, v_in); yield from solve3(g.args[1], ctx.branch(g.args[1]), theta, v_in); return
    if g.name == "not":
        if v_in == "U" and _unbound(g.args[0], theta):
            yield theta, "U"; return
        for v in variables(g.args[0]):
            if v not in theta and not v.startswith("_"): raise Rejected(f"unsafe query: not(...) uses unbound variable {v}; bind it in an earlier positive goal")
        inner = list(solve3(g.args[0], ctx, theta))
        if any(v == "T" for _, v in inner): return                  # not(true) = false
        if inner: yield theta, "U"; return                          # not(unknown) = unknown
        yield theta, "T"                                            # not(false) = true
        return
    if g.name == "count":
        T, U = set(), set()
        for t, v in solve3(g.args[0], ctx, theta):
            (T if v == "T" else U).add(key(t))
        U -= T
        if not U:
            t2 = unify(g.args[1], float(len(T)), theta)
            if t2 is not None: yield t2, "T"
            return
        ctx.bounds.append([len(T), len(T)+len(U)])
        n = val(g.args[1], theta)
        if n is None or len(T) <= n <= len(T)+len(U): yield theta, "U"
        return
    if g.name == "cmp":
        op, A, B = g.args
        a, b = val(A, theta), val(B, theta)
        if v_in == "U" and (a is None or b is None):
            yield theta, "U"; return
    if g.name in ("related", "pred"):
        got = False
        for t2 in solve(g, ctx.store, theta):
            got = True; yield t2, "T"
        if not got:
            r = ctx.store.open_reason(g, theta, ctx.typed)
            if r: ctx.note(r); yield theta, "U"
        return
    for t2 in solve(g, ctx.store, theta): yield t2, "T"


def unify(t, v, theta):
    if isinstance(t, Const):
        return theta if t.value == v else None
    cur = theta.get(t.name)
    if cur is None:
        n = dict(theta); n[t.name] = v; return n
    return theta if cur == v else None


def key(theta):
    return tuple(sorted((k, str(v)) for k, v in theta.items()))


@dataclass
class Result:
    source: str
    status: str
    translation: str = ""
    columns: list = None
    rows: list = None
    truth: object = None
    message: str = ""
    term: str = ""
    constituents: list = None
    classes: list = None
    computed: list = None
    core: str = ""
    total: int = 0
    the_note: str = ""
    accepted: list = None
    closure: str = ""
    undetermined: int = 0
    undetermined_rows: list = None
    count_bounds: list = None
    fluents: list = None
    tbox: bool = False
    twin: bool = False
    proposed: list = None
    resolved: list = None
    closures: list = None
    elapsed_ms: float = 0.0
    def as_dict(self): return self.__dict__.copy()


SUGARS = {"namespace": "sugar 1: default namespace ('KLT' means 'wt:KLT')", "class": "sugar 2: [an, 'KLT', ...] for [an, object, [type, 'KLT'], ...]", "spaced": "sugar 3: spaced form [an object [type 'Cup']]", "the": "sugar 4: the (referential, exactly one answer)"}


def _sugars(flags, spaced):
    out = {SUGARS[k] for k in SUGARS if k != "spaced" and flags.get(k)}
    if spaced: out.add(SUGARS["spaced"])
    return out


def _has(g, name):
    return isinstance(g, Comp) and (g.name == name or any(_has(a, name) for a in g.args if isinstance(a, Comp)))


def run(source, store, max_rows=200):
    t0 = time.perf_counter()
    r = Result(source=source, status="ERROR", columns=[], rows=[], constituents=[], classes=[], computed=[], proposed=[])
    try:
        surface, spaced = parse_ex(source)
        flags = {}
        q = desugar(surface, flags)
        r.core = pretty(q)
        tr = Translator(flags["the_ids"]); goal = tr.goal(q)
        r.translation = render(goal)
        if hasattr(store, "normalize"):                     # the property-name rule (SEMANTICS.md, "Property names"): written names to the slice's keys
            goal, r.resolved = store.normalize(goal)
            store.closure_log = []
        r.columns = [v for v in variables(q) if not v.startswith("_")]
        absent, clsu, compu, twin, proposed = store.check(goal)
        r.classes, r.computed, r.twin, r.proposed = clsu, compu, twin, sorted(set(proposed))
        r.accepted = sorted(_sugars(flags, spaced) | ({TAG_ROW} if tr.tagged else set()))
        if absent:
            r.status, r.term = "NOT_REPRESENTED", absent[0]
            r.message = "Not representable here: " + ", ".join(absent)
            r.proposed = sorted(set(r.proposed) | {PROPOSED["absent"]})
            return _done(r, t0)
        the_values = {v.name: set() for v in tr.the_vars if isinstance(v, Var)}
        ctx = Ctx(store, goal)
        r.fluents = store.fluents_used(goal)
        seen, rows, und = set(), [], {}
        for theta, tv in solve3(goal, ctx, {}):
            k = tuple(str(theta.get(c)) for c in r.columns)
            if tv == "U":
                und.setdefault(k, [theta.get(c) for c in r.columns]); continue
            for v in the_values: the_values[v].add(str(theta.get(v)))
            if k in seen: continue
            seen.add(k)
            rows.append([theta.get(c) for c in r.columns])
        und = {k: v for k, v in und.items() if k not in seen}
        r.undetermined = len(und); r.undetermined_rows = [[_clean(x) for x in row] for row in sorted(und.values(), key=lambda row: [str(v) for v in row])[:20]]
        r.count_bounds = ctx.bounds or None
        if und or ctx.bounds: r.accepted = sorted(set(r.accepted) | {KLEENE_ROW})
        r.closures = list(getattr(store, "closure_log", []) or [])
        if any(c["kind"] == "declared" for c in r.closures): r.accepted = sorted(set(r.accepted) | {DECLARED_ROW})
        if r.resolved: r.accepted = sorted(set(r.accepted) | {NAMES_ROW})
        rows.sort(key=lambda row: [str(v) for v in row])       # deterministic order for display and for truth maintenance
        r.total = len(rows); rows = rows[:max_rows]
        r.rows = [[_clean(v) for v in row] for row in rows]
        for row in rows:
            for v in row: store.constituent(v, r.constituents)
        ground = not r.columns
        if ground:
            r.truth = bool(seen) if (seen or not und) else None
            r.rows = [[("true" if seen else "false")]]; r.columns = ["truth value (ground query, EQ6)"]
        r.tbox = _has(goal, "subclass_of")
        r.closure = store.closure_note if (not seen or _has(goal, "count") or _has(goal, "not")) and not r.tbox else ""
        if the_values:
            bad = {v: len(s) for v, s in the_values.items() if len(s) > 1}
            if bad:
                r.the_note = "; ".join(f"'the' on {v}: exactly one, found {n}" for v, n in bad.items())
                r.status, r.message = "NOT_UNIQUE", r.the_note; r.rows = []; return _done(r, t0)
            if not seen:                                    # no referent: the description is not satisfied, so the query is NO (or UNKNOWN under open closure), not NOT_UNIQUE
                r.the_note = "; ".join(f"'the' on {v}: no referent (found 0); the answer is the conjunction's value, not NOT_UNIQUE" for v in the_values)
            else:
                r.the_note = "'the': exactly one referent, as required"
        if seen:
            r.status = "ANSWERED"
        else:
            ud = store.under_determined(goal)
            if ud: r.status, r.message, r.rows = "UNDER_DETERMINED", ud, []
            elif r.tbox: r.status, r.message = "NO", "Not entailed in the full T-box (not the slice)."
            else:
                if und:
                    r.status, r.message = "UNKNOWN", "Missing value: closure is per class and property, and it is open for " + ctx.message() + ". Not 'no'."
                    r.rows = []
                else:
                    r.status, r.message = "NO", "No match in the closed structure." + closure_text(r.closures)
                    if ground: r.rows = [["false"]]
    except Rejected as e: r.status, r.message = "REJECTED", str(e)
    return _done(r, t0)


def closure_text(closures):
    """Which closure made the absent atoms false: declared (with its source) is kept apart from fill rate."""
    if not closures: return ""
    dec = [c for c in closures if c["kind"] == "declared"]; fill = [c for c in closures if c["kind"] == "fill rate"]; other = [c for c in closures if c["kind"] not in ("declared", "fill rate")]
    parts = []
    if dec: parts.append("closed by declaration: " + "; ".join(f"({c['cls']}, {c['prop']}) per {c['detail']}" for c in dec[:3]))
    if fill: parts.append("closed by fill rate: " + "; ".join(f"({c['cls']}, {c['prop']}) {c['detail']}" for c in fill[:4]) + (f"; and {len(fill)-4} more" if len(fill) > 4 else ""))
    if other: parts.append("; ".join(dict.fromkeys(f"{c['kind']}: {c['prop']}" for c in other)) )
    return " " + ". ".join(parts) + "."


def _clean(v):
    if isinstance(v, float): return int(v) if v.is_integer() and abs(v) < 1e12 else round(v, 6)
    return v


def _done(r, t0):
    r.elapsed_ms = round((time.perf_counter()-t0)*1000, 2)
    return r
