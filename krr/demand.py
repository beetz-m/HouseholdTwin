"""Demand-driven evaluation of computable atoms (docs/KRR_SEMANTICS.md §10, rule 1).

Before the knowledge base answers an entity query, every computable atom the query depends on is evaluated at the
current belief version; nothing else is computed. The dependency comes from the definitions themselves: a query that
mentions a defined class whose definition uses a computable property needs that property's atoms for the class's
candidate individuals. Results are cached per (property, subject, belief version); a new belief version invalidates
them. Numbers never become stored knowledge in the decision classes: only the verdict is asserted (TRUE -> true,
FALSE -> false, UNKNOWN -> nothing), and the atom's estimate, interval and draws go into a ProjectedAtom record.

    dem = Demand(DEFINED)
    dem.register(("withinStuckBound", "withinTornBound"), subjects=lambda: ["halve", "quarter"],
                 oracle=lambda s: {"withinStuckBound": atom1, "withinTornBound": atom2}, on_result=store)
    dem.ensure("entity(R, [a, 'AdmissibleRoute', ['routeName', N]])", version)   # evaluates both routes once
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .verdict import ProjectedAtom


def properties_of(expr) -> set[str]:
    """Data properties a definition tests: ('value', p, v) leaves of an ('and' | 'or', ...) tree."""
    if isinstance(expr, str):
        return set()
    if expr[0] == "value":
        return {expr[1]}
    out = set()
    for e in expr[1:]:
        out |= properties_of(e)
    return out


@dataclass
class Computable:
    properties: tuple
    subjects: Callable[[], list]
    oracle: Callable[[str], dict]                     # subject -> {property: ProjectedAtom}
    on_result: Callable[[str, dict], None] | None = None


@dataclass
class Demand:
    defined: list                                     # [(class name, comment, expression)] as avocado_decision_kb
    computables: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)         # (property, subject, version) -> ProjectedAtom
    log: list = field(default_factory=list)           # what was evaluated, for which query

    def register(self, properties, subjects, oracle, on_result=None):
        self.computables.append(Computable(tuple(properties), subjects, oracle, on_result))

    def classes_in(self, query: str) -> list[str]:
        names = set(re.findall(r"'([A-Za-z_][A-Za-z0-9_]*)'", query))
        return [n for n, _, _ in self.defined if n in names]

    def relevant(self, query: str) -> set[str]:
        props = set()
        for name, _, expr in self.defined:
            if name in self.classes_in(query):
                props |= properties_of(expr)
        return props

    def ensure(self, query: str, version: str) -> list[ProjectedAtom]:
        """Evaluate the atoms ``query`` needs that are not cached for ``version``; return the new ones."""
        need = self.relevant(query)
        new = []
        for c in self.computables:
            if not need & set(c.properties):
                continue
            for s in c.subjects():
                if all((p, s, version) in self.cache for p in c.properties):
                    continue
                atoms = c.oracle(s)
                for p, a in atoms.items():
                    a.belief_version = version
                    self.cache[(p, s, version)] = a
                    new.append(a)
                if c.on_result:
                    c.on_result(s, atoms)
                self.log.append(dict(query=query, subject=s, version=version,
                                     atoms={p: a.verdict.value for p, a in atoms.items()}))
        return new

    def atoms(self, version: str | None = None) -> list[ProjectedAtom]:
        return [a for (p, s, v), a in self.cache.items() if version is None or v == version]
