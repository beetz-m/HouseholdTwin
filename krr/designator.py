"""Entity designators and their grounding (author decision 2, 2026-12-07; avocado-krr-dl.md).

The robot keeps track of ENTITY DESIGNATORS: a fixed reference ("the avocado on the board", "the half with the seed")
with a revisable referent. What a designator grounds in is a hypothesis: one executable SDT node among candidates,
weighted by the designator's grounding belief (food/avocado_core.CoreBelief, whose nodes() are the candidates).

    equate(d1, d2)   two descriptions of the same thing (language and perception): one designator class, the beliefs
                     merged (union of the evidence logs), both designators answer with the merged belief from then on
    derive(p, ...)   a piece made from p (a half, a quarter, a slice): a new designator with derived_from = [p]; its
                     belief starts from p's evidence (the same fruit material), so lineage lives on the identity side
    lineage(d)       the chain of designators d descends from (irreflexive, acyclic by construction)
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

_ids = itertools.count(1)


@dataclass(eq=False)
class EntityDesignator:
    description: dict
    belief: object = None                    # a CoreBelief (shared between equated designators)
    id: str = ""
    derived_from: list = field(default_factory=list)
    equated_with: set = field(default_factory=set)

    def __post_init__(self):
        if not self.id:
            self.id = f"d{next(_ids)}"

    def grounding(self, n=16, seed=0):
        """The grounding hypotheses: candidate SDT nodes with weights, at the belief's version."""
        return dict(designator=self.id, belief_version=self.belief.version, hypotheses=self.belief.nodes(n, seed))


def equate(d1: EntityDesignator, d2: EntityDesignator, merge):
    """d1 and d2 refer to the same entity: their beliefs are merged and shared, the equation is recorded both ways."""
    if d1 is d2:
        return d1
    b = merge(d1.belief, d2.belief)
    group = {d1, d2} | {x for x in _registry_of(d1) | _registry_of(d2)}
    for d in group:
        d.belief = b
        d.equated_with |= {x.id for x in group if x is not d}
    _REG.update({d.id: group for d in group})
    return d1


_REG = {}


def _registry_of(d):
    return _REG.get(d.id, set())


def derive(parent: EntityDesignator, description: dict, belief_factory):
    """A piece made from parent: its designator derives from parent's; its belief starts from parent's evidence."""
    belief = None if parent.belief is None else belief_factory(list(parent.belief.events))
    child = EntityDesignator(description, belief, derived_from=[parent.id])
    _PARENT[child.id] = parent
    return child


_PARENT = {}


def lineage(d: EntityDesignator):
    out, seen = [], {d.id}
    while d.id in _PARENT:
        d = _PARENT[d.id]
        if d.id in seen:
            raise ValueError("cyclic lineage")
        seen.add(d.id)
        out.append(d.id)
    return out
