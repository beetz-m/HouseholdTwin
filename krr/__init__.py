"""Hybrid KR&R layer of the avocado preparation: three-valued computable atoms over the belief, evaluated on demand
by the knowledge base's queries. Semantics: docs/KRR_SEMANTICS.md."""
from .demand import Demand, properties_of
from .verdict import (ProjectedAtom, Verdict, bound_verdict, clopper_pearson, interval_verdict, point_atom, refine,
                      refine_many, sampled_atom, version_of, weighted_atom)

__all__ = ["Demand", "ProjectedAtom", "Verdict", "bound_verdict", "clopper_pearson", "interval_verdict",
           "point_atom", "properties_of", "refine", "refine_many", "sampled_atom", "version_of", "weighted_atom"]
