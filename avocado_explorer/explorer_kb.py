"""
The explorer's engine: avokb.AvocadoKB (shared with the CRAMERA plugin, unchanged) with views that also know the
preparation's pieces (prep_kb.py). A piece shows as the meshes of its tissues (avo:pieceMesh, "<piece>/<tissue>", the
explorer's board of pieces); a route, a state, a scene finding, a benchmark row, a bruise limit or an end effector
shows through what it is linked to, up to three links away:

    route -> final state -> pieces          state -> pieces          scene finding -> pieces it puts on the board
    decision miss -> the route it chose     route tally -> route     scene score -> scene finding
    bruise limit -> the tissue it bruises   end effector -> the steps it does -> the parts they act on
    end-effector parameter -> its instrument -> ...                  step replacement -> the replacing step's parts

Everything avokb.Views shows is shown the same way (its answer is taken first), so the existing questions keep their
views.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import avokb  # noqa: E402


class PrepViews(avokb.Views):
    PIECE_LINKS = ["hasFinalState", "hasPiece", "sceneShowsPiece", "missChoseRoute", "tallyRoute", "scoreForScene",
                   "bruisesTissue", "servesStep", "aboutInstrument", "replacingStep", "ofInstrument", "usedByStep",
                   "actsOn", "aboutPart"]
    SCENE_LINKS = avokb.Views.SCENE_LINKS + ["hasPiece", "hasFinalState", "sceneShowsPiece", "missChoseRoute",
                                             "tallyRoute", "bruisesTissue", "servesStep", "aboutInstrument",
                                             "hasPieceTissue"]

    def own(self, s) -> list[str]:
        from rdflib import URIRef
        s = URIRef(s)
        out = [str(o) for o in self.g.objects(s, self.AVO.viewKey)] + [str(o) for o in self.g.objects(s, self.AVO.pieceMesh)]
        if out:
            return out
        kids = list(self.g.objects(s, self.AVO.hasDirectPart)) + list(self.g.objects(s, self.AVO.hasPieceTissue))
        return [k for c in kids for k in self.own(c)]

    def meshes(self, iri: str, depth: int = 0) -> list[str]:
        from rdflib import URIRef
        base = super().meshes(iri, depth)
        if base or depth:
            return base
        mine = self.own(iri)                  # a piece or a piece tissue
        if mine:
            return list(dict.fromkeys(mine))
        frontier, seen = [URIRef(iri)], {URIRef(iri)}
        for _ in range(3):
            nxt = []
            for s in frontier:
                for p in self.PIECE_LINKS:
                    for o in self.g.objects(s, self.AVO[p]):
                        if o not in seen:
                            seen.add(o)
                            nxt.append(o)
            out = [k for o in nxt for k in self.own(o)]
            if out:
                return list(dict.fromkeys(out))
            frontier = nxt
        return []


class ExplorerKB(avokb.AvocadoKB):
    def __init__(self, live: bool = False):
        super().__init__(live=live)
        self.views = PrepViews(avokb.LIVE_FILE if self.live else None)
