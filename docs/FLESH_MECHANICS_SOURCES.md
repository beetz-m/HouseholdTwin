# Avocado flesh mechanics: what the literature bounds (2026-12-09)

Literature search for the seed-release laws (docs/SIM_FRAMEWORK_PLAN.md, phase C done early for one parameter group).
Statuses: SOURCED (avocado, full text or table seen), ABSTRACT-ONLY (number or statement from an abstract or snippet,
full text blocked), ANALOGUE (other fruit), DERIVED (computed here). **No avocado measurement of flesh shear, tensile
or compressive failure stress, fracture energy, seed-flesh adhesion, seed-removal force or twist torque was found.**

## Flesh modulus and failure stress

| quantity | value | source | status |
|---|---|---|---|
| apparent E, unripe -> ripe | 2.29 +- 0.75 -> 0.16 +- 0.08 MPa | Fernandez-Caballero-Farinas et al. 2021, J Food Eng 289:110266, doi:10.1016/j.jfoodeng.2020.110266 | ABSTRACT-ONLY; the twin's anchor F_pen = 118 N for E = 2.29 MPa not verified |
| firmness, Hass, ethylene-treated | 304.1 -> 2.1 N over 6 d at 18 C (Instron) | Landahl et al. 2012, Acta Hort 945:239 | SOURCED (fuller text in search results) |
| sigma_max of mesocarp chunks | falls with ripening; values not retrieved | Ortiz-Viedma et al. 2018, J Food Eng 219:62-70 | ABSTRACT-ONLY, no number |
| compressive sigma_f / E, kiwifruit firm -> soft | 0.34 -> 0.19 | Huang et al. 2022, Int J Food Prop 25 | ANALOGUE, ABSTRACT-ONLY |
| compressive sigma_f / E, strawberry | 0.18 | An et al. 2020, J Food Eng | ANALOGUE, ABSTRACT-ONLY |

Parenchyma in compression fails in shear (Khan and Vincent 1993, ABSTRACT-ONLY), so tau_f ~ sigma_c / 2 ~ 0.09-0.17 E
(DERIVED from the analogues). **The twin's tau_f = 0.12 E lies inside that range**; with the punch bounds (Tabor
p/6 .. crushable p/2) it may be up to ~4x low at the firm end. Range carried: factor 2 around the register value.

## Fracture energy

| tissue | G_c | source | status |
|---|---|---|---|
| crisp produce (carrot, celery, apple), SENB | 40-400 J/m2 | Alvarez et al. 2000, J Texture Stud | ANALOGUE, ABSTRACT-ONLY |
| fruit and vegetables, review | 1-500 J/m2 | Vincent 2004, Eng Failure Analysis | ANALOGUE, ABSTRACT-ONLY |
| Granny Smith apple, tensile | ~200 J/m2 (apparent 258-300) | Schoorl and Holt 1983, J Texture Stud | ANALOGUE, ABSTRACT-ONLY |
| potato, notched tensile | 208-212 J/m2 | Holt and Schoorl 1983; Fahloul and Scanlon 1996 | ANALOGUE, ABSTRACT-ONLY |
| apple, bruising (not crack growth) | 5.4-6.2 J/m2 apparent | Holt and Schoorl 1983, J Mater Sci | ANALOGUE, ABSTRACT-ONLY |

Ripening switches failure from cell rupture to cell separation (kiwifruit: Harker and Hallett 1994, JASHS 119:987;
apple cultivars: Gwanpua et al. 2016), qualitatively a lower fracture energy. The twin's G_flesh (120 J/m2 unripe,
ANALOGUE, scaled with sqrt(E): 39 J/m2 at stage 4) is inside the firm range; for ripe flesh the search found no source,
and 5-20 J/m2 is an assumption (anchored only on the bruise value and the cell-separation switch). If ripe flesh is that
weak, the energy form's torques at and past the transition fall further.

## Strength or fracture energy at the twist's scale (DERIVED)

The characteristic length l = E G_c / sigma^2 is ~0.6 mm firm (2.29 MPa, 200 J/m2, 0.5 MPa) and ~0.2 mm ripe (0.16 MPa,
10 J/m2, 50 kPa): a few cells. The structure that fails (the seed interface, ~50 mm across) is ~100x larger and the cut
gives a sharp starting crack; structures much larger than l with a crack fail by crack propagation (energy), not by
reaching the strength. This favours the energy form for the twist (ledger A-strength-form, now a conflict;
tools/release_forms.py: at 1 N m and stage 2.8, strength 74 % stuck, energy 21 % stuck / 61 % torn). A strength
criterion stays reasonable for uncracked, cell-scale loading (bruising, the start of a cut).

## Seed-flesh interface, forces

- Avocado's endocarp is thin and may stick to the seed coat in soft fruit; the split then runs in the endocarp /
  mesocarp, not at the seed surface (Storey, California Avocado Society yearbook 1973-74; observational, snippet).
- Peach freestone vs clingstone: endoPG copy number at the F-M locus; PG dissolves the pectin near the stone (Gu et al.
  2016, J Exp Bot; ABSTRACT-ONLY): a ripening enzyme loosening the stone - the mechanism hypothesis B assumes.
- Kiwifruit skin separates under the hypodermis, starting at flesh firmness 9-11 N, complete at 4-7 N (Prakash et al.
  2017, BMC Plant Biol 17:86; ANALOGUE, full text read) - relevant to phase B (peel).
- No peer-reviewed halving, pitting, twist or peel force for avocado; industrial robots separate halves "by controlled
  rotation" (vendor statements).

## Gaps and what would close them

Full texts of Farinas 2021 (the F_pen-E anchor), Ortiz-Viedma 2018 (sigma_max), Landahl 2009 (doi:10.1021/jf803669x),
Harker and Hallett 1994, Hiller and Jeronimidis 1996, Alvarez 2000. Bench (about 20 Hass across 3+ firmness levels):
twist torque of halves at separation with outcome, wedge or wire-cut fracture energy, seed pull-off, penetrometer per
fruit. Search done by a research subagent through web search and Consensus; publisher full texts mostly blocked (403).
