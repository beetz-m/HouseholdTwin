# Related work for estimating the avocado's hidden mechanics during preparation

Where recent work on context inference, online adaptation and physical parameter inference helps the research thread
"go from the observable aspects into the dark matter of avocado preparation" (2026-12-10). The thread's steps are in
docs/SIM_FRAMEWORK_PLAN.md and the observability map (tools/observability_map.py, docs/OBSERVABILITY_MAP.md).

**Read status:** every entry below is from the abstract or a search summary, not from the full paper. Claims marked
*to check* must be verified in the paper (and the list run through the `citation-check` skill) before they go into a
write-up.

## The thread, in six steps

| Step | Question it answers |
|---|---|
| S1 Observability map | Which hidden quantities does each observation reach, through which laws, and how far? |
| S2 Context library | Law hypotheses with uncertain coefficients, plus an open "unexplained" context that flags a broken law |
| S3 Cut as measurement | The full force–depth curve as evidence, updated during the cut |
| S4 Cautious twist | An irreversible action under the remaining hypotheses (chance constraint) |
| S5 Benchmark | Decision-sufficient estimates in worlds whose laws differ from the robot's |
| S6 Population learning | What one fruit teaches about the next (batch, source, season) |

## Where each paper helps

| Work | What it does | Helps with | How exactly | Caveat |
|---|---|---|---|---|
| **MOSAIC** (Wolpert & Kawato 1998; Haruno, Wolpert & Kawato 2001) | Paired forward and inverse models; responsibilities from prediction errors; blended control | S2, S4 | The starting idea: responsibility = posterior over law hypotheses; controllers paired with hypotheses | Blending makes no sense across discrete, irreversible outcomes (twist vs quarter) |
| **COIN** (Heald, Lengyel & Wolpert, *Nature* 2021) | Bayesian nonparametric inference over contexts; a new context when none explains the data; contexts persist | S2, S6 | The **"unexplained" context = law-violation detection**; persistence = fruit of one batch; separate inference for acting and for learning | A model of human adaptation to smooth perturbations; per-context dynamics simple (*to check*) |
| **MOLe** (Nagabandi, Finn & Levine, ICLR 2019) | Mixture of meta-learned dynamics models; prior that adds components; recalls old ones | S2, S6 | The mechanism for adding and recalling contexts in a robot learner | Black-box neural modules; we keep physical ones |
| **Bayesian nonparametric switching dynamics** (Fox et al., arXiv 1003.3829); **robot introspection** (Wu et al., arXiv 1705.08661); **switching contacts** (Sidhik et al., arXiv 2111.07753) | Learn an open number of dynamics modes from signals; anomalies as unexplained modes | S2, S3 | Modes in the force stream during cutting and twisting; the anomaly signal for "no hypothesis fits" | Modes learned from data, not tied to physical laws |
| **RMA** (Kumar et al. 2021); in-hand rotation via RMA (arXiv 2210.04887) | Estimates hidden environment parameters from the recent history of states and actions; the policy is conditioned on the estimate | S4 | Designator parameters (torque ramp, grip, feed) conditioned on the belief; in-hand variant uses proprioception only | Learned estimator; no posterior, so no chance constraint |
| **DeepMPC** (Lenz, Knepper & Saxena, RSS 2015) | PR2 cutting food; recurrent model keeps estimating hidden material properties during the cut | S3 | Direct precedent for updating during the cut, on the robot we model | Black-box latent; nothing carried to a later action |
| **Online adaptation to latent physical properties** (Kajitsuka et al., arXiv 2611.06118) | Policy conditioned on online-estimated latent properties | S5 (argument) | Evidence that learned latents extrapolate poorly: ~30 % success on unseen properties in simulation | Supports physical modules; one task (centre of mass) |
| **DiSECt** (Heiden et al., RSS 2021; *Autonomous Robots* 2023) | Differentiable FEM cutting simulator with damage; posteriors over hundreds of parameters from knife forces; calibrated to real data; real robot cutting fruit | S3, S5 | (a) The cut's likelihood over the whole force curve; (b) **an independent cutting world** for the misspecification test; (c) real-data calibration targets | FEM too heavy to run during the episode; seed–flesh interface not modelled (*to check*) |
| **Inference via parallel differentiable simulation** (Heiden et al., ICRA 2022) | Stein variational posteriors with several peaks; identifies symmetries between parameters | S1, S2 | The **non-identifiability** we see (flesh constant vs release view) is the general case; keep all explanations that fit | Gradient-based; our laws are cheap enough for plain particles |
| **BayesSim** (Ramos, Possas & Fox 2019) | Likelihood-free posterior over simulator parameters from trajectories; posterior used for domain randomisation | S5, S6 | Learned population posteriors become the emulator's world distributions | Offline; needs many simulations |
| **AdaptiGraph** (arXiv 2407.07889, 2024) | Dynamics conditioned on physical properties; few-shot online property estimation | S2, S3 | Middle ground: physical parameters as the interface between learned dynamics and estimation | Granular and rope materials, not fracture |
| **Proprioceptive object properties** (Chen et al., ICRA 2025) | Mass and elastic modulus from joint encoders only, by differentiable simulation | S1, S4 | The **twist and squeeze without a force sensor** (PR2): which channels exist on which robot | Elastic properties only, no failure |
| **Differentiable elastoplastic system identification** (Yang et al., IJRR 2025) | Young's modulus, yield stress, friction from one interaction and point clouds | S3 | Vision plus contact to physical parameters in one interaction; mashing in phase B | Dough and clay, not fracture |
| **gradSim** (Jatavallabhula et al., ICLR 2021) | Physical parameters from video through differentiable physics and rendering | S1 | Perception channels (colour, cavity look) as evidence about physical parameters, like our analysis by synthesis | Rigid and soft bodies, no fracture |
| **RoboNinja** (Xu et al., RSS 2023) | Cutting avocados and mangos around the core; core geometry estimated from sparse collisions; a tolerance setting for caution | S3, S4 | (a) **Seed geometry from contacts**, our seed-depth channel; (b) the **caution parameter** for an irreversible action | Learned policy; caution is a fixed knob, not derived from a posterior |
| **SliceIt!** (arXiv 2404.02569, 2024) | A two-simulator framework for learning robot food slicing | S3, S5 | A second route to an independent slicing world (*to check* what each simulator models) | Not yet read |
| **Learning-based multi-material cutting for chicken deboning** (arXiv 2510.15376, 2025) | Adaptive 6-DoF cutting along a hard–soft boundary | S3, S4 | The closest recent case to cutting round the seed: a soft–rigid boundary that must not be cut into | Not yet read |
| **Playing with food** (Sawhney et al., ISER 2021) | Embeddings of food properties from force, sound and images during interaction | S1 | Which interaction signals carry material information beyond our channels (sound, deformation) | Embeddings, not physical parameters |
| **Robotic milling with adaptive interaction control** (Hathaway et al., IEEE T-ASE 2023) | A cutting-mechanics model in simulation trains an adaptive feed, depth and compliance | S3, S4 | A reduced cutting model as a training and evaluation world, like our Atkins law | Recycling, rigid materials |

## An independent world for the misspecification test (S5), checked 2026-12-10

| Simulator | Fits the avocado | Runs here | License |
|---|---|---|---|
| DiSECt (NVlabs/DiSECt, cloned to `~/WORK/third_party/DiSECt`) | One material, FEM with damage springs; knife force over time | Not as is: needs nvcc (no CUDA toolkit installed) and a 2021 Python 3.6–3.8 stack (numpy 1.19, vtk 9.0.1), plus a C++ mesh-cutting library | NVIDIA Source Code License: research or evaluation only; dataset CC BY-NC |
| RoboNinja (real-stanford/roboninja) | **Soft material round a rigid core** (avocado, mango); MPM in taichi, adapted from FluidLab | Likely: taichi compiles its own kernels, no nvcc (*to check*) | MIT |

DiSECt's released force data are LS-DYNA simulations (apple, potato, cucumber material constants), not real fruit.
Recommendation: RoboNinja's simulator as the independent world; whether it can express a seed–flesh interface weaker
or stronger than the flesh (the crack-path competition) is the first thing to check.

## What none of them does (as far as found; not yet a claim)

1. **Carry an estimate from one action into a different, irreversible action**: cut, then twist, judged by
   whether it suffices to decide, not by estimation error.
2. **Physical hypotheses in a knowledge base and designators**: responsibilities that a query can explain
   ("why does the robot quarter this fruit?").
3. **A new context as the falsification of a stated law**, with the register's status (illustrative, derived) telling
   which law to doubt first.

These are candidate contributions, to be checked against a proper literature search before any claim.

## Read in full first

1. COIN (the "unexplained" context and how persistence is modelled).
2. DiSECt 2023 (what the damage model can represent, the real fruit data, whether a seed can be added).
3. RoboNinja (core estimation from collisions, how the tolerance is chosen).
4. Heiden et al. 2022 (how symmetries between parameters show up and are handled).

## Sources

- Heald, Lengyel & Wolpert 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC8809113
- Nagabandi, Finn & Levine (MOLe): https://arxiv.org/abs/1812.07671
- Fox et al.: https://arxiv.org/html/1003.3829 · Wu et al.: https://arxiv.org/pdf/1705.08661 · Sidhik et al.: https://ar5iv.labs.arxiv.org/html/2111.07753
- Kumar et al. (RMA): https://arxiv.org/pdf/2107.04034v1.pdf · in-hand rotation: https://arxiv.org/pdf/2210.04887
- Lenz, Knepper & Saxena (DeepMPC): https://www.roboticsproceedings.org/rss11/p12.html
- Kajitsuka, Murooka & Kanehiro: https://arxiv.org/pdf/2611.06118
- DiSECt: https://consensus.app/papers/details/w:04a74974-1b44-4170-b5b7-ee7b312816be/ and https://consensus.app/papers/details/w:7f573933-9162-40bf-a0c2-c7dc32593fa8/ (project https://diff-cutting-sim.github.io)
- Heiden et al. 2022: https://consensus.app/papers/details/w:930a97c1-7e41-4bd9-83f8-1fae7430f879/
- BayesSim: https://arxiv.org/abs/1906.01728
- AdaptiGraph: https://arxiv.org/html/2407.07889v1
- Chen et al. 2025: https://consensus.app/papers/details/w:68125701-8e19-4669-8833-9592a01d8624/
- Yang et al. 2025 (DPSI): https://consensus.app/papers/details/w:ccda6a2f-dad2-4fd8-af71-cbfb69f43317/
- gradSim: https://consensus.app/papers/details/w:773629fb-6768-479b-bbc4-2ba64f313687/
- RoboNinja: https://consensus.app/papers/details/w:6e2a56b3-10e5-42b7-a805-024aac13dadf/
- Sawhney et al.: https://arxiv.org/abs/2101.02252
- RoboNinja code: https://github.com/real-stanford/roboninja · project: https://roboninja.cs.columbia.edu/
- SliceIt!: https://arxiv.org/abs/2404.02569 · chicken deboning: https://arxiv.org/html/2510.15376v1
- DiSECt code: https://github.com/NVlabs/DiSECt
- Hathaway et al.: https://consensus.app/papers/details/w:6f7c343b-2630-4a81-9a2e-739ac6089306/
