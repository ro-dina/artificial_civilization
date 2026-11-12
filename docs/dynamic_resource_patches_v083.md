# v0.8.3 — Dynamic resource patches and ecological value of social information

## Objective and historical evidence

Does temporally changing resource localization make the existing social
perception or memory inputs useful for **actual water acquisition and founder
survival**? This is one ecological intervention, not another offline prediction
methodology search. Negative and inconclusive findings are legitimate.

Baseline commit: `a29f11a1be55ec94d35ba25c230830687f9c8e9e` (v0.8.2).
The README, v0.8.0/v0.8.1/v0.8.2 reports/design, resource/offer/saturation code,
tick order, encoders, Physical/Vocal Q, observers, experimental runners, archive
receipts and tests were inspected first. All681 baseline tests passed in105.217s
before implementation. A5,878-file inventory protects historical sources and
artifacts; only Simulation's opt-in constructor wiring, README and `.gitignore`
are permitted existing-file edits.

v0.8.0 showed ecological effects of scarcity/localization and sometimes larger
B/C populations, without established individual acquisition/survival benefits.
v0.8.1 found future-resource variation but insufficient exact labels/support.
v0.8.2's dense new-seed study found supported future-water prediction gains in
E2, while additional memory lacked consistent cross-model gains. Its1.24–1.71
mean Q visits and predictive rather than policy-value evidence motivate this
new ecological question. None of those findings establishes ecological utility,
cooperation or communication, and their archives are not new confirmation data.

## Mechanism and opt-in API

`world/dynamic_resources.py` adds a frozen `DynamicResourceConfig` and immutable
`PatchSchedule`, plus a small `DynamicResourceEcology(ResourceEcology)` subclass.
The only production change to `Simulation` is optional constructor/factory
wiring. Its step method and all existing resource, brain, reward, sensory,
memory, physiological, reproduction, mutation and statistics code are unchanged.
No action, signal meaning, social attraction/reward or privileged agent input
is introduced. Default runs and static E0–E3 take their original implementations.

| New separate configuration field | Default | Validation |
|---|---:|---|
| `interval` | None | None or positive integer; None is actual static delegation |
| `step_cells` | 2 | positive integer |
| `horizon` | 500 | positive integer, covers simulation max_ticks when enabled |

Use `dynamic_resource=DynamicResourceConfig(...)` with an existing positively
localized `ResourceEcologyConfig`. The original `Config` schema is unchanged.
Disabled dynamics do not construct a dynamic resource system or consume a new
RNG stream. D0 is the real old E2 `ResourceEcology`, not a similar replacement.

The study retains40×30 cells, initial600 food/600 water, capacity5 each,0.02
Bernoulli offers per non-full tile, four shared food/water Chebyshev-radius4
patches, localization strength.75 and normal supply multiplier1. Existing
food/water placement streams remain separate. Spatial weights remain
`(1-s)/N + s*inside/K`, with positive background everywhere. Overlapping/clipped
patch squares and capacity-conditioned recipient normalization are unchanged.

Each patch independently takes a2-cell N/S/E/W center step at each scheduled
change, reflecting at valid cell-center bounds. Reflection can shorten a step;
centers can coincide and patches can overlap. Patches are not agents or objects.
They never follow agents, consumption, population or Q values.

The sole schedule RNG name is `"{seed}:resources:dynamic_schedule:v083"`.
Schedules use the existing initial-center geometry, then a private local RNG
for future steps. They were generated/stored before runs; runtime construction
deterministically regenerates and hash-checks the same centers. No existing RNG
draw is used or shifted by schedule generation. Matched A/B/C share the exact
same schedule, although their realized eligibility and resource streams can
later diverge through ecological feedback.
Within a seed D1/D2/D3 also share the same ordered geometric path prefix; their
calendar intervals differ. The500-tick conditions therefore traverse different
numbers of the same exogenous steps rather than independently chosen paths.

## Temporal conditions and exact ordering

| Condition | Interval | Positive transition ticks through500 |
|---|---:|---|
| D0 | None | None; exact static E2 |
| D1 | 100 | 100,200,300,400,500 |
| D2 | 50 | 50,100,…,500 |
| D3 | 25 | 25,50,…,500 |

Initial resources use the unchanged static initialization and original centers
in every D condition. At positive transition tick t, the new weights apply
**before regeneration at t**. E.g. D3 tick24 still uses epoch0, tick25 uses
epoch1 and tick26 retains epoch1. The internal ecology clock advances only when
the simulation actually regenerates; extinction does not create future frames.

**Existing resource units never teleport or disappear at a patch change.** Only
the spatial allocation of subsequent regenerated units changes. Former patches
can remain resource-rich, and25% uniform background continues everywhere. A
2-cell change is modest relative to radius4; it can leave substantial footprint
overlap and resource persistence. It is not an instantaneous relocation task.

Agents can move at most one cardinal cell per own tick. The25/50/100 intervals
therefore change geography more slowly than immediate movement, while spanning
different rates relative to resource use,30-unit need relief and ordinary
physiological follow-up. These were fixed design candidates, not selected for
social performance, and no fallback schedule was tried.

All other order remains: increment tick; passive pre-regeneration callback;
resource regeneration; shuffle existing living actors; pre-action senses and
memory read; choose existing physical/vocal outputs; act/reproduce; emit at the
post-action position; physiology/death/reward/learning; optional outcomes; append
queued newborns; advance auditory buffers; finalize statistics; end-tick
observation. Newborns act next tick. Dense records are after statistics, as in
v0.8.2, and never feed back to agents.

## Frozen design, calibration and pilot

`experiments/dynamic_resource_design.json` specifies the schedules, outcomes,
gates, exposure definitions, windows, recovery rule and stopping limits. The
actual original `data/dynamic_resource_v083/preregistration.json` contains its
hash,40 scientific-source hashes,42 pre-run schedule-file hashes and UTC time.
It precedes all v0.8.3 validation, calibration, pilot and primary runs.
Scientific code and parameters are checked at each stage; presentation/audit
code has separate final source hashes. No social-benefit gate exists.

The fixed factorial is D0–D3 × original A/B/C × three new primary seeds30/31/32,
500 ticks:36 primary cases. A has original physical input, B adds the unchanged
visible-social token, C adds the unchanged remembered-direction suffix. All
retain passive social memory capacity32, original formation/eviction, auditory
features and independent Vocal Q. Both Q capacities remain256.

Validation compares dynamic D1/A and D3/C seed0 for30 ticks with no observer,
full observation and repeated observation. Full world/bodies/genomes, Q values,
LRU ordering, pending transitions, named RNG states, actions and statistics
match; repeat dense and all17 diagnostic streams match byte-for-byte. Six
100-tick E0/E2 × A/B/C seed0 controls match archived v0.8.0 complete fingerprints,
actions and statistics. These are compatibility controls, not independent
scientific replications. Unit tests additionally cover enabled/disabled modes,
transition boundaries, no resource teleportation, independent RNG and observer
purity at every step in small deterministic cases.

Calibration used A only, seeds33/34, all four conditions,200 ticks:8 cases. Every
case passed population100≥20, final population≥10,≥5000 actual decisions and
≥20 consumed units of each resource, plus schedule, accounting and complete
dense diagnostics. All dynamic conditions showed nonzero productivity-weight
total variation. Final populations ranged269–378. Resource-only audits used
these same calibration seeds for200 ticks with no consumption and reset-empty
controls; they are environmental audits, not extra agent experiments.

Pilot used seed35, D0–D3 × A/B/C,100 ticks:12 cases. All passed completeness,
population≥10,≥5000 decisions,≥20 actual consumed units/resource, capacities,
mass balance, same schedules/initial agents, correct modes, wall time≤300s and
process RSS≤2GB. No comparison of B/C advantage entered acceptance. The first
fixed schedule candidate passed; no interval, step or ecological rate was tuned.

All36 primary runs completed500 ticks without extinction. There were no extra
primary seeds,1000-tick extensions or post-primary schedule/learning changes.
The8 A-only calibration,12 pilot and12 compatibility/purity controls make68
simulator invocations in the bounded study. The16 resource-only audit cases
(2 seeds ×4 conditions ×2 regimes) are separate environmental tests.

Primary records contain9,521,291 actual decisions,
420,013 actual water acquisitions and
83,870 individual life/censor records. These are exposure
counts, not independent replication counts: each primary condition still has
three independent ecological seeds. All primary cases contain501 dense frames.
Calibration/pilot reviews and their input hashes remain valid.

## Supply accounting and passive records

The existing raster-ordered non-full Bernoulli offer generator is reused. Each
offered unit is placed by the original weighted non-full pool; capacities and
draw rules are unchanged. Record attempted offers, realized units, recipient
rejections, non-full tiles, potential/eligible expected supply, capacity-censored
expected supply, actual stocks and consumption separately for food and water.

Full tiles do not receive Bernoulli trials. Their unavailable expected supply
is not an observed failed random draw. Positive background and enough recipient
vacancies ensure every actual offer can be placed; observed recipient rejection
remains separately checked. Equal eligibility and original RNG imply equal
offers, verified tick-by-tick in reset-empty audits. Without that equality,
spatial saturation changes draw counts, attempted supply and later trajectories.
Equal supply multipliers are not a claim of equal realized supply.

The passive observer reuses15 existing streams and adds `dynamic_ticks` and
`memory_probes`. Per-tick diagnostics record current/former centers, transition
flags, weight total variation, actual regeneration destinations and end stocks
in four disjoint zones: current-only, former-only, shared, neither. Destination
zones do not identify whether a unit came from a latent uniform/patch mixture
component. Resource inequality uses entropy/effective cells/HHI and actual
stocks. Dense exact uint8 snapshots/sidecars/stock ledgers remain unchanged.

Every recorded tick must satisfy, for each resource, initial+cumulative
regeneration−consumption=stock. Zone supply/stock sums must agree with the old
budgets and dense fields. Quantity bounds0..5, phase, shape, CRC and checksums
are verified. No complete agent/Q histories or dead Human objects are retained.

| Condition/mode | Food realized | Water realized | Mean non-full water cells | Mean water stock | Mean effective water cells |
|---|---|---|---|---|---|
| D0/A | 11550.7±84.7 | 11516.7±58.5 | 1155.71±3.85 | 709.83±31.14 | 298.24±9.82 |
| D0/B | 11449.3±95.5 | 11410.7±92.9 | 1145.88±3.66 | 806.68±9.18 | 320.78±5.68 |
| D0/C | 11416.0±102.3 | 11404.3±25.5 | 1144.93±3.31 | 821.10±32.79 | 326.50±8.25 |
| D1/A | 11555.7±77.8 | 11511.3±83.6 | 1155.68±5.45 | 711.25±21.85 | 300.71±6.53 |
| D1/B | 11442.7±89.2 | 11421.0±99.0 | 1146.95±4.13 | 818.73±8.03 | 328.87±9.18 |
| D1/C | 11412.3±99.5 | 11382.3±42.4 | 1143.22±2.22 | 843.84±29.69 | 331.64±12.66 |
| D2/A | 11459.7±116.9 | 11457.7±73.3 | 1150.34±2.08 | 774.62±20.48 | 315.80±10.27 |
| D2/B | 11456.3±52.3 | 11429.0±51.1 | 1147.49±5.95 | 831.04±89.23 | 333.63±25.34 |
| D2/C | 11391.3±43.6 | 11367.7±89.9 | 1141.48±5.57 | 847.13±21.90 | 332.46±4.28 |
| D3/A | 11492.0±62.5 | 11471.7±35.2 | 1151.59±1.95 | 736.13±21.98 | 299.57±4.35 |
| D3/B | 11432.7±79.7 | 11395.0±64.2 | 1144.09±7.08 | 848.56±51.71 | 331.76±11.94 |
| D3/C | 11409.3±71.9 | 11403.3±38.5 | 1144.99±7.30 | 858.23±74.45 | 337.87±17.78 |

All actual offers were realized; recipient rejection is0. Realized primary water
supply is close across modes but not equal: condition means span11,367.7–11,516.7
units, with non-full counts and original budget draws responding to saturation.
The small supply difference is a potential ecological confound, not erased by
normalizing acquisition. In D2, A/B/C mean decisions are231,034/275,859/281,991
while mean water acquisitions are11,698.7/11,639.0/11,580.3. Thus a nearly fixed
supply is distributed over substantially different exposure/cohort populations.

The no-consumption water audit gives18.1600/17.9050/17.7000/17.6625 realized
units/tick in D0/D1/D2/D3 (equal-seed descriptive means). Reset-empty gives the
same23.6425 water and24.0100 food units/tick in every condition, with identical
original budget RNG states **each tick**. Moving weights alone do not preserve
unconditional supply when full tiles change the eligible trial population.

Current/former zone stocks and actual supply destinations are retained for every
tick. Dense frames verify persistence rather than assuming old patch stocks
vanish; no unit is relocated by a scheduled change.

## Prespecified actual outcomes and denominators

**P1:** successful actual water units / all actual eligible living-agent
decisions, including terminal turns. Birth-tick newborns have no opportunity.
This is acquisition frequency, distinct from success conditional on an actual
drink attempt. Numerators, attempts with/without water, failures, all decisions,
actor counts and mean individual water/own-opportunities are saved separately.
Immediate reward, patch membership and nearby-water indicators are not
substitutes for actual `_execute` consumption. Equal-agent rates exclude
never-acting newborns but include actors with zero water.

**P2:** founder restricted mean survival through500. The original100 founders
are observed from0; actual deaths contribute their observed duration, survivors
are censored at500. Mean min(death time,500) identifies this fixed-cohort RMST.
Incomplete alive administrative follow-up cannot be used. Newborn censoring and
observed follow-up remain separate; no later death or true full lifespan is
invented. Final population also mixes births, mortality and cohort composition.

Secondary outcomes include actual death causes, water-rate Gini, mean observed
lifetime water (including censored lives), actual moves/blocked attempts,
water/moved-step, completed intervals since prior water/birth, water-rich
opportunities(pre-action origin quantity≥3), current/former patch proximity,
visible crowding and failed drinking. A failed drink with a visible individual
is a competition **proxy**, not proof that that neighbor consumed the water.

Origin sequences and individual histories must be unique/consecutive; an agent
acts once per living tick after birth. Pre/post positions remain separate.
Actual water success must match drink choice and positive pre-action origin
water; individual, aggregate and per-tick outcomes must agree. Original X and
social-token records are reused; no future endpoint is an agent feature.

Means±sampleSD, n=3 per condition/mode. Decision-weighted and equal-agent rates
have different denominators; neither is inferred from available water or reward.

| Condition/mode | Water/decision | Mean actor water/opportunity | Water/drink attempt | Founder RMST ticks | Final population | Dehydration deaths | Starvation deaths |
|---|---|---|---|---|---|---|---|
| D0/A | 0.046406±0.001095 | 0.033461±0.000807 | 0.33451±0.00368 | 279.21±1.40 | 808.0±45.1 | 840.0±16.6 | 278.3±13.2 |
| D0/B | 0.042254±0.001603 | 0.031633±0.000532 | 0.31477±0.00882 | 266.57±2.76 | 833.0±13.5 | 963.0±35.7 | 304.3±10.5 |
| D0/C | 0.042535±0.000836 | 0.031684±0.000560 | 0.31596±0.00337 | 256.21±18.59 | 837.7±29.7 | 924.7±24.4 | 298.7±18.9 |
| D1/A | 0.047564±0.002310 | 0.034268±0.000783 | 0.34066±0.01110 | 268.91±11.60 | 804.3±22.5 | 797.0±36.1 | 277.0±32.8 |
| D1/B | 0.042851±0.001088 | 0.031735±0.000691 | 0.31813±0.00554 | 267.75±5.49 | 831.0±8.2 | 918.7±4.9 | 317.3±12.5 |
| D1/C | 0.043138±0.000874 | 0.032682±0.000188 | 0.32093±0.00646 | 264.08±17.94 | 847.0±30.5 | 916.0±32.2 | 292.7±14.2 |
| D2/A | 0.050682±0.001728 | 0.035567±0.000801 | 0.35770±0.00865 | 273.47±6.48 | 801.7±28.7 | 725.7±20.1 | 228.3±3.5 |
| D2/B | 0.042257±0.001931 | 0.031767±0.000970 | 0.31455±0.01228 | 265.65±6.69 | 820.3±35.3 | 955.0±60.2 | 306.7±29.0 |
| D2/C | 0.041102±0.001407 | 0.030876±0.000677 | 0.30751±0.00772 | 275.47±14.48 | 822.7±7.5 | 972.7±41.4 | 318.7±22.4 |
| D3/A | 0.047721±0.002010 | 0.033999±0.000760 | 0.34107±0.00957 | 265.53±4.59 | 802.3±24.0 | 807.3±42.8 | 269.7±26.6 |
| D3/B | 0.043116±0.000582 | 0.031956±0.000365 | 0.31946±0.00499 | 265.08±5.87 | 835.0±30.2 | 927.0±33.8 | 289.7±20.6 |
| D3/C | 0.042164±0.002071 | 0.031313±0.001043 | 0.31542±0.01598 | 266.96±9.50 | 851.3±28.0 | 928.7±72.5 | 306.7±44.4 |

B and C have lower actual water/decision and lower equal-agent water rates than
A in **every seed in all four conditions** (12/12 paired ecological seed cases
for each contrast). Attempt-conditioned success is also lower in every condition
mean, but the saved attempt/eligible/failure columns remain separate denominators.
This is a negative acquisition result for the implemented total mode intervention,
not proof that social information is intrinsically useless.

Final B/C population means exceed A in every condition, but individual water
rates are lower and founder survival is mixed under dynamics. For example D2
C−A has+21 final individuals but−0.009580 water/decision and only+2.00 mean
founder RMST ticks, with the latter reversing in one seed. Births/deaths and
energy deaths remain in raw tables; dehydration dominates starvation in all
condition means. More population is not evidence of individual benefit.

Observed water-rate Gini is about.545–.565 in A and.518–.542 in B/C; a lower
inequality index coexists with lower mean access. Mean observed water per life
is5.29–5.74 in A,4.79–4.89 in B and4.67–4.90 in C. Living/censored individuals
remain in those observed totals; these are not completed-lifetime fitness.

Per-seed primary values (raw attempt/failure counts, actor n and all secondary
metrics are in `primary/runs.csv`):

| Condition/mode | Seed | Decisions | Actual water | Water/decision | Equal-actor water rate | Founder RMST | Population |
|---|---|---|---|---|---|---|---|
| D0/A | 30 | 246158 | 11709 | 0.047567 | 0.033925 | 279.73 | 785 |
| D0/A | 31 | 255372 | 11813 | 0.046258 | 0.033927 | 280.27 | 779 |
| D0/A | 32 | 259467 | 11778 | 0.045393 | 0.032529 | 277.62 | 860 |
| D0/B | 30 | 261797 | 11524 | 0.044019 | 0.032247 | 263.59 | 818 |
| D0/B | 31 | 278086 | 11639 | 0.041854 | 0.031320 | 269.05 | 844 |
| D0/B | 32 | 286290 | 11706 | 0.040889 | 0.031331 | 267.07 | 837 |
| D0/C | 30 | 268631 | 11641 | 0.043335 | 0.032324 | 261.08 | 820 |
| D0/C | 31 | 277988 | 11583 | 0.041667 | 0.031446 | 271.88 | 821 |
| D0/C | 32 | 273955 | 11671 | 0.042602 | 0.031282 | 235.67 | 872 |
| D1/A | 30 | 233854 | 11709 | 0.050070 | 0.035090 | 263.20 | 804 |
| D1/A | 31 | 259975 | 11834 | 0.045520 | 0.034184 | 282.25 | 782 |
| D1/A | 32 | 250775 | 11812 | 0.047102 | 0.033531 | 261.27 | 827 |
| D1/B | 30 | 262353 | 11566 | 0.044086 | 0.032516 | 263.54 | 833 |
| D1/B | 31 | 278558 | 11709 | 0.042034 | 0.031487 | 273.96 | 838 |
| D1/B | 32 | 274902 | 11665 | 0.042433 | 0.031202 | 265.74 | 822 |
| D1/C | 30 | 273128 | 11633 | 0.042592 | 0.032544 | 269.11 | 868 |
| D1/C | 31 | 273505 | 11672 | 0.042676 | 0.032896 | 278.97 | 861 |
| D1/C | 32 | 262718 | 11598 | 0.044146 | 0.032605 | 244.16 | 812 |
| D2/A | 30 | 223129 | 11601 | 0.051992 | 0.036422 | 271.26 | 769 |
| D2/A | 31 | 241322 | 11758 | 0.048723 | 0.034833 | 280.77 | 813 |
| D2/A | 32 | 228652 | 11737 | 0.051331 | 0.035447 | 268.38 | 823 |
| D2/B | 30 | 274453 | 11595 | 0.042248 | 0.030959 | 273.10 | 815 |
| D2/B | 31 | 290546 | 11718 | 0.040331 | 0.031500 | 263.70 | 788 |
| D2/B | 32 | 262579 | 11604 | 0.044192 | 0.032843 | 260.15 | 858 |
| D2/C | 30 | 278775 | 11453 | 0.041083 | 0.030498 | 272.27 | 815 |
| D2/C | 31 | 294374 | 11688 | 0.039705 | 0.030472 | 291.28 | 823 |
| D2/C | 32 | 272823 | 11600 | 0.042518 | 0.031658 | 262.86 | 830 |
| D3/A | 30 | 233920 | 11704 | 0.050034 | 0.034867 | 261.32 | 830 |
| D3/A | 31 | 253446 | 11758 | 0.046393 | 0.033676 | 270.42 | 790 |
| D3/A | 32 | 251297 | 11745 | 0.046738 | 0.033453 | 264.86 | 787 |
| D3/B | 30 | 272342 | 11606 | 0.042616 | 0.031804 | 271.52 | 803 |
| D3/B | 31 | 272769 | 11723 | 0.042978 | 0.031692 | 260.04 | 839 |
| D3/B | 32 | 264836 | 11588 | 0.043755 | 0.032373 | 263.68 | 863 |
| D3/C | 30 | 292418 | 11648 | 0.039833 | 0.030275 | 264.83 | 823 |
| D3/C | 31 | 272070 | 11662 | 0.042864 | 0.032360 | 277.34 | 852 |
| D3/C | 32 | 264028 | 11563 | 0.043795 | 0.031304 | 258.70 | 879 |

## Paired ecological-seed comparisons

Every run contributes one observation. Within each temporal condition compute
B−A, C−A and C−B on matched seed IDs, retaining every seed value and numerator/
exposure. Report equal-seed mean, sampleSD(ddof1), min, max, n and sign counts.
Interaction is the dynamic social-mode contrast minus its D0 counterpart for
the same seed. It does not assume monotonicity with movement speed.

Three ecological seeds, not millions of decisions or repeated transitions,
determine independent replication. No decision-level significance tests or
confidence intervals are used. A/B/C share exogenous initialization/schedules,
not identical later trajectories. Their contrasts include policy/state-space
intervention, population/cohort selection, consumption, crowding, saturation and
future supply feedback; they are not isolated information-content effects.

For primary acquisition, differences below are per1000 decisions for readable
units (CSV retains unscaled rates). Founder differences are ticks. Every
numerical primary cell has n=3, missing=0. Raw differences are ordered seed30/31/32.
Positive means greater acquisition or longer founder survival.

| Condition | Contrast | Δwater/1000, mean±SD | Raw Δwater/1000 | ΔRMST mean±SD | Raw ΔRMST ticks | RMST positive seeds |
|---|---|---|---|---|---|---|
| D0 | B-A | -4.152±0.526 | -3.548/-4.404/-4.504 | -12.64±3.05 | -16.14/-11.22/-10.55 | 0/3 |
| D0 | C-A | -3.871±0.953 | -4.232/-4.591/-2.791 | -23.00±17.20 | -18.65/-8.39/-41.95 | 0/3 |
| D0 | C-B | +0.281±1.265 | -0.684/-0.187/+1.713 | -10.36±18.42 | -2.51/+2.83/-31.40 | 1/3 |
| D1 | B-A | -4.713±1.250 | -5.984/-3.485/-4.669 | -1.16±6.51 | +0.34/-8.29/+4.47 | 2/3 |
| D1 | C-A | -4.426±2.644 | -7.478/-2.844/-2.956 | -4.83±11.59 | +5.91/-3.28/-17.11 | 1/3 |
| D1 | C-B | +0.287±1.633 | -1.494/+0.641/+1.713 | -3.67±15.52 | +5.57/+5.01/-21.58 | 2/3 |
| D2 | B-A | -8.425±1.303 | -9.745/-8.392/-7.139 | -7.82±9.46 | +1.84/-17.07/-8.23 | 1/3 |
| D2 | C-A | -9.580±1.155 | -10.909/-9.019/-8.813 | +2.00±8.06 | +1.01/+10.51/-5.52 | 2/3 |
| D2 | C-B | -1.155±0.524 | -1.164/-0.626/-1.674 | +9.82±15.48 | -0.83/+27.58/+2.71 | 2/3 |
| D3 | B-A | -4.605±2.446 | -7.419/-3.415/-2.982 | -0.45±10.31 | +10.20/-10.38/-1.18 | 1/3 |
| D3 | C-A | -5.557±4.032 | -10.201/-3.529/-2.943 | +1.42±6.79 | +3.51/+6.92/-6.16 | 2/3 |
| D3 | C-B | -0.952±1.587 | -2.782/-0.114/+0.039 | +1.88±13.38 | -6.69/+17.30/-4.98 | 1/3 |

D0 B−A and C−A founder survival are lower in all three seeds. Under moving
conditions B−A mean RMST remains negative; its seed signs are mixed. C−A means
are−4.83(D1),+2.00(D2),+1.42(D3), also with mixed signs. No moving condition has
an all-three-seed positive founder advantage. C−B has a positive mean RMST in
D2/D3, but variable signs and lower water acquisition; it is not a consistent
additional ecological benefit. D1 equal-agent C−B water rate improves in3/3
seeds, while its decision-weighted gain is tiny/mixed and founder mean worsens.

Changes in B−A/C−A relative to static D0 (difference of paired contrasts):

| Dynamic−D0 | Social contrast | ΔΔwater/1000 | ΔΔRMST ticks | RMST interaction positive seeds |
|---|---|---|---|---|
| D1 | B-A | -0.561±1.712 | +11.48±7.44 | 3/3 |
| D1 | C-A | -0.554±2.519 | +18.17±11.31 | 3/3 |
| D2 | B-A | -4.273±1.798 | +4.82±12.11 | 2/3 |
| D2 | C-A | -5.709±1.157 | +25.00±9.91 | 3/3 |
| D3 | B-A | -0.453±2.972 | +12.18±12.98 | 3/3 |
| D3 | C-A | -1.686±3.758 | +24.42±10.43 | 3/3 |

The C−A survival penalty relative to D0 becomes smaller in **all three seeds**
for every moving condition; B−A has that direction in all3 seeds in D1/D3.
This positive interaction must not be hidden, but it does not mean C/B exceeds A
within those moving conditions. Acquisition contrasts do not improve monotonically
with speed; D2 produces the largest negative social-mode acquisition differences.
All individual seed effects, sampleSD/min/max/n, signs, exposures and missingness
are saved in the paired and interaction CSVs.

## Patch tracking, persistence and bounded recovery

Diagnostic distance is Chebyshev distance to the current/previous patch union's
footprint, `max(0,min center distance−radius)`. Zero means inside. Former means
the immediately preceding epoch and is NA before the first change and in D0.
Movement toward/away compares actual pre/post positions against that same
frozen geometry, with successful moved actors as denominator. Patch movement,
individual movement, leftover resource stocks and social clustering are
separate measurements. Neither proximity nor progress identifies intent.

For each transition t and interval I the non-overlapping windows are:

| Window | Calendar ticks |
|---|---|
| Before | t−10 … t−1 |
| Immediate | t … t+4 |
| Intermediate | t+5 … t+14 |
| Late | t+I−10 … t+I−1 |

Each row retains actual ticks, actors, decisions, water/attempt/failure/movement
counts, current/former distances, water availability, visible crowding, B/RD
fractions, Q events and vocal choices/hearing. Completed water intervals are
classified by their successful acquisition endpoint; some start before the
window, and uncompleted death/end intervals never become acquisitions. These
intervals are descriptive search proxies, not demonstrated search intent.

Full-window metrics require every requested tick and positive exposure. Partial
end windows retain observed counts but qualified rates are NA. Equal-event
means are formed within seed, then equal-seed summaries; event counts and
exposures accompany them. Late/before windows from adjacent transitions can
overlap and do not create independent replications.

Recovery uses a prior10-tick water/decision baseline and rolling5-tick blocks,
at least50 decisions per baseline/block. A block reaching90% of baseline ends
at a measured offset≤24. The first block already meeting it is
`no_detectable_drop`, lag0, not evidence of learned adaptation. Otherwise the
first qualifying block-end offset is `recovered`; complete25-tick failure is
`no_recovery_by_bound` with latency NA. Baseline0, insufficient exposure and
administrative boundaries remain explicit unavailable statuses. Mean observed
lag is selected to measurable events, not mean time-to-recovery of all changes.

| Condition/mode | Current footprint distance | Toward/current moved step | Steps/completed water interval | Origin water≥3 fraction |
|---|---|---|---|---|
| D0/A | 2.7372±0.5379 | 0.14394±0.00787 | 6.060±0.297 | 0.04989±0.00354 |
| D0/B | 2.9331±0.7956 | 0.14567±0.01495 | 6.680±0.432 | 0.06239±0.00578 |
| D0/C | 2.9276±0.7089 | 0.14893±0.00945 | 6.710±0.271 | 0.06368±0.00321 |
| D1/A | 2.8250±0.7771 | 0.14122±0.01041 | 5.964±0.457 | 0.04900±0.00587 |
| D1/B | 2.9409±0.5823 | 0.14329±0.00730 | 6.563±0.370 | 0.06121±0.00295 |
| D1/C | 3.0728±0.7826 | 0.14564±0.00832 | 6.550±0.223 | 0.06426±0.00072 |
| D2/A | 3.0582±0.6604 | 0.14761±0.01392 | 5.548±0.219 | 0.05311±0.00590 |
| D2/B | 2.9251±0.5162 | 0.14539±0.01067 | 6.602±0.380 | 0.06082±0.00786 |
| D2/C | 3.0813±0.6071 | 0.14663±0.01134 | 6.771±0.339 | 0.06121±0.00362 |
| D3/A | 3.0374±0.4108 | 0.14841±0.01284 | 5.836±0.265 | 0.04962±0.00311 |
| D3/B | 3.0571±0.3597 | 0.15071±0.01147 | 6.459±0.035 | 0.06294±0.00284 |
| D3/C | 2.8518±0.2245 | 0.14815±0.00928 | 6.670±0.231 | 0.06084±0.00871 |

No consistent social tracking advantage appears. D1 C−A has greater toward-patch
movement in all3 seeds(+.00442 mean), yet is farther from productive footprints
in all3(+.24777 cells). D3 C is closer in2/3 seeds(−.18564 mean) but has mixed
movement-progress differences. Being farther away changes the opportunity to
move toward a footprint; these measures are neither interchangeable nor proof
of socially motivated navigation. More rich-water observations in B/C also do
not translate into greater actual acquisition.

There are315 recorded patch-change events across primary runs (5/10/20 per
D1/D2/D3 run), not315 independent replications. Recovery statuses total216
`no_detectable_drop`,61 `recovered`,11 `no_recovery_by_bound`,27 administrative
endpoints at500, and0 other unavailable cases. Thus216/288 complete-followup
changes(75%) have no initial5-tick drop under the frozen90% rule. Productivity
changes are real, but the acquisition challenge is often buffered. Recovery
status is not a cognition classifier.

Counts below sum the three seeds for transparency; their inferential n remains3.
Mean observed lag first averages measurable events within seed, then seeds:

| Condition/mode | Events | No drop | Recovered | Not recovered≤24 | Admin unavailable | Selected observed lag mean±SD |
|---|---|---|---|---|---|---|
| D1/A | 15 | 7 | 3 | 2 | 3 | 4.167±5.204 |
| D1/B | 15 | 9 | 3 | 0 | 3 | 1.833±2.184 |
| D1/C | 15 | 6 | 5 | 1 | 3 | 5.806±1.131 |
| D2/A | 30 | 20 | 5 | 2 | 3 | 1.454±0.478 |
| D2/B | 30 | 20 | 7 | 0 | 3 | 2.037±1.264 |
| D2/C | 30 | 22 | 4 | 1 | 3 | 1.222±1.419 |
| D3/A | 60 | 49 | 6 | 2 | 3 | 0.802±0.106 |
| D3/B | 60 | 42 | 14 | 1 | 3 | 2.215±1.922 |
| D3/C | 60 | 41 | 14 | 2 | 3 | 2.197±0.987 |

Observed-lag comparisons are conditional on measurability and include no-drop0;
A has a lower mean selected lag than B/C in D3, while other conditions vary.
No robust social reduction in recovery time is established. Long D1 late windows
also occur90–99 ticks after transition, versus15–24 in D3; general demographic
nonstationarity remains a time/window confound.

The frozen `transition_seed_summary.csv` preserves all independently complete
windows. At the final transition500 only before is complete. After analysis,
the cross-window **display** was therefore qualified to the outcome-independent
intersection of events with all four windows complete:4/9/19 events per seed in
D1/D2/D3. The added `transition_paired_window_seed_summary.csv` and final plots
use that same event set across windows. Original summaries/figures are preserved.
This is a transparent post-analysis availability qualification, not a new
confirmatory result, altered window or changed recovery definition. Primary
P1/P2 and all frozen analysis tables remain byte-unchanged.

## Unchanged social memory, Q and vocal diagnostics

The C suffix is the **current coarse direction to a currently visible
individual already present in memory before this observation commits**. It does
not remember resource locations, patch IDs, others' discoveries or outcomes.
Its direction is not an old stored resource heading. A poor C result cannot be
assigned to stale resource directions that this implementation never stores.
Familiarity selection, retention, extra state dimensions and learning-history
differences remain candidate limitations, not established causes.

Physical Q diagnostics retain first-agent-state fraction, lifetime visits,
actual TD updates, occupancy, evictions and action distributions. Read-only
trained retained-row probes require≥2 or≥5 visits and≥1 actual TD update. The
existing all-social probe holds original X fixed; new memory-only probes in C
hold X/B fixed and vary only remembered direction. Unvisited zero priors are
not fabricated controls. Supported rows/groups/pairs/agents accompany policy
total variation. No memory-only comparison exists for A/B.

Vocal Q/rewards/timing are unchanged. Actual emission, arbitrary signal-choice
counts, identified hearing, masking and retained vocal occupancy are saved,
including complete transition windows. Changes in these diagnostics do not
establish intentional communication, shared meaning or language.

| Condition/mode | First-state fraction | Mean state visits | Mean physical Q rows | Evictions | Emission/decision | Identified/decision | Masked/decision | Final vocal Q rows |
|---|---|---|---|---|---|---|---|---|
| D0/A | 0.64893±0.01426 | 1.5415±0.0343 | 50.51±0.74 | 44.3±34.4 | 0.94112±0.00087 | 0.27276±0.01605 | 0.72685±0.01605 | 59.64±0.76 |
| D0/B | 0.74609±0.01081 | 1.3405±0.0196 | 58.08±1.67 | 435.7±232.7 | 0.94135±0.00023 | 0.27683±0.00886 | 0.72281±0.00885 | 57.19±3.26 |
| D0/C | 0.76422±0.01049 | 1.3087±0.0179 | 59.43±1.45 | 547.0±230.9 | 0.94121±0.00052 | 0.27875±0.01313 | 0.72088±0.01312 | 57.37±1.88 |
| D1/A | 0.64947±0.01447 | 1.5402±0.0343 | 50.14±1.19 | 12.0±10.4 | 0.94062±0.00055 | 0.27547±0.01692 | 0.72412±0.01691 | 59.08±2.59 |
| D1/B | 0.74497±0.01265 | 1.3426±0.0227 | 58.06±2.15 | 539.7±251.7 | 0.94100±0.00041 | 0.27233±0.01615 | 0.72730±0.01614 | 56.94±2.54 |
| D1/C | 0.76200±0.00816 | 1.3124±0.0140 | 59.46±1.61 | 659.0±489.3 | 0.94164±0.00069 | 0.27293±0.01564 | 0.72670±0.01563 | 57.25±1.39 |
| D2/A | 0.63846±0.01473 | 1.5668±0.0358 | 49.61±1.24 | 20.7±26.1 | 0.94121±0.00064 | 0.27043±0.00414 | 0.72914±0.00412 | 58.37±1.09 |
| D2/B | 0.74815±0.00895 | 1.3368±0.0159 | 58.16±0.92 | 548.0±69.0 | 0.94121±0.00049 | 0.27976±0.00479 | 0.71987±0.00478 | 58.48±2.25 |
| D2/C | 0.76564±0.00971 | 1.3062±0.0165 | 59.99±1.71 | 736.3±198.5 | 0.94102±0.00059 | 0.27201±0.00430 | 0.72764±0.00429 | 57.18±1.76 |
| D3/A | 0.64303±0.01153 | 1.5555±0.0282 | 49.21±0.71 | 27.7±15.3 | 0.94120±0.00031 | 0.26617±0.01237 | 0.73342±0.01238 | 57.79±1.92 |
| D3/B | 0.74084±0.00058 | 1.3498±0.0011 | 58.45±0.97 | 705.3±160.5 | 0.94143±0.00042 | 0.27326±0.00942 | 0.72637±0.00942 | 57.97±0.85 |
| D3/C | 0.76388±0.00407 | 1.3091±0.0070 | 59.71±0.46 | 660.7±241.4 | 0.94116±0.00016 | 0.27007±0.00816 | 0.72956±0.00816 | 57.30±0.70 |

Novelty remains high: approximately.638–.649 A,.741–.748 B,.762–.766 C, with
only1.31–1.57 mean visits. Faster changes do **not** cause a monotonic novelty
increase. Most historical states have one visit (~.737–.742 A,.794–.799 B,
.815–.817 C). Extra input dimensions continue to fragment exact-state experience;
this is a plausible limitation, not a causally isolated explanation of losses.
Occupancy averages49–60 rows rather than every agent filling256.

At final≥2-visit/≥1-update supported probes, equal-seed policy TV means are:

| Condition | B all-social TV | C all-social TV | C memory-only TV | C memory pairs range | C memory supported agents range |
|---|---|---|---|---|---|
| D0 | 0.42257±0.01529 | 0.41476±0.01684 | 0.39112±0.00643 | 19–46 | 14–39 |
| D1 | 0.42084±0.01289 | 0.42312±0.01937 | 0.37036±0.06234 | 20–37 | 19–31 |
| D2 | 0.41882±0.01860 | 0.42695±0.00941 | 0.38123±0.01220 | 36–50 | 29–43 |
| D3 | 0.42326±0.02650 | 0.41844±0.02468 | 0.37593±0.04436 | 33–50 | 31–44 |

The memory-only comparison has far fewer supported pairs than all-social probes.
Policy dependence exists on selected trained retained rows, but does not
establish useful action choice. Visit/update/retention histories are not randomized
counterfactuals. Per-action distributions and≥5-visit support are also saved.

Emission remains around.941 per decision, identified hearing roughly.266–.280,
masking.720–.733, final living vocal rows about57–60. Signal-choice distributions
and matched-event transition exposures are retained. These are modest ecological
changes in the unchanged vocal learner, not evidence of intentional communication
or meaning. No new reward or vocal-learning mechanism was introduced.

## Verification, performance and files

Baseline681 tests passed; the implementation suite passed707 tests(681 original
unchanged+26 new) in97.362s. New tests cover schedules/config validation,
reflection/bounds, mode/agent/consumption independence, dedicated RNG, transition
timing, no teleportation, positive normalized weights, conditional supply,
static full-state controls, observer/dense purity, actual acquisition/eligibility,
censoring, window boundaries/missingness, recovery, equal-seed pairing/SD,
exclusive output, frozen plans/gates and historical artifact protection.

The final audit checks protected hashes, frozen sources/schedules/gates,
instrumentation repeats, archived whole-state compatibility, all recorded
food/water budgets and dense frames, actual origins/lives, paired arithmetic,
NA handling, test logs and output/figure checksums. Source hashes and experiment
completion are recorded rather than inferred from population equality.

The final full suite passed**707 tests in96.881s**.
The completed audit verified**5,875 protected originals**,
6 complete archived static controls,2 dynamic on/off controls and2 byte-exact
repeated recordings. All**21,586 dense frames** across66 observed
runs passed both mass balances and bounds. The36 primary cases alone contain
18,036 frames(tick0..500). All40 frozen scientific sources/parameters are unchanged
from preregistration; initial bodies/RNG and A/B/C schedules are matched.

The first renderer stopped on a caption-helper argument mismatch. Its original
source, failure log and10 completed PNGs were preserved; the signature-only
repair reproduced all10 PNGs byte-for-byte. The subsequent matched-event display
qualification is explained above. Visual QA added missing mode legends to the
lag/policy plots; pre-QA versions are also retained. None changes the simulation,
original analysis receipt or frozen scientific code. Final20 PNGs are180dpi;
representative effects, transition and policy/lag figures were visually checked.
Correction/QA notes and hashes accompany the delivered figures.

Measured costs (decimal MB, process cumulative high-water RSS):

| Phase | Cases | Logged wall seconds | CPU seconds | Largest process RSS MB |
|---|---|---|---|---|
| calibration | 8 | 64.89 | 64.86 | 257.0 |
| pilot | 12 | 39.65 | 39.63 | 184.2 |
| primary | 36 | 3075.75 | 3074.36 | 624.2 |
| Primary analysis | 36 inputs | 17.23 | 17.12 | 922.4 |
| Final rendering | 20 PNGs | 5.04 | not separately measured | 394.5 |

Validation took28.50s for12 short controls. Primary case-wall
sum is not elapsed end-to-end time: three existing independent seed CLI processes
ran concurrently. RSS is process high-water, not incremental allocation per case.
Full diagnostics/fingerprints contribute overhead; this is not a million-tick
performance benchmark. No multiprocessing framework or new dependency was added.

Primary dense snapshots occupy4,421,263 bytes; the17 primary diagnostic streams
occupy763,039,529 bytes. New data are about809 MB, analysis about65 MB including
preserved rendering drafts; the final manifest records exact totals. Only one
case's detailed decision history is processed at a time; aggregated windows,
scalar life rows and compact dense cubes are retained for reporting. No old
archive or complete Q-table history was copied.

Existing files changed: `simulation/simulation.py`, README and `.gitignore`.
Added files:

```text
world/dynamic_resources.py
simulation/dynamic_resource_observer.py
experiments/dynamic_resource_design.json
experiments/dynamic_resource_study.py
experiments/dynamic_resource_metrics.py
experiments/dynamic_resource_analysis.py
experiments/dynamic_resource_reporting.py
experiments/dynamic_resource_verify.py
tests/test_dynamic_resources.py
docs/dynamic_resource_patches_v083.md
```

`data/dynamic_resource_v083/` contains the original inventory/baseline tests,
preregistration, schedules, software versions, validation/calibration/pilot/
primary recordings, dense grids/sidecars, resource-only audit, reviews and logs.
`analysis/dynamic_resource_v083/` contains gates, raw run/seed summaries,
individual outcomes and water intervals, resource/population/tracking series,
transition/recovery tables, paired and interaction effects, Q/vocal diagnostics,
PNG figures, verification and final manifest. Generated artifacts follow the
repository's git-ignore convention and remain saved locally. Old archives are
neither overwritten nor duplicated.

## Reproduction and limitations

README gives the exclusive-destination staged workflow. Use Python3.11+ and the
existing optional numpy/pandas/matplotlib analysis environment; simulation and
observers are standard-library-only. Source schedules/outcomes/gates freeze
before validation and new seeds. A failed stage stops progression. Primary
`--seeds 30` /31 /32 permits independent existing CLI processes writing disjoint
case files, not a multiprocessing framework. Use fresh roots and do not rerun
over completed cases. Model/source hashes must match the saved release.
Historical frozen receipts intentionally retain their historical source hashes;
rechecking such a source freeze requires its recorded commit, while the new
static trajectory controls verify compatibility with the current constructor.

Only three independent primary seeds limit certainty. Actual acquisition and
founder survival differ from prediction accuracy; equal-agent, decision-weighted
and attempt-conditioned outcomes answer different questions. Censored newborn
lives, cohort composition, age/evolution and resource/population feedback remain.
Footprint distances compress direction inside large patches; old resource
persistence/background can buffer changes. Visible counts depend on inherited
perception; they are not fixed-radius global density. The recovery proxy can
show no drop without any adaptive tracking. Retained Q comparisons are selected
observational histories. No capacity/exploration/memory control was added to
identify a unique cognitive mechanism.

## Answers and next research step

* **Q1 — Temporal variation:** yes, exogenous productivity moves on5/10/20
  transitions per500-tick run, with recorded nonzero weight TV and changing
  resource distributions. Existing stocks persist.75% of fully followed changes
  show no initial acquisition drop, so changing weights is not proof of a strong
  repeated search challenge.
* **Q2 — Actual water acquisition:** no benefit in this study. B−A and C−A are
  negative in all12 matched condition/seed cases for both decision-weighted and
  equal-agent water rates. This concerns the implemented total mode intervention.
* **Q3 — Founder survival:** no consistent within-condition social advantage.
  Dynamic means approach or slightly exceed A in some C cases, with mixed seed
  signs. The C−A survival difference improves relative to its negative static
  D0 baseline in3/3 seeds for every dynamic condition; that interaction does not
  establish C>A within the condition.
* **Q4 — Additional memory:** not consistently beneficial. D1 equal-agent water
  gains and D2/D3 mean founder gains coexist with mixed signs/other outcomes;
  D2 C−B water acquisition is lower in3/3 seeds. No general memory benefit follows.
* **Q5 — Tracking:** direction/proximity/recovery diagnostics are mixed, with
  no reliable cross-condition social improvement. Being closer, moving toward,
  recovering acquisition and social motivation are distinct measurements.
* **Q6 — Fragmentation:** remains pronounced, especially B/C, with few visits
  and scarce memory-only matched rows. It is a plausible learning constraint,
  not an experimentally identified cause; faster ecology does not monotonically
  increase novelty.
* **Q7 — Vocal change:** small exposure/masking/occupancy differences and full
  arbitrary-choice distributions are observed. No communication or shared
  semantics is demonstrated.
* **Q8 — Next:** prioritize a separate preregistered test of **state reuse and
  generalization** under this unchanged ecology, keeping capacity256 and no
  social reward. Determine whether a generic representation can learn reusable
  action values before attributing failure to absent social information. Resource
  persistence is a second unresolved ecological limitation; a future turnover
  intervention would need its own exogenous rule and mass-balance design. Neither
  new controller nor ecological rule is implemented or automatically launched.

The main result is a bounded negative/mixed ecological finding rather than a
failure to produce a positive effect. Predictive cues, retained Q dependence,
actual acquisition, founder survival, population growth and cooperation remain
separate levels of evidence. These36 runs do not establish cooperation,
communication, language or civilization.

No signal meanings, social rewards, attraction, cooperation or new learning
mechanisms were introduced. No predictive model search, extra primary seed or
1000-tick experiment was run. Any next experiment requires a separate design;
the present bounded ecological study stops after its report and verification.
