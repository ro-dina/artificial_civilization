# State reuse and ecological performance in v0.8.4

## Research question

Can sharing Physical Q estimates across existing social contexts improve
experience reuse and ecological performance within the same row budget? The
prespecified hypothesis was that sharing would expose earlier physical
experience at new full social states. The experiment compares water
acquisition and founder survival separately and allows gains, losses, or
small effects. The A condition controls implementation equivalence because
there is no social suffix to share across.

v0.8.0 established that spatial localization and supply affect resource access
and population. v0.8.1 found future water variation but sparse exact labels
and insufficient conditional support. v0.8.2 found predictive gains from
social observations in E2 with dense future snapshots. v0.8.3 changed the
geography of regeneration and found lower B/C water acquisition across all
12 matched condition–seed cases, with mixed founder survival and mean
exact-state visits around 1.31–1.57. Those are historical findings. The
current study evaluates a learning architecture on new ecological seeds.

## Physical Q representations

Q0 retains the v0.8.3 exact key `(X, Z)`. X contains need bins, nearest
visible food and water directions, and the established auditory feature. Z
is empty in A, the existing visible token in B, and that token plus the
existing remembered direction in C. A new row starts with all action values
zero. A least recently used row is evicted before a new row would exceed
256. Reading a value for the next-state target leaves recency unchanged.
Selection and updates touch the corresponding row. The existing epsilon
greedy procedure uses epsilon 0.2 and the original seeded tie breaking.

Q1 evaluates

```text
Q(X,Z,a) = base(X,a) + residual(X,Z,a)
target = r + gamma * max_a' Q(X_next,Z_next,a')    [nonterminal]
target = r                                      [terminal]
delta = target - Q(X,Z,a)
A:   base += alpha * delta
B/C: base += 0.5 * alpha * delta
     residual += 0.5 * alpha * delta
```

Alpha is 0.2 and gamma is 0.9. Each B/C component receives half the
correction. The sum at the updated action changes by alpha times delta up to
floating-point rounding, and the base change also affects other Z values for
that X. Thus the same-point correction scale is preserved while learning
across contexts differs. X and Z come from the existing encoder. The scalar
reward is the actual physiological reward shared by the Physical and Vocal
heads. A surviving pending transition waits for the next real decision, and
its next-state estimate is read before updating the previous row. A terminal
outcome updates immediately. An administratively censored final transition
remains pending with its actual reward.

The capacity unit is one state row containing the full existing physical
action vector. The tagged base and residual rows share **one** OrderedDict
and LRU order. Selection and updates touch base first and residual second.
Eviction removes one oldest row, with deterministic order and independent
eviction across components. A residual can outlive its base and vice versa.
Reads treat a missing component as zero. Allocation recreates it at zero.
If inserting a missing base removes the oldest residual, the following
residual touch recreates that row at zero as well. This policy makes pressure
on the shared budget visible in the component eviction counts. The observer
keeps separate diagnostics outside the learner and drops individual history
on death. Both Q0 and Q1 use the existing separate Vocal Q table and decision
path. Physical and vocal actions and physiological reward retain their
original definitions.

## Preregistered experiment and verification

Baseline commit `010c2f2e41fc4ab7b606c7efecc01ed2a3162419` passed 707 tests
before the edits. The inventory records 7,454 paths. The protocol freezes
the architecture, 0.5 residual split, definitions, gates, seed sets, and
ecology schedules in `data/state_generalization_v084/preregistration.json`.
Its 51 scientific source hashes are checked before staged execution.

E2 is the original static localized ecology. D2 uses the archived v0.8.3
schedule generator, four radius-four shared patches, 50-tick transitions and
two-cell reflected cardinal moves. Normal supply and localization strength
0.75 apply to both. All 6 architecture–mode cases for a seed and ecology share
the original initialization, exogenous schedule and initial private RNGs.
Mode A reads X. B adds visible social perception. C adds the existing
remembered direction. Passive social memory is configured identically in
all modes with capacity 32 and default formation/eviction.

Synthetic tests verify update allocation, next-observation bootstrap,
zero initialization, row eviction and terminal/pending semantics. Six Q0
historical controls compare E2 seed 0 and D2 seed 35 for all A/B/C modes at
100 ticks. The archived fingerprints and actions match exactly, including
world and bodies, Q values and LRU, pending transitions, statistics and
named RNGs. Three Q1 D2 cases at 30 ticks compare observation disabled,
enabled, and a repeated recording, with identical state and action
fingerprints. The repeated recording streams match byte for byte.

The calibration used the two registered ecologies and both architectures in
A only, seeds 43 and 44 for 100 ticks, eight cases. The control actions and
statistics matched exactly between Q0 and Q1 for each matched A run. The
100-tick pilot crossed all 12 combinations with seed 45. Both gates passed.
The gates check finite values, the 256-row budget, pending transitions,
matching initial state and schedule, actual decisions and life records,
resource balances, runtime, memory, and complete follow-up. Acceptance uses
technical criteria.

The primary experiment is 36 cases at 500 ticks over two ecologies, two
architectures, three modes and the new seeds 40, 41 and 42. Each condition
thus has three independent replicates. Paired contrasts match by seed. The
interaction subtracts the Q0 B−A from the Q1 B−A, and similarly for C−B.
All raw pairs retain water numerators, decision and actor counts, drink
attempt counts, and founder cohort sizes. Summaries use equal-seed means,
sample SD, min, max, n, signs and missingness.

All 36 primary runs reached tick 500 with living populations. The recordings
contain 9,029,759 decisions and 419,748 actual water units. These counts
describe exposure. The independent replicate remains the ecological seed.

## Actual water and founder survival

Means ± sample SD over three ecological seeds per row. Acquisition rates in the first two columns use 1,000 decision units.

| Condition | Water / 1,000 decisions | Equal-agent water / 1,000 | Drink success % | Founder restricted survival | Final population |
| --- | --- | --- | --- | --- | --- |
| E2/Q0/A | 48.693 ± 4.664 | 33.917 ± 2.219 | 34.53 ± 2.47 | 282.68 ± 7.91 | 853.7 ± 15.9 |
| E2/Q0/B | 42.079 ± 2.058 | 31.397 ± 0.693 | 31.19 ± 1.41 | 262.25 ± 10.53 | 814.3 ± 32.5 |
| E2/Q0/C | 42.372 ± 0.997 | 32.106 ± 0.790 | 31.62 ± 0.67 | 266.47 ± 8.91 | 803.3 ± 37.8 |
| E2/Q1/A | 48.693 ± 4.664 | 33.917 ± 2.219 | 34.53 ± 2.47 | 282.68 ± 7.91 | 853.7 ± 15.9 |
| E2/Q1/B | 48.296 ± 3.155 | 34.118 ± 1.964 | 34.40 ± 1.75 | 276.23 ± 7.56 | 830.3 ± 33.2 |
| E2/Q1/C | 47.530 ± 1.769 | 33.176 ± 0.203 | 33.99 ± 1.18 | 275.93 ± 11.56 | 838.7 ± 15.6 |
| D2/Q0/A | 49.132 ± 2.622 | 34.067 ± 0.850 | 34.87 ± 1.40 | 271.13 ± 13.58 | 828.0 ± 14.2 |
| D2/Q0/B | 43.485 ± 3.021 | 31.779 ± 1.051 | 32.29 ± 1.77 | 262.45 ± 5.78 | 834.0 ± 29.5 |
| D2/Q0/C | 42.534 ± 2.260 | 31.507 ± 0.500 | 31.59 ± 1.32 | 263.62 ± 0.57 | 841.7 ± 27.6 |
| D2/Q1/A | 49.132 ± 2.622 | 34.067 ± 0.850 | 34.87 ± 1.40 | 271.13 ± 13.58 | 828.0 ± 14.2 |
| D2/Q1/B | 51.605 ± 4.393 | 36.013 ± 1.726 | 36.16 ± 2.40 | 276.93 ± 5.90 | 820.7 ± 11.9 |
| D2/Q1/C | 48.405 ± 2.611 | 34.312 ± 0.400 | 34.34 ± 1.39 | 276.35 ± 1.65 | 842.3 ± 22.5 |

The per-seed measurements retain actual denominators.

| Ecology | Architecture | Mode | Seed | Decisions | Actual water | Drink attempts | Failed drinks | Water / 1,000 | Equal-agent water / 1,000 | Founder ticks | Alive founders | Final population |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2 | Q0 | A | 40 | 215790 | 11657 | 31238 | 19581 | 54.020 | 36.457 | 283.71 | 9 | 844 |
| E2 | Q0 | A | 41 | 248699 | 11617 | 34477 | 22860 | 46.711 | 32.933 | 290.03 | 11 | 845 |
| E2 | Q0 | A | 42 | 260699 | 11822 | 36277 | 24455 | 45.347 | 32.359 | 274.31 | 5 | 872 |
| E2 | Q0 | B | 40 | 267014 | 11558 | 36371 | 24813 | 43.286 | 31.292 | 270.55 | 4 | 830 |
| E2 | Q0 | B | 41 | 266139 | 11510 | 35741 | 24231 | 43.248 | 32.138 | 265.80 | 3 | 777 |
| E2 | Q0 | B | 42 | 296705 | 11780 | 39828 | 28048 | 39.703 | 30.763 | 250.41 | 4 | 836 |
| E2 | Q0 | C | 40 | 266453 | 11549 | 35907 | 24358 | 43.343 | 33.013 | 257.98 | 4 | 847 |
| E2 | Q0 | C | 41 | 269583 | 11436 | 35925 | 24489 | 42.421 | 31.577 | 275.75 | 4 | 781 |
| E2 | Q0 | C | 42 | 283984 | 11743 | 38041 | 26298 | 41.351 | 31.727 | 265.67 | 1 | 782 |
| E2 | Q1 | A | 40 | 215790 | 11657 | 31238 | 19581 | 54.020 | 36.457 | 283.71 | 9 | 844 |
| E2 | Q1 | A | 41 | 248699 | 11617 | 34477 | 22860 | 46.711 | 32.933 | 290.03 | 11 | 845 |
| E2 | Q1 | A | 42 | 260699 | 11822 | 36277 | 24455 | 45.347 | 32.359 | 274.31 | 5 | 872 |
| E2 | Q1 | B | 40 | 227761 | 11594 | 32421 | 20827 | 50.904 | 35.211 | 278.08 | 4 | 835 |
| E2 | Q1 | B | 41 | 236326 | 11626 | 33193 | 21567 | 49.195 | 35.293 | 282.69 | 7 | 795 |
| E2 | Q1 | B | 42 | 266890 | 11954 | 36866 | 24912 | 44.790 | 31.851 | 267.91 | 4 | 861 |
| E2 | Q1 | C | 40 | 239833 | 11720 | 33795 | 22075 | 48.867 | 33.324 | 279.44 | 6 | 855 |
| E2 | Q1 | C | 41 | 241481 | 11639 | 33578 | 21939 | 48.198 | 33.259 | 285.33 | 10 | 824 |
| E2 | Q1 | C | 42 | 261200 | 11891 | 36450 | 24559 | 45.525 | 32.945 | 263.02 | 3 | 837 |
| D2 | Q0 | A | 40 | 221299 | 11541 | 31649 | 20108 | 52.151 | 34.891 | 274.64 | 3 | 823 |
| D2 | Q0 | A | 41 | 242662 | 11604 | 33831 | 22227 | 47.820 | 33.194 | 282.60 | 7 | 844 |
| D2 | Q0 | A | 42 | 250599 | 11885 | 35103 | 23218 | 47.426 | 34.115 | 256.14 | 4 | 817 |
| D2 | Q0 | B | 40 | 243631 | 11444 | 33358 | 21914 | 46.973 | 32.975 | 269.11 | 6 | 843 |
| D2 | Q0 | B | 41 | 276650 | 11567 | 36700 | 25133 | 41.811 | 31.002 | 258.79 | 4 | 858 |
| D2 | Q0 | B | 42 | 281407 | 11727 | 37791 | 26064 | 41.673 | 31.360 | 259.44 | 4 | 801 |
| D2 | Q0 | C | 40 | 255115 | 11481 | 34885 | 23404 | 45.003 | 31.958 | 264.02 | 4 | 844 |
| D2 | Q0 | C | 41 | 273596 | 11499 | 36390 | 24891 | 42.029 | 31.594 | 263.88 | 3 | 868 |
| D2 | Q0 | C | 42 | 287589 | 11667 | 38549 | 26882 | 40.568 | 30.970 | 262.97 | 4 | 813 |
| D2 | Q1 | A | 40 | 221299 | 11541 | 31649 | 20108 | 52.151 | 34.891 | 274.64 | 3 | 823 |
| D2 | Q1 | A | 41 | 242662 | 11604 | 33831 | 22227 | 47.820 | 33.194 | 282.60 | 7 | 844 |
| D2 | Q1 | A | 42 | 250599 | 11885 | 35103 | 23218 | 47.426 | 34.115 | 256.14 | 4 | 817 |
| D2 | Q1 | B | 40 | 205235 | 11566 | 29931 | 18365 | 56.355 | 37.800 | 283.07 | 13 | 826 |
| D2 | Q1 | B | 41 | 226604 | 11505 | 31986 | 20481 | 50.771 | 35.881 | 271.30 | 5 | 829 |
| D2 | Q1 | B | 42 | 248357 | 11844 | 34979 | 23135 | 47.689 | 34.356 | 276.42 | 4 | 807 |
| D2 | Q1 | C | 40 | 228020 | 11675 | 32827 | 21152 | 51.202 | 34.773 | 277.38 | 8 | 826 |
| D2 | Q1 | C | 41 | 242774 | 11649 | 33653 | 22004 | 47.983 | 34.113 | 277.22 | 6 | 868 |
| D2 | Q1 | C | 42 | 257916 | 11872 | 36161 | 24289 | 46.030 | 34.052 | 274.45 | 2 | 833 |

## Paired contrasts

Positive deltas indicate more water or longer founder survival. Each cell shows mean ± sample SD and the count of positive, negative and zero differences. These are descriptive contrasts across matched ecological seeds.

| Ecology | Contrast | Δwater / 1,000 | Δequal-agent water / 1,000 | Δfounder ticks |
| --- | --- | --- | --- | --- |
| E2 | Q1-Q0/A | +0.000 ± 0.000 (0/0/3) | +0.000 ± 0.000 (0/0/3) | +0.000 ± 0.000 (0/0/3) |
| E2 | Q1-Q0/B | +6.217 ± 1.287 (3/0/0) | +2.721 ± 1.464 (3/0/0) | +13.973 ± 5.588 (3/0/0) |
| E2 | Q1-Q0/C | +5.158 ± 0.862 (3/0/0) | +1.070 ± 0.697 (3/0/0) | +9.463 ± 12.055 (2/1/0) |
| E2 | B-A/Q0 | -6.614 ± 3.731 (0/3/0) | -2.519 ± 2.327 (0/3/0) | -20.430 ± 6.298 (0/3/0) |
| E2 | B-A/Q1 | -0.397 ± 2.803 (1/2/0) | +0.202 ± 1.905 (1/2/0) | -6.457 ± 0.856 (0/3/0) |
| E2 | C-B/Q0 | +0.293 ± 1.254 (2/1/0) | +0.708 ± 1.163 (2/1/0) | +4.213 ± 14.775 (2/1/0) |
| E2 | C-B/Q1 | -0.766 ± 1.400 (1/2/0) | -0.942 ± 1.765 (1/2/0) | -0.297 ± 4.029 (2/1/0) |
| E2 | perception_interaction | +6.217 ± 1.287 (3/0/0) | +2.721 ± 1.464 (3/0/0) | +13.973 ± 5.588 (3/0/0) |
| E2 | memory_interaction | -1.059 ± 0.971 (0/3/0) | -1.651 ± 1.875 (1/2/0) | -4.510 ± 17.212 (1/2/0) |
| D2 | Q1-Q0/A | +0.000 ± 0.000 (0/0/3) | +0.000 ± 0.000 (0/0/3) | +0.000 ± 0.000 (0/0/3) |
| D2 | Q1-Q0/B | +8.120 ± 1.834 (3/0/0) | +4.234 ± 1.072 (3/0/0) | +14.483 ± 2.280 (3/0/0) |
| D2 | Q1-Q0/C | +5.871 ± 0.375 (3/0/0) | +2.805 ± 0.282 (3/0/0) | +12.727 ± 1.080 (3/0/0) |
| D2 | B-A/Q0 | -5.647 ± 0.425 (0/3/0) | -2.288 ± 0.427 (0/3/0) | -8.680 ± 13.827 (1/2/0) |
| D2 | B-A/Q1 | +2.473 ± 2.014 (3/0/0) | +1.946 ± 1.481 (3/0/0) | +5.803 ± 15.953 (2/1/0) |
| D2 | C-B/Q0 | -0.952 ± 1.102 (1/2/0) | -0.272 ± 0.810 (1/2/0) | +1.177 ± 5.483 (2/1/0) |
| D2 | C-B/Q1 | -3.200 ± 1.783 (0/3/0) | -1.700 ± 1.363 (0/3/0) | -0.580 ± 5.928 (1/2/0) |
| D2 | perception_interaction | +8.120 ± 1.834 (3/0/0) | +4.234 ± 1.072 (3/0/0) | +14.483 ± 2.280 (3/0/0) |
| D2 | memory_interaction | -2.248 ± 1.470 (0/3/0) | -1.428 ± 1.323 (1/2/0) | -1.757 ± 3.320 (1/2/0) |

Full paired differences, component exposures, min/max, counts and missingness are in `primary/paired_by_seed.csv` and `primary/paired_summary.csv`.

Within B and within C, Q1 increased water acquisition in every seed of
both ecologies, using either decision weighting or equal-agent weighting.
The decision-weighted effect for B was +6.217 and +8.120 water per 1,000
decisions in E2 and D2, respectively. For C it was +5.158 and +5.871.
Q1/A reproduced Q0/A actions and statistics for all six primary cases.
The survival comparison also favored Q1 in B in all six cases and in C in
five of six cases. E2/C had one negative founder difference.

The comparison that adds visible perception within Q1 is ecology dependent.
In D2, B exceeded A by **2.473 ± 2.014 water per 1,000 decisions** and the
equal-agent contrast was **+1.946 per 1,000**, both positive in all three
seeds. The D2 founder difference was **+5.80 ± 15.95 ticks**, positive in
two seeds. E2 B−A was mixed for both water rates and negative for founder
survival in all three seeds. The perception interaction in decision-weighted
water was positive in all seeds in both ecologies. Because A is an exact
behavioral control across architectures, this interaction equals the B
architecture contrast. It measures reduced disparity from the Q0 reference.

C−B within Q1 reduced water acquisition in the D2 seed mean and each D2 seed,
for both weightings. The E2 water differences were mixed with negative means
and founder differences were mixed in both environments. The water-per-decision
memory interaction was negative in all six matched comparisons. These results
provide no consistent ecological advantage from the added memory suffix.

Population and resource supply help interpret these rate results. In D2,
Q1/B finished with a mean of 821 agents compared with 828 for Q1/A, while
Q1/C finished at 842. Q1/B had fewer births and deaths than A. The D2 B
water-rate improvement occurs alongside a different number of opportunities,
population histories and regeneration. The figures and CSVs retain separate
population, life, consumption and supply measurements.

## Measurement and interpretation

P1 counts actual water units divided by living-agent decisions. Terminal
turns are included and newborns enter when they first act. A separate
equal-agent estimate averages each actor's rate. Drink attempts, failure
counts and conditional success remain separate. P2 is the empirical
restricted mean survival through tick 500 of the original 100 founders.
Deaths contribute the observed time and survivors are censored at 500.
Population measures combine births and deaths.

At selection time the reuse diagnostic reads the allocated rows after the
previous pending TD commit. It counts a decision when a contributing
resident row has already received a TD update within its current residence.
For Q0 this is the exact full row. For Q1 it may be the base or residual.
The direct cross-suffix diagnostic requires a nonzero retained base
trained by a different Z during its current residence. One submetric
denominates these transfers by first encounters of a full state. Uniqueness
is counted per individual and summed over lives. Component-specific
occupancy is averaged across living agent-ticks. Retained-update rates
weight by rows present at the end of each tick. Allocations and evictions
are counted per component at the actual operation. TD error and reward
histograms have fixed signed bins with separate tails.

Residual dependence is measured from the actual base and combined values at
action selection. The diagnostics include maximum absolute residual Q,
changed greedy tie sets, the selected action outside the base greedy set,
and that rate restricted to exploitation. The all-decision outside-set
rate also includes exploration. The epsilon-greedy policy total variation
uses the actual shared epsilon and tie rule. Retained-pair probes compare
action rankings within one agent and X. Memory-only pairs also hold B
fixed. Each full/residual row requires at least 2 or 5 visits and one
recorded update in its current residence. Q1 additionally requires a
present base row. Cases without qualifying pairs have missing effects,
and counts remain visible.

### Experience reuse and residual action dependence

| Condition | First X % | First full % | Exact trained % | Any trained % | Retained base used % | Residual reused % | Cross-suffix among first full % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E2/Q0/A | 64.69 ± 1.52 | 64.69 ± 1.52 | 35.31 ± 1.52 | 35.31 ± 1.52 | NA | NA | NA |
| E2/Q0/B | 64.91 ± 1.09 | 74.74 ± 1.17 | 25.26 ± 1.17 | 25.26 ± 1.17 | NA | NA | NA |
| E2/Q0/C | 64.21 ± 0.71 | 76.89 ± 0.77 | 23.11 ± 0.77 | 23.11 ± 0.77 | NA | NA | NA |
| E2/Q1/A | 64.69 ± 1.52 | 64.69 ± 1.52 | 35.31 ± 1.52 | 35.31 ± 1.52 | 35.31 ± 1.52 | NA | NA |
| E2/Q1/B | 64.94 ± 1.18 | 75.44 ± 1.39 | 24.52 ± 1.41 | 35.01 ± 1.19 | 35.01 ± 1.19 | 24.52 ± 1.41 | 13.87 ± 1.01 |
| E2/Q1/C | 65.06 ± 1.10 | 77.72 ± 0.97 | 22.25 ± 0.97 | 34.88 ± 1.09 | 34.88 ± 1.09 | 22.25 ± 0.97 | 16.23 ± 0.36 |
| D2/Q0/A | 64.37 ± 1.01 | 64.37 ± 1.01 | 35.63 ± 1.01 | 35.63 ± 1.01 | NA | NA | NA |
| D2/Q0/B | 64.08 ± 1.25 | 74.78 ± 0.83 | 25.22 ± 0.83 | 25.22 ± 0.83 | NA | NA | NA |
| D2/Q0/C | 63.93 ± 1.09 | 76.85 ± 0.94 | 23.15 ± 0.94 | 23.15 ± 0.94 | NA | NA | NA |
| D2/Q1/A | 64.37 ± 1.01 | 64.37 ± 1.01 | 35.63 ± 1.01 | 35.63 ± 1.01 | 35.63 ± 1.01 | NA | NA |
| D2/Q1/B | 63.47 ± 1.88 | 74.90 ± 1.51 | 25.07 ± 1.51 | 36.47 ± 1.89 | 36.47 ± 1.89 | 25.07 ± 1.51 | 15.21 ± 0.83 |
| D2/Q1/C | 64.85 ± 1.14 | 77.70 ± 1.03 | 22.26 ± 1.04 | 35.09 ± 1.15 | 35.09 ± 1.15 | 22.26 ± 1.04 | 16.50 ± 0.39 |

| Condition | Retained full rows | Base rows | Residual rows | Total rows | Full evictions | Base evictions | Residual evictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E2/Q0/A | 49.5 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 49.5 ± 0.8 | 24.7 ± 15.8 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| E2/Q0/B | 57.1 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 57.1 ± 0.6 | 549.7 ± 131.3 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| E2/Q0/C | 59.0 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 | 59.0 ± 0.4 | 472.7 ± 139.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| E2/Q1/A | 0.0 ± 0.0 | 49.5 ± 0.8 | 0.0 ± 0.0 | 49.5 ± 0.8 | 0.0 ± 0.0 | 24.7 ± 15.8 | 0.0 ± 0.0 |
| E2/Q1/B | 0.0 ± 0.0 | 47.1 ± 0.7 | 56.8 ± 0.7 | 103.9 ± 1.1 | 0.0 ± 0.0 | 11007.3 ± 1972.2 | 15241.7 ± 2537.8 |
| E2/Q1/C | 0.0 ± 0.0 | 47.1 ± 0.7 | 58.2 ± 0.5 | 105.3 ± 1.2 | 0.0 ± 0.0 | 11792.0 ± 1165.0 | 16913.3 ± 1254.6 |
| D2/Q0/A | 48.8 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 48.8 ± 0.8 | 9.0 ± 13.9 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| D2/Q0/B | 57.8 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 57.8 ± 0.2 | 431.7 ± 32.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| D2/Q0/C | 58.6 ± 0.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 58.6 ± 0.8 | 610.0 ± 168.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| D2/Q1/A | 0.0 ± 0.0 | 48.8 ± 0.8 | 0.0 ± 0.0 | 48.8 ± 0.8 | 0.0 ± 0.0 | 9.0 ± 13.9 | 0.0 ± 0.0 |
| D2/Q1/B | 0.0 ± 0.0 | 46.2 ± 1.3 | 56.8 ± 0.8 | 103.1 ± 2.0 | 0.0 ± 0.0 | 9573.7 ± 2094.6 | 13727.3 ± 2679.4 |
| D2/Q1/C | 0.0 ± 0.0 | 46.8 ± 0.9 | 58.1 ± 0.6 | 104.9 ± 1.5 | 0.0 ± 0.0 | 11451.0 ± 1453.2 | 16431.0 ± 1674.7 |

| Q1 condition | Mean max abs residual | Nonzero % | Greedy tie set changed % | Outside base % | Outside base (exploit) % | Policy TV |
| --- | --- | --- | --- | --- | --- | --- |
| E2/B | 0.0012 ± 0.0001 | 24.52 ± 1.41 | 0.31 ± 0.05 | 2.54 ± 0.17 | 0.22 ± 0.05 | 0.0021 ± 0.0004 |
| E2/C | 0.0011 ± 0.0001 | 22.25 ± 0.97 | 0.28 ± 0.04 | 2.50 ± 0.16 | 0.20 ± 0.04 | 0.0018 ± 0.0003 |
| D2/B | 0.0012 ± 0.0001 | 25.07 ± 1.51 | 0.33 ± 0.10 | 2.77 ± 0.34 | 0.24 ± 0.09 | 0.0023 ± 0.0008 |
| D2/C | 0.0011 ± 0.0001 | 22.26 ± 1.04 | 0.27 ± 0.03 | 2.55 ± 0.18 | 0.18 ± 0.04 | 0.0018 ± 0.0003 |

| Condition | Probe | Pairs (min–max) | Seed n with pairs | Mean policy TV | Mean ranking changed % |
| --- | --- | --- | --- | --- | --- |
| E2/Q0/B | all_social | 796–1279 | 3 | 0.4270 ± 0.0343 | 98.82 ± 0.62 |
| E2/Q0/C | all_social | 597–1236 | 3 | 0.4227 ± 0.0229 | 98.87 ± 0.23 |
| E2/Q0/C | memory_only | 35–58 | 3 | 0.3573 ± 0.0504 | 98.37 ± 2.82 |
| E2/Q1/B | all_social | 450–803 | 3 | 0.0583 ± 0.0061 | 85.42 ± 4.82 |
| E2/Q1/C | all_social | 412–460 | 3 | 0.0666 ± 0.0157 | 90.21 ± 0.42 |
| E2/Q1/C | memory_only | 13–52 | 3 | 0.0263 ± 0.0052 | 89.24 ± 6.41 |
| D2/Q0/B | all_social | 1282–1376 | 3 | 0.4269 ± 0.0141 | 98.64 ± 0.56 |
| D2/Q0/C | all_social | 908–1087 | 3 | 0.4157 ± 0.0145 | 99.10 ± 0.08 |
| D2/Q0/C | memory_only | 21–54 | 3 | 0.3388 ± 0.0079 | 98.05 ± 2.00 |
| D2/Q1/B | all_social | 610–1061 | 3 | 0.0552 ± 0.0087 | 82.63 ± 2.30 |
| D2/Q1/C | all_social | 541–655 | 3 | 0.0543 ± 0.0045 | 86.05 ± 1.35 |
| D2/Q1/C | memory_only | 18–26 | 3 | 0.0804 ± 0.0450 | 90.86 ± 3.80 |

Both visit thresholds and raw counts for supported agents and comparisons are in `primary/probes.csv`.

### Population, death causes and Vocal Q

| Condition | Births | Deaths | Dehydration deaths | Starvation deaths | Emit % | Identified % | Masked % | Vocal rows at final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2/Q0/A | 2018.0 ± 210.4 | 1264.3 ± 199.4 | 720.3 ± 103.6 | 265.7 ± 38.1 | 94.09 ± 0.06 | 26.23 ± 2.52 | 73.72 ± 2.52 | 61.05 ± 0.86 |
| E2/Q0/B | 2336.0 ± 161.9 | 1621.7 ± 145.5 | 935.3 ± 98.4 | 319.7 ± 18.0 | 94.12 ± 0.05 | 25.87 ± 3.07 | 74.09 ± 3.07 | 58.69 ± 1.32 |
| E2/Q0/C | 2294.0 ± 72.0 | 1590.7 ± 103.8 | 914.7 ± 75.4 | 307.3 ± 15.3 | 94.14 ± 0.09 | 26.17 ± 3.18 | 73.80 ± 3.18 | 57.65 ± 2.31 |
| E2/Q1/A | 2018.0 ± 210.4 | 1264.3 ± 199.4 | 720.3 ± 103.6 | 265.7 ± 38.1 | 94.09 ± 0.06 | 26.23 ± 2.52 | 73.72 ± 2.52 | 61.05 ± 0.86 |
| E2/Q1/B | 2046.3 ± 187.5 | 1316.0 ± 167.7 | 764.7 ± 92.9 | 266.0 ± 34.2 | 94.10 ± 0.09 | 26.20 ± 3.17 | 73.76 ± 3.17 | 59.02 ± 1.21 |
| E2/Q1/C | 2074.0 ± 99.5 | 1335.3 ± 105.3 | 790.7 ± 81.9 | 253.3 ± 22.9 | 94.13 ± 0.06 | 26.56 ± 2.01 | 73.40 ± 2.01 | 61.20 ± 1.99 |
| D2/Q0/A | 2000.7 ± 130.9 | 1272.7 ± 131.5 | 751.3 ± 98.6 | 257.0 ± 17.0 | 94.12 ± 0.09 | 28.03 ± 0.77 | 71.92 ± 0.77 | 59.14 ± 1.18 |
| D2/Q0/B | 2242.3 ± 179.9 | 1508.3 ± 191.5 | 869.7 ± 119.4 | 309.3 ± 20.4 | 94.13 ± 0.04 | 27.72 ± 0.65 | 72.24 ± 0.65 | 59.05 ± 1.50 |
| D2/Q0/C | 2307.7 ± 116.8 | 1566.0 ± 131.1 | 916.0 ± 91.6 | 305.7 ± 35.6 | 94.14 ± 0.06 | 27.99 ± 0.83 | 71.97 ± 0.83 | 56.75 ± 0.44 |
| D2/Q1/A | 2000.7 ± 130.9 | 1272.7 ± 131.5 | 751.3 ± 98.6 | 257.0 ± 17.0 | 94.12 ± 0.09 | 28.03 ± 0.77 | 71.92 ± 0.77 | 59.14 ± 1.18 |
| D2/Q1/B | 1905.7 ± 180.6 | 1185.0 ± 190.0 | 681.7 ± 120.5 | 242.3 ± 32.0 | 94.13 ± 0.11 | 27.06 ± 1.37 | 72.89 ± 1.36 | 57.18 ± 1.21 |
| D2/Q1/C | 2057.3 ± 128.1 | 1315.0 ± 127.4 | 767.7 ± 79.9 | 242.0 ± 12.2 | 94.11 ± 0.13 | 27.83 ± 1.37 | 72.13 ± 1.37 | 59.13 ± 0.69 |

The distributions of rewards, signed TD errors and arbitrary vocal choices are saved in `primary/histograms.csv`. Component-specific retained update rates, mean absolute Q change and action/exploration distributions are in `primary/runs.csv`.

In B/C, the trained-component rate increased by 9.75–11.94 percentage
points in the condition means and increased in all 12 matched comparisons.
At first-ever full states, 13.87–16.50% of decisions in the four Q1 B/C
conditions had a nonzero base trained under a different suffix. Across all
decisions, the cross-suffix rate averaged 19.68–22.40%. The first-full rate
remained around 75–78%. Exact trained-row reuse was slightly lower in Q1,
so the gain comes from broader access to learned values. Q1 B/C occupancy
averaged about 103–105 rows per living agent across ticks, versus 57–59
full rows under Q0. Active agents sometimes reached 256. A used about
49 rows in each representation. This is a common maximum, with different
realized occupancy and eviction rates. The shared budget produced substantially
more evictions in Q1 B/C, including both base and residual removals.

Social residuals changed the greedy tie set on roughly **0.27–0.33%** of
decisions and moved exploitation choices outside the base-only greedy set on
**0.18–0.24%**. Thus social-conditioned effects are measurable, with a small
rate across all decisions. Retained same-X pairs reveal more selective
dependence. At two visits, Q1 C has 13–52 memory-only pairs per E2 seed and
18–26 per D2 seed at the final checkpoint. At five visits there are no such
Q1 C pairs at the final checkpoint, leaving that comparison unsupported.
The common ecological effect combines base sharing, subsequent choices,
residual updates, and the representation's retention behavior.

The mean absolute physical TD error is around 0.041 in all condition means.
The mean number of revisions to retained rows and the signed error
distribution are available by seed. Vocal emission and hearing differ with
the realized ecology and exposure under the same Vocal Q implementation.
Those passive measures have no semantic interpretation.

The architecture contrast includes representation, sharing and eviction
effects and changes how policy and experience evolve. The ecological
comparisons include consumption, saturation, resource supply and population
feedback. The probe measures action dependence on already learned rows.
These data leave the isolated causal contribution of social information
unresolved. Independent replication is limited to three seeds per condition.
Retention and exploration select which state pairs reach the diagnostics.
A rate of transfer counts available experience. It does not measure
the accuracy of the transferred estimate or the value of a counterfactual policy.

## Fixed experience

The bounded replay reads four v0.8.3 records for D0 and D2 in B/C, seed 30.
It takes ticks 1–80 and founder IDs 0–31. Both architectures receive the same
ordered original keys and existing suffix, actual action and physiological
reward. The replay supplies the next actual own observation for each
surviving pending transition and applies a terminal update only to an
archived death. Cutoff rewards remain pending. Each replay is repeated
exactly. This retrospective diagnostic evaluates parameter reuse under
fixed experience and does not rerun ecological policies.

Each trace contains 2,560 actual decisions. The architectures process the
same 2,528–2,530 updates and retain the same 30–32 pending transitions per
trace. Q0 has zero nonzero predictions on first visits to its exact key.
Q1 has 388–429 such predictions per trace. Repeating all eight replays
reproduces their fingerprints exactly. These are descriptive replay results
from one previously examined seed, and the archive policies generated the
actions.

| Archived case | First-full visits | Q0 nonzero at first full | Q1 nonzero at first full |
|---|---:|---:|---:|
| D0/B | 1,513 | 0 | 391 |
| D0/C | 1,506 | 0 | 429 |
| D2/B | 1,521 | 0 | 388 |
| D2/C | 1,549 | 0 | 417 |

## Execution and reproduction

The simulation and recorder use the standard library. Analysis and
figures use the repository's optional pandas, NumPy, and Matplotlib
environment. Run from the repository root. Use fresh output directories.

```bash
root=data/state_generalization_v084_repeat
output=analysis/state_generalization_v084_repeat
mkdir -p "$root"
cp data/state_generalization_v084/{before,baseline_tests,synthetic_tests}.* "$root/"
.venv/bin/python -m experiments.state_generalization_study --root "$root" --phase preregister
.venv/bin/python -m experiments.state_generalization_study --root "$root" --phase validate
.venv/bin/python -m experiments.state_generalization_study --root "$root" --phase calibration
.venv/bin/python -m experiments.state_generalization_analysis --root "$root" --output "$output" --phase calibration
.venv/bin/python -m experiments.state_generalization_study --root "$root" --phase pilot
.venv/bin/python -m experiments.state_generalization_analysis --root "$root" --output "$output" --phase pilot
.venv/bin/python -m experiments.state_generalization_study --root "$root" --phase primary
.venv/bin/python -m experiments.state_generalization_analysis --root "$root" --output "$output" --phase primary
.venv/bin/python -m experiments.state_generalization_replay --root "$root" --output "$output"
.venv/bin/python -m experiments.state_generalization_plots --output "$output"
.venv/bin/python -m unittest discover -s tests -q > "$root/final_tests.log" 2>&1
.venv/bin/python -m experiments.state_generalization_verify --root "$root" --output "$output"
```

Primary runs can be split into three independent CLI invocations with
`--seeds 40`, `--seeds 41` and `--seeds 42` on distinct case paths.
The new paths `data/state_generalization_v084/` and
`analysis/state_generalization_v084/` contain the immutable preregistration,
archival inventory, case stream hashes, gate receipts, per-seed tables,
replay, plots, final verification and manifest. Earlier reports and outputs
remain accessible at their existing paths and recorded commits.

The complete regression suite passed **723 tests in 108.446 seconds**
(707 existing and 16 new). The baseline suite took 118.896 seconds. The
historical inventory audit matched 7,450 protected files. The four existing
edits are `agents/learning.py`, `simulation/simulation.py`, README, and
`.gitignore`. Ten added files contain the Q1 learner, recorder, experimental
design, runner, analysis, replay, figures, verifier, tests, and this report.

Primary case wall times were 48.0–90.5 seconds (2,540.5 summed seconds) and
CPU time was 2,537.6 summed seconds. Three CLI processes ran across the
three seeds, so the sum is not elapsed wall time. Maximum process RSS was
611 MB for execution and 789 MB for the primary analysis. The analysis
took 6.56 seconds and figure rendering 3.06 seconds. The primary streams
use 231.4 MB of compressed files. The full v0.8.4 data directory is about
242 MB and analysis about 16 MB. There are 14 final figures at 180 dpi.
The verification receipt and manifest bind the configurations, schedule
hashes, action and state fingerprints, tests, numerical outputs and figures.

## Next experiment

The D2 acquisition gain from B under Q1 is the strongest reason for a
separate test. The measured direct residual effect on greedy choice is small.
A preregistered test should first compare combined and base-only choices on
matched D2 decision states, then test whether the D2 water advantage
replicates under a control that preserves row structure, capacity and
learning history as far as feasible while changing access to the social
information. Larger independent ecological replication would quantify seed
sensitivity. The current study ends with the registered 36 primary cases.
