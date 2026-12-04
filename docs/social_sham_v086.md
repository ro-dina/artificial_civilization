# D2 social-token context control

The v0.8.5 choice ablation left the social token in the learned state. This
pilot changes its alignment with the target agent's current context at both
learning and action selection. Q1/B keeps the original token. Q1/B-sham
passes one substituted observation through the original learner. The
substitution retains X, the existing visible-social presence mask, the B
alphabet, the Q1 row budget and the normal action and TD paths.

B uses a single categorical token. A positive token encodes a count bin
and direction jointly. Samples carry that entire token. The reference
contains only counts derived from the first 120 ticks of the five completed
v0.8.5 D2/B runs, seeds 80–84. Ordered same-individual records distinguish
the start of a visible episode from a consecutive positive observation.
The sampler draws from the episode-start counts after absence or birth.
Otherwise it draws given its own previous positive token. Every absent
turn is assigned token 0 and resets that history. The independent
per-individual RNG is keyed by the simulation seed and creation order.
The sampler is never given Q, resource, position, action, outcome, time
stratum or a target trajectory library.

This first-order resampling addresses the positive-token persistence
already visible in the archive. It can approximate joint transitions
without copying blocks across absent turns. It does not force exact
marginals, higher-order or cross-agent dependence, long run lengths, or
individual-specific token persistence. Presence, dynamics of presence and
some feedback associations remain. Between-arm presence can diverge after
policies diverge. A separate episode-start distribution and the live mask
can also induce differences in realized frequency. Comparison estimates
the alignment intervention relative to a presence-matched stochastic
token process. The effect of giving social perception versus withholding it
is a separate estimand.

The registered future outcome is the paired seed difference in actual water
units per 1,000 eligible decisions. The 120-tick pilot gates the surrogate
using coverage, positive token distributions and transitions, Q occupancy
and eviction, and corrected mutual information with visible water direction.
The cue comparison uses the actual and substituted tokens on the same sham
trajectory, restricted to positive-mask decisions. Current-tile water
availability is a second descriptive cue. Bias correction subtracts an
approximate finite-count independent-table correction. Decisions share
ecological and individual history, so corrected MI is a diagnostic and not
a decision-level significance test. X-by-token coverage is empirical. The
desired manipulation can change these joint cells.

The full data stream continues to count actual acquisitions and deaths for
accounting. The diagnostic output and qualification do not aggregate their
between-arm differences. All validation thresholds and seed choices are
in the tracked design and the pre-run receipt.

## Reproduction

Run from this worktree using the project's analysis Python. The paired
source of observation and input records is linked by sequence. The archive
is read through an explicit parameter, and all outputs are exclusive.

```bash
export MPLCONFIGDIR=/tmp/v086-mpl OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
py=../../.venv/bin/python
root=data/social_sham_v086
mkdir -p "$root"
"$py" -m unittest discover -s tests -q > "$root/tests.log" 2>&1
"$py" -m experiments.social_sham_study prepare --archive ../v085-choice-ablation
"$py" -m experiments.social_sham_study gate --v084 ../../data/state_generalization_v084 --test-log "$root/tests.log"
"$py" -m experiments.social_sham_study pilot
"$py" -m experiments.social_sham_analysis
```

Use a fresh root and analysis output for a replay. Gate seed 89 runs for
60 ticks. The compatibility control uses the archived B pilot seed 45
for 100 ticks. Both comparison arms in pilot seeds 90 and 91 run for
120 ticks. The runner has no main-run stage.

## Candidate main design for a later review

A validated surrogate would warrant matched D2 B and B-sham cases at
500 ticks on ten fresh ecological seeds. Candidate seeds are 100–109,
subject to an archive check and a separate freeze at launch. The budget
is 20 cases, roughly 17–29 summed case minutes at the observed v0.8.5
runtime and around 125 MB of compressed decision streams before surrogate
diagnostics. Preserve conditional drinking success, equal-agent rates,
founder restricted mean survival through 500, population and paired
resource budgets. For choices, use a read-only same-decision probe of
combined Q values under the original and substituted token, with cloned
tie RNG and explicit missing-residual coverage. Keep that immediate
probe separate from the total online effect. Report descriptive seed
uncertainty and all individual pairs. Progress depends on validating
the surrogate and freezing that study independently.

## Pilot results

The protocol and initial implementation were committed as `3b19be3`.
A missing Config import stopped the first gate command before the first
simulation. The correction in `6dc4cdc` adds that import only. The rerun
uses `--root data/social_sham_v086_retry` on all four experiment commands.
The original execution log and receipt remain in `data/social_sham_v086`.
The corrected receipt records the same design, donor bytes and schedule
hashes. The test log in the original root was used in the corrected gate.

All 734 regression tests passed, including six new tests. The uninstrumented
historical B control matched the archived Q1/B full state, action digest,
RNG and statistics. Each 60-tick arm matched across recording on, off and
repeat. Repeat encoded streams were byte-identical. Independent checks
reconciled life records, consummatory actions, TD accounting and food/water
balances. All four 120-tick runs reached their horizon.

| Pilot seed | B presence | Sham presence | Actual → used positive lag-1 in sham | Positive frequency TV | Transition-pair TV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 90 | 92.18% | 93.19% | 0.523 → 0.544 | 0.0272 | 0.0532 |
| 91 | 91.28% | 92.83% | 0.538 → 0.548 | 0.0487 | 0.0729 |

Within each trajectory the actual and effective presence masks agree on
every decision and the sequence join covers 100%. All ten positive
categories and all 100 positive adjacent transition types occurred in
both actual and used streams in both seeds. The frequency and transition
differences in the table compare actual and effective inputs on the same
sham trajectory. They meet the registered ceilings of 0.10 and 0.16.
Positive agreement gaps of 0.021 and 0.010 meet the ceiling of 0.08.

| Pilot seed | Positive sham decisions | Actual → used water direction MI (bits) | Used / actual | Actual → used here-water MI (bits) |
| --- | ---: | ---: | ---: | ---: |
| 90 | 15,606 | 0.013340 → 0.001230 | 9.22% | 0.006040 → 0.000059 |
| 91 | 16,560 | 0.007532 → 0.001686 | 22.38% | 0.003596 → 0.000257 |

The association passes the registered cue and attenuation gates on both
seeds. This is evidence that the measured alignment was weakened in
these trajectories. The test covers two water cues and leaves other
associations possible.

| Pilot seed | Base rows B → sham | Residual rows B → sham | Actual → used unique X/token pairs in sham | Max rows B / sham |
| --- | ---: | ---: | ---: | ---: |
| 90 | 24.43 → 24.36 | 33.05 → 34.69 | 5,403 → 5,927 | 180 / 188 |
| 91 | 23.67 → 23.13 | 31.55 → 33.37 | 5,207 → 5,776 | 187 / 186 |

Occupancy is weighted by living agent-ticks. Within-arm actual-to-used
joint-state density increased from 16.04% to 17.59% in seed 90 and from
16.10% to 17.86% in seed 91. The fraction repeating an individual X/token
state fell 4.32 and 4.80 points. Agent experiences and retention can thus
differ even when token distributions and component occupancy are close.
Compared with ordinary B, the relative occupancy gaps were at most 2.29%
for base and 5.78% for residual rows. Evictions were zero in all four runs.
The eviction check passes arithmetically and provides no evidence under a
binding budget. The pilot alone also cannot establish long-run marginal,
temporal or occupancy matching. The donor distribution uses only early
experience. A later design should validate these measurements by time
window and under capacity pressure before interpreting an ecological
effect. If persistence beyond lag one drifts, whole-episode or short-block
donor resampling is a candidate for a separately frozen pilot.

Both seeds qualified under the preregistered short gates. The project
stopped after the pilot as specified. No between-arm ecological outcome
was used to adjust thresholds or advanced to a main estimate.

Results are under `analysis/social_sham_v086/`, with executed data in
`data/social_sham_v086_retry/`. `diagnostics.csv` includes per-seed support
and denominators, marginal and joint counts are saved separately, and
`checks.csv` records the decisions. `verification.json` binds the analysis
tables and case metadata. The delivery receipt also checks all 165 v0.8.5
archive files against the pre-run inventory.
