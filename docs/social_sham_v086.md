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
