# v0.8.5 choice ablation in D2

This experiment estimates how much the use of the Q1 social residual at
greedy selection contributes to actual water acquisition. It compares Q1/A,
Q1/B and Q1/B-choice-ablation over 500 ticks with five matched ecological
seeds, 80–84. A has no social suffix. B and B-choice-ablation both encode
the original visible-social token, maintain base and residual rows in one
256-row LRU and use the combined Q estimate for TD bootstrap and correction.
The ablation ranks only base values for exploitation. Both selectors use
the original epsilon draw, exploratory action draw, action ordering and
uniform seeded tie-breaking. Different maximum tie-set sizes can consume
different numbers of RNG draws. The actual chosen action becomes the
pending action and its actual outcome supplies the reward.

The observer compares both greedy tie sets after the online pending update
and allocation of the current rows. On exploitation, when the sets differ,
it copies the physical RNG state immediately before selection and runs
both choices from that state. The realized policy's cloned choice must
match the actual choice. Exploration uses an identical random action under
both policies at the matched decision. The comparison reports both all
decisions and exploitation opportunities. It evaluates one decision on
each realized trajectory. Later experience, population, supply and RNG
states can diverge between arms.

The tracked design specifies the outcome, matched contrasts, uncertainty
and stop rule. Primary B−B-choice-ablation uses actual water units per
1,000 eligible decisions. The reference B−A uses the same measure. Terminal
turns are included and birth-tick newborns are excluded. Equal-agent water
acquisition, success conditional on a drink attempt, founder RMST through
tick 500, living counts, row occupancy, evictions and resource accounting
are saved separately. The seed is the independent unit. The 95% intervals
are descriptive t intervals for five complete seed pairs. The experiment
has no performance threshold or shuffle arm.

## Reproduction and resumption

Run from the isolated checkout with the project's existing Python analysis
dependencies. Set PY to the path of that interpreter. The historical archive
is the v0.8.4 D2 Q1/B pilot metadata, seed 45, at tick 100. A full passing
test log lives in the new data root. The two historical test inputs under
data/social_memory and data/v064_design.json can be read via symlinks to an
intact archive when the checkout omits ignored data.

```bash
export MPLCONFIGDIR=/tmp/v085-mpl OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
root=data/choice_ablation_v085
mkdir -p "$root"
"$PY" -m unittest discover -s tests -q > "$root/tests.log" 2>&1
"$PY" -m experiments.choice_ablation_study preregister --root "$root"
"$PY" -m experiments.choice_ablation_study gate --root "$root" --test-log "$root/tests.log" --archive "$archive"
"$PY" -m experiments.choice_ablation_study primary --root "$root"
"$PY" -m experiments.choice_ablation_analysis --root "$root"
```

The primary command also accepts `--seeds` with a subset of registered
seeds for independent processes. Completed cases are skipped after verifying
their checksums and protocol. If interrupted while writing a case, move its
incomplete directory to a fresh recovery path and rerun that seed. The
runner refuses to overwrite it. Preregistration and gate inputs remain
required for resumption. Completed analysis and historical data retain
their original destinations.
