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

## Executed results

All 15 primary cases reached 500 ticks with living populations. The earlier
D2/B pilot matched the historical full fingerprints, action digest and
statistics. Both B arms matched over 60 ticks with the probe enabled,
probe disabled and observer disabled, and the two instrumented streams
matched byte for byte. All 728 tests passed in 107.380 seconds.
The historical audit matched 7,826 existing artifacts, and main stayed
at the original commit.

Per-seed water acquisition and paired differences, in water units per
1,000 actual decisions.

| Seed | A | B | B-choice-ablation | B − ablation | B − A |
| --- | --- | --- | --- | --- | --- |
| 80 | 47.952 | 49.372 | 48.245 | +1.127 | +1.420 |
| 81 | 45.555 | 45.050 | 48.654 | -3.604 | -0.506 |
| 82 | 47.398 | 51.640 | 49.555 | +2.085 | +4.242 |
| 83 | 45.600 | 44.886 | 44.335 | +0.552 | -0.714 |
| 84 | 52.232 | 48.061 | 51.933 | -3.872 | -4.171 |

The estimates below use equal ecological seed weight. Brackets are
descriptive Student t intervals with four degrees of freedom. All
pairs are complete. A directional count describes this sample.

| Contrast | Outcome | Mean ± sample SD | 95% interval | +/−/0 |
| --- | --- | --- | --- | --- |
| B - B-choice-ablation | Water / 1,000 decisions | -0.743 ± 2.791 | [-4.208, +2.722] | 3/2/0 |
| B - B-choice-ablation | Equal-agent water / 1,000 | -0.386 ± 0.875 | [-1.473, +0.700] | 2/3/0 |
| B - B-choice-ablation | Drink success (percentage points) | -0.449 ± 1.506 | [-2.318, +1.421] | 3/2/0 |
| B - B-choice-ablation | Founder RMST (ticks) | -2.168 ± 22.251 | [-29.797, +25.461] | 2/3/0 |
| B - B-choice-ablation | Founders living at 500 | +0.000 ± 3.808 | [-4.728, +4.728] | 2/3/0 |
| B - B-choice-ablation | Population living at 500 | -3.400 ± 31.706 | [-42.769, +35.969] | 2/3/0 |
| B - A | Water / 1,000 decisions | +0.054 ± 3.089 | [-3.781, +3.889] | 2/3/0 |
| B - A | Equal-agent water / 1,000 | +0.618 ± 1.213 | [-0.888, +2.124] | 4/1/0 |
| B - A | Drink success (percentage points) | -0.001 ± 1.651 | [-2.051, +2.050] | 2/3/0 |
| B - A | Founder RMST (ticks) | -10.482 ± 10.169 | [-23.108, +2.144] | 1/4/0 |
| B - A | Founders living at 500 | -1.000 ± 2.345 | [-3.912, +1.912] | 2/2/1 |
| B - A | Population living at 500 | +3.000 ± 14.680 | [-15.228, +21.228] | 3/2/0 |

The primary B − ablation mean was −0.743 water units per 1,000 decisions.
Three seeds favored B. The larger negative differences in seeds 81 and 84
pulled the mean below zero. The interval spans improvements and losses.
The matched B − A mean was +0.054, with two positive seeds. The previously
reported +2.473 measured B − A on seeds 40–42. The comparison to the
same contrast in this study shows a smaller and less consistent difference.

### Matched choice probe

Each percentage below is averaged over seeds. The last column uses only
exploitation decisions. Other columns use all decisions in the arm.

| Arm | Probe decisions | Tie-set changes | Choice changes | Tie-set rate | Choice rate | Choice rate on exploitation |
| --- | --- | --- | --- | --- | --- | --- |
| B | 1231741 | 3500 | 2508 | 0.287% | 0.206% | 0.257% |
| B-choice-ablation | 1215935 | 3377 | 2415 | 0.281% | 0.201% | 0.251% |

The same-state choice change rate describes immediate action dependence.
Training and ecology respond to every realized action. B − ablation
therefore estimates the total effect of changing this selector. Social
inputs continue to train both components and affect the bootstrap even
in the ablation, and the experiment leaves the effect of information
content unresolved.

### Capacity, water and food

Mean occupancy counts retained rows per living agent per tick. Evictions
and resource quantities are means of case totals across seeds. All
cases satisfied the 256-row limit and every recorded resource balance.
There were zero rejected supply offers.

| Arm | Base rows | Residual rows | Base evictions | Residual evictions | Water added | Water drunk | Water remaining | Food added | Food eaten | Food remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 49.89 | 0.00 | 58.4 | 0.0 | 11468.2 | 11723.4 | 344.8 | 11504.6 | 11743.2 | 361.4 |
| B | 47.15 | 57.35 | 11466.8 | 16062.2 | 11507.6 | 11741.0 | 366.6 | 11531.0 | 11767.0 | 364.0 |
| B-choice-ablation | 47.41 | 57.76 | 11632.6 | 16180.6 | 11505.2 | 11770.8 | 334.4 | 11530.0 | 11794.8 | 335.2 |

Per-case denominators, balance totals, occupancy, population and the
complete seed contrasts are in the three CSV outputs. The implementation
commit and checksums are in the analysis manifest. Reproducibility and
archive preservation receipts are saved alongside it.

The primary cases used 1018.3 summed case wall seconds
and peaked at 575 MB process RSS. The compressed
primary streams occupy 94.3 MB.

A next experiment could preregister a row-matched shuffled-input control
to test information content if the decision warrants additional
ecological seeds. This design would answer a different question from
switching off the residual at action choice.
