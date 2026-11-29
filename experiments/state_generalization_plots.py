"""Render v084 seed-level comparisons and passive learning diagnostics."""
from pathlib import Path
from time import perf_counter
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.state_generalization_study import OUTPUT
from simulation.shared_learning_observer import EDGES

COLORS = {'Q0': '#566679', 'Q1': '#127783'}
MODE_COLORS = {'A': '#466a8a', 'B': '#aa6629', 'C': '#79518c'}
ECOLOGIES = ('E2', 'D2')
MODES = 'ABC'


def render(output=OUTPUT):
    out = output / 'figures'
    out.mkdir(parents=True, exist_ok=False)
    primary = output / 'primary'
    receipt = json.loads((primary / 'receipt.json').read_text())
    verify_hashes(receipt['outputs'])
    start = perf_counter()
    runs = pd.read_csv(primary / 'runs.csv')
    ticks = pd.read_csv(primary / 'timeseries.csv')
    paired = pd.read_csv(primary / 'paired_by_seed.csv')
    hist = pd.read_csv(primary / 'histograms.csv')
    life = pd.read_csv(primary / 'individuals.csv')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': .22, 'figure.facecolor': 'white', 'font.size': 10})
    def save(fig, name, title, note='Points show seeds 40, 41, 42. Bars show mean ± sample SD.'):
        fig.suptitle(title, fontsize=15, y=.97)
        fig.text(.5, .01, note, ha='center', va='bottom', fontsize=9)
        fig.tight_layout(rect=(.01, .06, .99, .92))
        fig.savefig(out / (name + '.png'), dpi=180)
        plt.close(fig)

    def outcomes(name, title, metrics, frame=runs, modes=MODES, archs=('Q0','Q1'), note=None):
        fig, axes = plt.subplots(len(metrics), 2, figsize=(11, 2.6 * len(metrics) + 1.6), squeeze=False)
        for i, (metric, label, scale) in enumerate(metrics):
            for j, ecology in enumerate(ECOLOGIES):
                ax = axes[i, j]
                for k, architecture in enumerate(archs):
                    for m, mode in enumerate(modes):
                        rows = frame[(frame.ecology == ecology) & (frame.architecture == architecture) & (frame['mode'] == mode)]
                        values = rows[metric].dropna().to_numpy() * scale
                        if not len(values):
                            continue
                        x = m + (.18 * (2*k-1) if len(archs) == 2 else 0)
                        color = COLORS[architecture]
                        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else None,
                                    fmt='o', color=color, capsize=4, label=architecture if m == 0 else None)
                        ax.scatter(x + np.linspace(-.035,.035,len(values)), values, s=14, alpha=.65, color=color)
                ax.set(xticks=range(len(modes)), xticklabels=list(modes), xlim=(-.46,len(modes)-.54), ylabel=label)
                if not i:
                    ax.set_title(ecology)
                    ax.legend(frameon=False)
        if note is None:
            save(fig, name, title)
        else:
            save(fig, name, title, note)

    def trajectories(frame, name, title, label, y, x='tick'):
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, squeeze=False)
        for i, ecology in enumerate(ECOLOGIES):
            for j, mode in enumerate(MODES):
                ax = axes[i, j]
                for architecture in COLORS:
                    s = frame[(frame.ecology == ecology) & (frame.architecture == architecture) & (frame['mode'] == mode)]
                    stats = s.groupby(x)[y].agg(['mean','std'])
                    coord, mean, sd = stats.index.to_numpy(), stats['mean'].to_numpy(), stats['std'].to_numpy()
                    ax.plot(coord, mean, color=COLORS[architecture], label=architecture)
                    ax.fill_between(coord, mean-sd, mean+sd, color=COLORS[architecture], alpha=.14)
                ax.set(title=f'{ecology} / {mode}', xlabel='Tick', ylabel=label)
                if i == j == 0:
                    ax.legend(frameon=False)
        save(fig, name, title, 'Lines show equal-seed means. Shading shows sample SD across three ecological seeds.')

    outcomes('water_acquisition','Actual water acquisition', [('water_per_decision','Water per 1,000 decisions',1000),
             ('equal_agent_water','Equal-agent water per 1,000',1000),('water_per_attempt','Success per drink attempt (%)',100)])
    survival = []
    for keys, group in life[life.founder == 1].groupby(['ecology','architecture','mode','seed']):
        duration = group.duration.to_numpy()
        censored = group.censored.to_numpy().astype(bool)
        for t in range(501):
            survival.append((*keys, t, np.mean((duration > t) | (censored & (duration == t)))))
    survival = pd.DataFrame(survival, columns=['ecology','architecture','mode','seed','tick','alive'])
    trajectories(survival,'founder_survival','Survival of the original 100 founders','Founder fraction','alive')
    trajectories(ticks,'population','Living population','Individuals','population')
    outcomes('experience_reuse','Updated values available at actual decisions',
             [('updated_prediction_rate','Any trained component (%)',100),('exact_reuse_rate','Trained exact row (%)',100),
              ('first_full_transfer_rate','First full with cross-suffix base (%)',100)],
             note='Points show seeds 40, 41, 42. Bars show mean ± sample SD. Cross-suffix transfer applies to Q1/B and Q1/C.')
    outcomes('occupancy','Mean retained rows per living agent',
             [(f'{part}_mean_occupancy',f'{part.capitalize()} rows',1) for part in ('full','base','residual','total')])
    outcomes('evictions','Physical Q evictions per run',
             [(f'{part}_evictions',f'{part.capitalize()} evictions',1) for part in ('full','base','residual')])
    outcomes('first_visits','First encounters per agent', [('first_x_rate','Original X first visit (%)',100),
             ('first_full_rate','Full state first visit (%)',100)])
    labels = [f'<{EDGES[0]:g}', *[f'{v:g}' for v in EDGES]]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    for i, ecology in enumerate(ECOLOGIES):
        for j, mode in enumerate(MODES):
            ax = axes[i, j]
            for architecture in COLORS:
                frame = hist[(hist.ecology == ecology) & (hist.architecture == architecture) &
                             (hist['mode'] == mode) & (hist.metric == 'td_error')].copy()
                frame['fraction'] = frame['count'] / frame.groupby('seed')['count'].transform('sum')
                series = frame.pivot(index='seed', columns='bin', values='fraction').reindex(columns=range(len(labels))).fillna(0)
                mean, sd = series.mean(), series.std(ddof=1)
                ax.errorbar(range(len(labels)), mean, yerr=sd, fmt='.-', capsize=2,
                            color=COLORS[architecture], label=architecture)
            ax.set(title=f'{ecology} / {mode}',ylabel='Fraction of TD updates',xticks=range(0,len(labels),2),
                   xticklabels=labels[::2], xlabel='Lower bin edge')
            ax.tick_params(axis='x', labelrotation=35)
            if i == j == 0:
                ax.legend(frameon=False)
    save(fig,'td_errors','Signed TD error by physical learning architecture',
         'Fixed bins include both tails. Each seed is normalized by its actual TD updates before averaging.')
    outcomes('residual_magnitude','Social residual contributions in Q1',
             [('mean_residual_linf','Mean maximum |residual Q|',1),('nonzero_residual_rate','Nonzero decisions (%)',100)],
             modes='BC', archs=('Q1',))
    outcomes('greedy_changes','Action dependence on social residuals in Q1',
             [('greedy_change_rate','Greedy set changes (%)',100),('exploit_outside_base_rate','Exploit outside base set (%)',100),
              ('residual_policy_tv','Policy total variation',1)], modes='BC', archs=('Q1',))

    def effects(name, title, keys):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        metrics = [('water_per_decision','Water per 1,000 decisions',1000),
                   ('equal_agent_water','Equal-agent water per 1,000',1000),
                   ('founder_rmst','Founder restricted survival (ticks)',1)]
        for ax, (metric, label, scale) in zip(axes,metrics):
            ax.axhline(0, color='#3d4754', lw=1)
            for i, ecology in enumerate(ECOLOGIES):
                for j, key in enumerate(keys):
                    rows = paired[(paired.ecology == ecology) & (paired.contrast == key) & (paired.metric == metric)]
                    v = rows.difference.dropna().to_numpy() * scale
                    if not len(v):
                        continue
                    x = i + (j - (len(keys)-1)/2)*.22
                    c = MODE_COLORS[MODES[j]]
                    ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v)>1 else None,
                                fmt='o', color=c, capsize=4, label=key if not i else None)
                    ax.scatter(x+np.linspace(-.045,.045,len(v)),v,color=c,s=16,alpha=.65)
            ax.set(xticks=[0,1],xticklabels=ECOLOGIES,xlim=(-.45,1.45),ylabel=label)
        axes[-1].legend(frameon=False,fontsize=8)
        save(fig,name,title,'Each point is a matched ecological-seed difference. Error bars show sample SD across seeds.')
    effects('architecture_effects','Q1 minus Q0 within each social mode', ['Q1-Q0/A','Q1-Q0/B','Q1-Q0/C'])
    effects('perception_interaction','Perception contrast and its change under Q1', ['B-A/Q0','B-A/Q1','perception_interaction'])
    effects('memory_interaction','Memory contrast and its change under Q1', ['C-B/Q0','C-B/Q1','memory_interaction'])
    outcomes('vocal_diagnostics','Passive vocal and auditory observations',
             [('signals_rate','Emitted / decision (%)',100),('identified_rate','Identified / decision (%)',100),
              ('masked_rate','Masked / decision (%)',100),('final_vocal_rows','Final vocal Q rows / agent',1)])
    save_json(out / 'receipt.json', {'inputs': receipt['outputs'], 'sources': {__file__: digest(__file__)},
             'files': {str(p):digest(p) for p in sorted(out.glob('*.png'))}, 'wall_seconds': perf_counter()-start,
             'dpi': 180})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    render(**vars(p.parse_args()))
