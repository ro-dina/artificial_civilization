"""v083 actual ecological outcomes, seed variation and transition diagnostics."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from world.resource_ecology import spatial_weights
from experiments.dynamic_resource_study import ROOT, OUTPUT, plan, schedule_for, peak
from experiments.future_resource_io import digest, save_json, save_csv

CONDITIONS = ('D0', 'D1', 'D2', 'D3')
COLORS = dict(zip(CONDITIONS, plt.get_cmap('tab10').colors[:4]))
MODES = dict(zip('ABC', plt.get_cmap('tab10').colors[4:7]))


def run(root=ROOT, output=OUTPUT):
    root, output = Path(root), Path(output); rules = plan(root); start = perf_counter()
    folder = output / 'primary'; out = output / 'figures'
    if out.exists(): raise ValueError('Refusing figure overwrite')
    out.mkdir(parents=True); inputs = {}; skipped = {}
    def read(name):
        p = folder / (name + '.csv'); inputs[str(p)] = digest(p); return pd.read_csv(p)
    runs, resource, ticks, dynamic, life = [read(n) for n in ('runs', 'resource_timeseries', 'timeseries', 'dynamic_timeseries', 'individuals')]
    transitions, adaptation, paired, interaction = [read(n) for n in ('transition_seed_summary', 'adaptation_by_seed', 'paired_by_seed', 'interactions_by_seed')]
    # Keep the frozen per-window availability summaries. For lines across
    # windows, use the SAME events: tick500 has only a complete before window.
    event_windows = read('transition_windows')
    event_keys = ['condition', 'mode', 'seed', 'transition_tick']
    complete = event_windows.groupby(event_keys).agg(windows=('window', 'nunique'), complete=('complete', 'all')).reset_index()
    complete = complete[complete.windows.eq(4) & complete.complete]
    common = event_windows.merge(complete[event_keys], on=event_keys, how='inner', validate='many_to_one')
    window_metrics = [c for c in common.select_dtypes('number') if c not in ('seed', 'transition_tick', 'window_start', 'window_end', 'expected_ticks', 'observed_ticks')]
    transitions = common.groupby(['condition', 'mode', 'seed', 'window'], sort=True)[window_metrics].mean().reset_index()
    counts = common.groupby(['condition', 'mode', 'seed', 'window']).size().rename('paired_events').reset_index()
    transitions = transitions.merge(counts, on=['condition', 'mode', 'seed', 'window'], validate='one_to_one')
    paired_display = output / 'transition_paired_window_seed_summary.csv'
    if paired_display.exists():
        if paired_display.read_text() != transitions.to_csv(index=False, float_format='%.12g', lineterminator='\n'):
            raise ValueError('Existing paired display table differs; refusing overwrite')
    else:
        save_csv(paired_display, transitions)
    inputs[str(paired_display)] = digest(paired_display)
    scope = 'Primary: ecological seeds30/31/32; n=3 per condition/mode;500 ticks; mean ± sample SD. No decision-level significance. Q capacity256 unchanged.'
    def finish(fig, name, title, extra=''):
        fig.suptitle(title, fontsize=12)
        fig.text(.5, .01, '\n'.join(textwrap.wrap(scope + ' ' + extra, 140)), ha='center', va='bottom', fontsize=8)
        fig.tight_layout(rect=(0, .12, 1, .93)); fig.savefig(out / (name + '.png'), dpi=180); plt.close(fig)
    def trajectories(frame, metrics, name, title, extra=''):
        fig, axes = plt.subplots(len(metrics), 3, figsize=(15, 3.6 * len(metrics) + 1), squeeze=False)
        for j, mode in enumerate('ABC'):
            for i, metric in enumerate(metrics):
                ax = axes[i, j]
                for condition in CONDITIONS:
                    g = frame[frame.condition.eq(condition) & frame['mode'].eq(mode)]
                    s = g.groupby('tick')[metric].agg(['mean', 'std'])
                    x, y, sd = s.index.to_numpy(), s['mean'].to_numpy(), s['std'].to_numpy()
                    ax.plot(x, y, color=COLORS[condition], label=condition)
                    ax.fill_between(x, y - sd, y + sd, color=COLORS[condition], alpha=.12)
                ax.set(title=mode + ': ' + metric, xlabel='Tick', ylabel=metric); ax.legend(fontsize=7)
        finish(fig, name, title, 'Actual recorded ticks only; no invented post-extinction supply. ' + extra)
    def bars(frame, metrics, name, title, extra=''):
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            for i, condition in enumerate(CONDITIONS):
                for j, mode in enumerate('ABC'):
                    values = frame[frame.condition.eq(condition) & frame['mode'].eq(mode)][metric].dropna()
                    x = i + (j - 1) * .21
                    if len(values):
                        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else None, fmt='o', capsize=3, color=MODES[mode])
                        ax.scatter(x + np.linspace(-.035, .035, len(values)), values, s=11, color=MODES[mode], alpha=.65)
                    else: ax.text(x, .45, 'NA', transform=ax.get_xaxis_transform(), ha='center', fontsize=7)
            ax.set_xticks(range(4), CONDITIONS); ax.set(title=metric, ylabel=metric, xlim=(-.5, 3.5))
        axes[0, -1].legend(handles=[plt.Line2D([], [], marker='o', color=MODES[m], label=m) for m in 'ABC'], fontsize=8)
        finish(fig, name, title, extra)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, condition in zip(axes, CONDITIONS):
        s = schedule_for(30, condition, rules)
        for i in range(4):
            xy = np.asarray([centers[i] for centers in s.centers]); ax.plot(xy[:, 0], xy[:, 1], 'o-', ms=3, label=f'patch{i}')
            ax.scatter(xy[0, 0], xy[0, 1], marker='s', s=40, color='black')
            ax.annotate('0', xy[0], fontsize=7)
        ax.set(title=f'{condition}; interval={s.interval}', xlim=(-.5, 39.5), ylim=(29.5, -.5), xlabel='x', ylabel='y'); ax.legend(fontsize=7)
    finish(fig, 'patch_trajectories', 'Exogenous patch-center trajectories: example seed30', 'Squares mark starting centers. Same stored schedule for A/B/C; reflects at bounds. Existing resources do not move.')
    fig, axes = plt.subplots(3, 4, figsize=(15, 11))
    for j, condition in enumerate(CONDITIONS):
        s = schedule_for(30, condition, rules)
        for i, tick in enumerate((0, 100, 250)):
            weights = np.asarray(spatial_weights(s.geometry(tick), .75)).reshape(30, 40)
            im = axes[i, j].imshow(weights, origin='upper', cmap='viridis', vmin=0)
            axes[i, j].set(title=f'{condition} seed30 tick{tick}', xlabel='x', ylabel='y')
            fig.colorbar(im, ax=axes[i, j], fraction=.046, label='Normalized productivity')
    finish(fig, 'productivity_maps', 'Current regeneration weights; shared food/water geography', 'Diagnostic schedule maps, not resource quantities and never Brain-visible.')
    trajectories(resource, ['food_stock', 'water_stock'], 'resource_stock', 'Actual resource stocks under moving productivity')
    trajectories(resource, ['food_attempted', 'food_realized', 'water_attempted', 'water_realized'], 'supply_accounting', 'Attempted and realized regeneration; saturation changes eligibility')
    trajectories(ticks, ['population'], 'population', 'Population trajectories; growth is not individual survival')
    bars(runs, ['water_per_decision', 'mean_individual_water_rate', 'water_success_per_attempt'], 'water_acquisition', 'Actual water acquisition: distinct decision, actor and attempt denominators')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, mode in zip(axes, 'ABC'):
        for condition in CONDITIONS:
            curves = []
            for seed in rules['primary_seeds']:
                g = life[life.condition.eq(condition) & life['mode'].eq(mode) & life.seed.eq(seed) & life.founder.eq(1)]
                duration = g.duration.to_numpy(); censor = g.censored.to_numpy().astype(bool)
                curves.append([np.mean((duration > t) | (censor & (duration >= t))) for t in range(501)])
            values = np.asarray(curves); mean = values.mean(axis=0); sd = values.std(axis=0, ddof=1)
            ax.plot(range(501), mean, label=condition, color=COLORS[condition]); ax.fill_between(range(501), mean - sd, mean + sd, color=COLORS[condition], alpha=.1)
        ax.set(title=mode, xlabel='Founder follow-up ticks', ylabel='Founder survival fraction', ylim=(-.03, 1.03)); ax.legend(fontsize=7)
    finish(fig, 'founder_survival', 'Original100 founders/run; administrative survivors censored at500')
    bars(runs, ['dehydration_deaths', 'starvation_deaths', 'founder_rmst'], 'dehydration_deaths', 'Actual death causes and founder restricted mean survival')
    trajectories(resource, ['water_effective_cells', 'water_HHI'], 'resource_inequality', 'Spatial water concentration: effective cells and HHI')
    bars(runs, ['water_rate_gini', 'mean_observed_lifetime_water'], 'access_inequality', 'Actor access-rate inequality and observed lifetime acquisition', 'Censored living agents remain in observed totals; this is not full lifetime fitness.')
    trajectories(dynamic, ['mean_current_distance', 'mean_former_distance'], 'patch_proximity', 'Actual origin distance to productive patch footprints', 'Former=previous epoch; NA before first movement and throughout D0. Distance0 means inside footprint.')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5)); windows = ('before', 'immediate', 'intermediate', 'late')
    for ax, mode in zip(axes, 'ABC'):
        for condition in CONDITIONS[1:]:
            g = transitions[transitions.condition.eq(condition) & transitions['mode'].eq(mode)]
            s = g.groupby('window').water_per_decision.agg(['mean', 'std']).reindex(windows)
            ax.errorbar(range(4), s['mean'], yerr=s['std'], fmt='o-', capsize=3, color=COLORS[condition], label=condition)
        ax.set_xticks(range(4), windows, rotation=15); ax.set(title=mode, ylabel='Actual water / decision'); ax.legend(fontsize=8)
    finish(fig, 'transition_acquisition', 'Acquisition around transitions: same complete events across all windows', 'Equal-event within seed then seed mean/SD. Paired display uses4/9/19 events per seed in D1/D2/D3, excludes500; original all-available summaries preserved. Late=last10 ticks before next change.')
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for i, metric in enumerate(('signals_emitted_per_decision', 'identified_per_decision', 'masked_per_decision')):
        for ax, mode in zip(axes[i], 'ABC'):
            for condition in CONDITIONS[1:]:
                g = transitions[transitions.condition.eq(condition) & transitions['mode'].eq(mode)]
                s = g.groupby('window')[metric].agg(['mean', 'std']).reindex(windows)
                ax.errorbar(range(4), s['mean'], yerr=s['std'], fmt='o-', capsize=3, color=COLORS[condition], label=condition)
            ax.set_xticks(range(4), windows, rotation=15); ax.set(title=mode + ': ' + metric, ylabel='Per actual decision'); ax.legend(fontsize=7)
    finish(fig, 'transition_vocal', 'Passive vocal exposure around changing productivity', 'Same complete events across windows (4/9/19 per seed), equal-event within seed then equal-seed. Correlations are not evidence of intentional communication.')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for j, mode in enumerate('ABC'):
        for i, condition in enumerate(CONDITIONS[1:]):
            g = adaptation[adaptation.condition.eq(condition) & adaptation['mode'].eq(mode)]
            x = i + (j - 1) * .2
            for ax, metric in zip(axes, ('mean_observed_lag', 'measured_lag_n')):
                values = g[metric].dropna()
                if len(values): ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt='o', color=MODES[mode], capsize=3)
                else: ax.text(x, .5, 'NA', transform=ax.get_xaxis_transform(), fontsize=7)
    for ax, title in zip(axes, ('Observed lag: no-drop=0; recovered block-end offset', 'Number of measured lags per ecological run')):
        ax.set_xticks(range(3), CONDITIONS[1:]); ax.set_title(title, fontsize=9); ax.set_xlim(-.5, 2.5)
    axes[-1].legend(handles=[plt.Line2D([], [], marker='o', color=MODES[m], label=m) for m in 'ABC'], fontsize=8)
    finish(fig, 'adaptation_latency', 'Bounded recovery proxy; status counts and missingness retained', 'Among measurable transitions only, not mean latency of all events. No detectable drop does not demonstrate adaptation; unresolved/admin cases stay NA.')
    def effects(frame, contrasts, name, title, ylabel):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, metric in zip(axes, ('water_per_decision', 'mean_individual_water_rate', 'founder_rmst')):
            for j, contrast in enumerate(contrasts):
                for i, condition in enumerate(CONDITIONS):
                    values = frame[frame.condition.eq(condition) & frame.contrast.eq(contrast) & frame.metric.eq(metric)].difference.dropna()
                    if len(values):
                        x = i + (j - (len(contrasts) - 1) / 2) * .15
                        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt='o', capsize=3, color=plt.get_cmap('tab10').colors[j])
                        ax.scatter(x + np.linspace(-.025, .025, len(values)), values, s=10, color=plt.get_cmap('tab10').colors[j])
            ax.axhline(0, color='grey', lw=.8); ax.set_xticks(range(4), CONDITIONS); ax.set(title=metric, ylabel=ylabel, xlim=(-.5, 3.5))
        axes[-1].legend(handles=[plt.Line2D([], [], color=plt.get_cmap('tab10').colors[j], marker='o', label=c) for j, c in enumerate(contrasts)], fontsize=8)
        finish(fig, name, title, 'Paired ecological seeds; total mode intervention effects include representation/learning-history and population/supply feedback.')
    effects(paired, ('B-A', 'C-A'), 'paired_social_effects', 'Actual ecological outcomes: B−A and C−A', 'Paired difference')
    effects(paired, ('C-B',), 'memory_increment', 'Additional memory mode: C−B', 'Paired difference')
    effects(interaction, ('B-A', 'C-A', 'C-B'), 'speed_interactions', 'Change in social-mode contrast relative to static D0', 'Dynamic contrast − D0 contrast')
    bars(runs, ['first_state_fraction', 'q_mean_state_visits', 'q_mean_occupancy', 'q_evictions_per_decision'], 'q_fragmentation', 'Unchanged tabular Q: novelty, visits, occupancy and eviction')
    bars(runs, ['emission_rate', 'identified_fraction', 'masked_fraction', 'mean_vocal_q_rows_final'], 'vocal_exposure', 'Passive Vocal Q diagnostics; no signal meanings')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, filename, title in zip(axes, ('probes', 'memory_probes'), ('Same original X, varying social input', 'Same X/B, varying remembered direction')):
        frame = read(filename)
        for j, mode in enumerate('BC'):
            for i, condition in enumerate(CONDITIONS):
                g = frame[frame.condition.eq(condition) & frame['mode'].eq(mode) & frame.min_visits.eq(2) & frame.tick.eq(500)]
                values = (g.tv_sum / g.pairs.replace(0, np.nan)).dropna()
                x = i + (j - .5) * .15
                if len(values): ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt='o', color=MODES[mode], capsize=3)
                else: ax.text(x, .45, 'NA', transform=ax.get_xaxis_transform(), ha='center', fontsize=7)
        ax.set_xticks(range(4), CONDITIONS); ax.set(title=title, ylabel='Retained trained-row policy TV', xlim=(-.5, 3.5))
    axes[0].legend(handles=[plt.Line2D([], [], marker='o', color=MODES[m], label=m) for m in 'BC'], fontsize=8)
    finish(fig, 'policy_dependence', 'Read-only Q comparisons: ≥2 visits and ≥1 actual update', 'Observed retained rows only; support counts in CSV. B has no memory suffix; its memory-only comparison is NA, not zero.')
    save_json(out / 'receipt.json', {'version': '0.8.3', 'inputs': inputs, 'source_sha256': {__file__: digest(__file__)},
        'wall_seconds': perf_counter() - start, 'peak_memory_bytes': peak(), 'skipped': skipped,
        'files': {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size} for p in sorted(out.glob('*.png'))}})


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, default=ROOT); p.add_argument('--output', type=Path, default=OUTPUT)
    try: run(**vars(p.parse_args()))
    except (ValueError, OSError, KeyError) as error: p.error(str(error))


if __name__ == '__main__': main()
