"""Run the frozen D2 choice-ablation experiment and its compatibility gate."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
import argparse
import json
import subprocess
import sys

from config import Config
from experiments.dense_resource_study import settings
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.resource_ecology_experiments import ecology_config, fingerprint, initial_agents, peak
from experiments.social_learning_experiments import fingerprints
from experiments.social_verification import digest as state_digest
from experiments.state_generalization_study import schedule_for
from experiments.state_generalization_analysis import inspect_case
from simulation.choice_ablation_observer import ChoiceAblationObserver
from simulation.shared_learning_observer import StudyWriter, EDGES
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig

ROOT = Path('data/choice_ablation_v085')
DESIGN = Path('experiments/choice_ablation_design.json')
ARMS = ('A', 'B', 'B-choice-ablation')
IDENTITY_KEYS = ('fingerprints', 'action_sha256', 'statistics')


def head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def preregister(root):
    sources = [p for p in subprocess.check_output(['git', 'ls-files'], text=True).splitlines()
               if p.endswith(('.py', '.json'))]
    source_hashes = {p: digest(p) for p in sources}
    rules = json.loads(DESIGN.read_text())
    seeds = [*rules['primary_seeds'], rules['gate_seed'], 45]
    save_json(root / 'preregistration.json', {'design': rules, 'design_sha256': digest(DESIGN),
        'git_commit': head(), 'sources': source_hashes, 'python': sys.version,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'schedules': {str(seed): schedule_for(seed, 'D2').checksum() for seed in seeds}})


def frozen_plan(root):
    plan = json.loads((root / 'preregistration.json').read_text())
    verify_hashes({**plan['sources'], str(DESIGN): plan['design_sha256']})
    if plan['design'] != json.loads(DESIGN.read_text()):
        raise ValueError('Preregistration design does not match tracked design')
    return plan


def case_path(root, stage, seed, arm):
    return root / stage / f'{seed}_{arm}' / 'metadata.json'


def run_case(root, plan, stage, seed, arm, horizon, *, observe=True, probe=True):
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=horizon)
    schedule = schedule_for(seed, 'D2')
    if schedule.checksum() != plan['schedules'][str(seed)]:
        raise ValueError('Schedule differs from preregistration')
    mode = 'A' if arm == 'A' else 'B'
    actual_architecture = 'Q1-choice-ablation' if arm == 'B-choice-ablation' else 'Q1'
    kwargs = dict(settings(mode), resource_ecology=ecology_config('E2'),
                  dynamic_resource=DynamicResourceConfig(50), physical_architecture=actual_architecture)
    path = case_path(root, stage, seed, arm)
    start, cpu = perf_counter(), process_time()
    action_digest = sha256()

    def events(event):
        if event.kind != 'agent_step':
            return
        details = event.details
        body = details['after']
        payload = (event.tick, event.agent_id, event.x, event.y, details['action'], details['signal_emitted'],
                   body['x'], body['y'], body['age'], body['hunger'], body['thirst'], body['energy'], body['alive'])
        action_digest.update(json.dumps(payload, separators=(',', ':')).encode())

    with ExitStack() as stack:
        writer = observer = None
        if observe:
            writer = StudyWriter(stack, path.parent)
            observer = ChoiceAblationObserver(writer, mode, schedule, probe=probe)
            kwargs.update(resource_observer=observer, social_learning_observer=observer)
            action_digest = observer.action_sha
        else:
            path.parent.mkdir(parents=True, exist_ok=False)
            kwargs['event_sink'] = events
        sim = Simulation(cfg, **kwargs)
        if sim.resource_system.schedule.checksum() != schedule.checksum():
            raise ValueError('Runtime schedule mismatch')
        initial = fingerprints(sim, True)
        initial_rng = initial_agents(sim)
        checkpoints = {0: fingerprint(sim)}
        action_checkpoints = {0: action_digest.hexdigest()}
        for _ in range(horizon):
            if not sim.population:
                break
            sim.step()
            if sim.tick % 100 == 0:
                checkpoints[sim.tick] = fingerprint(sim)
                action_checkpoints[sim.tick] = action_digest.hexdigest()
                print(stage, seed, arm, sim.tick, sim.population, flush=True)
        checkpoints[sim.tick] = fingerprint(sim)
        action_checkpoints[sim.tick] = action_digest.hexdigest()
        if observer:
            observer.finish(sim)
        final = state_digest(sim)
    save_json(path, {
        # Keep the v084 observation schema so its independent accounting is reusable.
        'version': '0.8.4', 'study_version': '0.8.5', 'completed': True, 'ecology': 'D2',
        'arm': arm, 'architecture': 'Q1', 'choice_architecture': actual_architecture, 'mode': mode,
        'seed': seed, 'tick': sim.tick, 'config': asdict(cfg), 'social_config': asdict(sim.social_config),
        'social_policy': asdict(sim.social_policy), 'social_mode': sim.social_learning.mode,
        'resource_ecology': asdict(sim.resource_ecology), 'dynamic_resource': asdict(kwargs['dynamic_resource']),
        'git_commit': plan['git_commit'], 'schedule_sha256': schedule.checksum(),
        'initial_agents_rng_sha256': initial_rng,
        'fingerprints': {'initial_ecology': initial, 'checkpoints': checkpoints,
                         'action_checkpoints': action_checkpoints, 'ecological_final': final},
        'statistics': asdict(sim.statistics), 'action_sha256': action_digest.hexdigest(),
        'totals': dict(observer.total) if observer else {}, 'histogram_edges': EDGES,
        'probe_enabled': bool(observer and observer.probe_enabled),
        'matched_probe': dict(observer.choice_counts) if observer else {},
        'files': {k: {'sha256': digest(p), 'bytes': p.stat().st_size, 'rows': writer.counts[k]}
                  for k, p in writer.paths.items()} if writer else {},
        'preregistration_sha256': digest(root / 'preregistration.json'),
        'runtime': {'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu,
                    'peak_bytes': peak()}})
    return path


def check_probe(meta, record):
    if not meta['probe_enabled']:
        if meta['matched_probe']:
            raise ValueError('Unexpected matched probe counts')
        return
    p = meta['matched_probe']
    n = record['decisions']
    if p['decisions'] != n or p['exploitation'] + p['exploration'] != n:
        raise ValueError('Matched probe did not cover all decisions')
    if not 0 <= p.get('matched_choice_changed', 0) <= min(p['exploitation'], p.get('tie_set_changed', 0)) <= n:
        raise ValueError('Inconsistent matched choice totals')
    if p.get('tie_set_changed', 0) != meta['totals'].get('greedy_set_changed', 0):
        raise ValueError('Tie set metrics disagree')


def validate(root, plan, archive, test_log):
    import re
    rules = plan['design']
    log = test_log.read_text()
    tests = re.search(r'Ran (\d+) tests in ([\d.]+)s', log)
    if not tests or int(tests[1]) != 728 or '\nOK\n' not in log:
        raise ValueError('Complete passing regression suite required before gate')
    inputs = {str(test_log): digest(test_log), str(archive): digest(archive)}
    historic = run_case(root, plan, 'historical', 45, 'B', 100, probe=False)
    previous, current = [json.loads(p.read_text()) for p in (archive, historic)]
    if any(previous[key] != current[key] for key in IDENTITY_KEYS):
        raise ValueError('Historical normal B state/action compatibility failed')
    inputs[str(historic)] = digest(historic)
    seed, ticks = rules['gate_seed'], rules['gate_ticks']
    results = []
    initial = set()
    for arm in ARMS:
        path = run_case(root, plan, 'gate', seed, arm, ticks)
        record, *_ = inspect_case(path, root, ticks)
        meta = json.loads(path.read_text())
        check_probe(meta, record)
        if record['tick'] != ticks or record['population'] <= 0:
            raise ValueError('Short gate did not reach horizon with living agents')
        initial.add((meta['initial_agents_rng_sha256'], meta['fingerprints']['initial_ecology']))
        inputs[str(path)] = digest(path)
        if arm != 'A':
            for stage, observe in [('gate-no-probe', True), ('gate-no-observer', False)]:
                control = run_case(root, plan, stage, seed, arm, ticks, observe=observe, probe=False)
                other = json.loads(control.read_text())
                if any(meta[key] != other[key] for key in IDENTITY_KEYS):
                    raise ValueError('Observation or matched probe changed dynamics')
                if observe and meta['files'] != other['files']:
                    raise ValueError('Repeat observer streams differ')
                inputs[str(control)] = digest(control)
        results.append({'arm': arm, 'decisions': record['decisions'], 'population': record['population'],
                        'max_physical_rows': record['max_physical_rows'], 'matched_probe': meta['matched_probe']})
    if len(initial) != 1:
        raise ValueError('Initial body/world/RNG mismatch')
    save_json(root / 'gate.json', {'passed': True, 'inputs': inputs, 'cases': results,
        'suite_tests': int(tests[1]), 'suite_seconds': float(tests[2]), 'archive_exact': True,
        'probe_observer_exact': True, 'resource_balance': True,
        'preregistration_sha256': digest(root / 'preregistration.json')})


def primary(root, plan, seeds):
    gate = json.loads((root / 'gate.json').read_text())
    if not gate['passed'] or gate['preregistration_sha256'] != digest(root / 'preregistration.json'):
        raise ValueError('Gate did not pass for this protocol')
    verify_hashes(gate['inputs'])
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(plan['design']['primary_seeds']):
        raise ValueError('Expected a unique subset of the registered seeds')
    for seed, arm in product(seeds, ARMS):
        path = case_path(root, 'primary', seed, arm)
        if path.exists():
            from experiments.state_generalization_study import read_case
            meta, _ = read_case(path)
            if meta['preregistration_sha256'] != digest(root / 'preregistration.json') or (meta['seed'], meta['arm']) != (seed, arm):
                raise ValueError('Completed case does not match protocol')
            continue
        if path.parent.exists():
            raise ValueError(f'Incomplete case {path.parent}. Move it aside before resuming.')
        run_case(root, plan, 'primary', seed, arm, plan['design']['ticks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preregister', 'gate', 'primary'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--test-log', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+')
    args = parser.parse_args()
    if args.phase == 'preregister':
        preregister(args.root)
    else:
        plan = frozen_plan(args.root)
        if args.phase == 'gate':
            if args.archive is None or args.test_log is None:
                parser.error('gate requires --archive and --test-log')
            validate(args.root, plan, args.archive, args.test_log)
        else:
            primary(args.root, plan, args.seeds or plan['design']['primary_seeds'])


if __name__ == '__main__':
    main()
