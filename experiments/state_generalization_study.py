"""Versioned, bounded v084 learning architecture experiment."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import argparse
import json
import platform
import sys

from config import Config
from experiments.dense_resource_study import settings
from experiments.dynamic_resource_study import schedule_for as historical_schedule
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.resource_ecology_experiments import ecology_config, fingerprint, initial_agents, peak
from experiments.social_learning_experiments import fingerprints
from experiments.social_verification import digest as state_digest
from simulation.shared_learning_observer import SharedLearningObserver, StudyWriter, EDGES
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig

ROOT = Path('data/state_generalization_v084')
OUTPUT = Path('analysis/state_generalization_v084')
DESIGN = Path('experiments/state_generalization_design.json')
ARCHITECTURES = ('Q0', 'Q1')


def source_hashes():
    files = [DESIGN, Path(__file__), Path('config.py'), Path('experiments/state_generalization_analysis.py'),
             Path('experiments/state_generalization_replay.py'), Path('experiments/auditory_policy.py'),
             Path('experiments/social_learning_experiments.py'), Path('experiments/social_verification.py'),
             Path('experiments/dense_resource_study.py'), Path('experiments/dynamic_resource_study.py'),
             Path('experiments/dynamic_resource_design.json'), Path('experiments/resource_ecology_experiments.py'),
             Path('experiments/dynamic_resource_metrics.py'), Path('experiments/analyze_resource_ecology.py'),
             Path('experiments/future_resource_io.py')]
    for folder in ('agents', 'simulation', 'systems', 'world'):
        files.extend(sorted(Path(folder).glob('*.py')))
    return {str(p): digest(p) for p in files}


def preregister(root):
    rules = json.loads(DESIGN.read_text())
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'preregistration.json').exists():
        raise ValueError('Preregistration already exists')
    schedules = {}
    for seed in (0, 35, *rules['calibration']['seeds'], *rules['pilot']['seeds'], *rules['primary']['seeds']):
        for ecology in rules['ecologies']:
            schedule = schedule_for(seed, ecology)
            p = root / 'schedules' / f'{ecology}_{seed}.json'
            save_json(p, {'checksum': schedule.checksum(), **schedule.payload()})
            schedules[str(p)] = digest(p)
    save_json(root / 'preregistration.json', {'design': rules, 'design_sha256': digest(DESIGN),
        'sources': source_hashes(), 'schedules': schedules, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version, 'platform': platform.platform()})


def plan(root):
    receipt = json.loads((root / 'preregistration.json').read_text())
    if receipt['design_sha256'] != digest(DESIGN) or receipt['design'] != json.loads(DESIGN.read_text()):
        raise ValueError('Frozen design changed')
    verify_hashes(receipt['sources'])
    return receipt


def schedule_for(seed, ecology):
    return historical_schedule(seed, {'E2': 'D0', 'D2': 'D2'}[ecology])


def case_path(root, phase, ecology, architecture, mode, seed):
    return root / phase / f'{ecology}_{architecture}_{mode}_{seed}' / 'metadata.json'


def read_case(path):
    meta = json.loads(path.read_text())
    if meta['version'] != '0.8.4' or not meta['completed']:
        raise ValueError('Recording incomplete')
    files = {kind: path.parent / (kind + '.csv.gz') for kind in meta['files']}
    verify_hashes({str(files[k]): record['sha256'] for k, record in meta['files'].items()})
    return meta, files


def gate(root, phase):
    receipt = json.loads((root / (phase + '.json')).read_text())
    if receipt['preregistration_sha256'] != digest(root / 'preregistration.json') or not receipt['passed']:
        raise ValueError(f'{phase} did not pass')
    verify_hashes(receipt['inputs'])


def run_case(root, frozen, phase, ecology, architecture, mode, seed, ticks, observe=True):
    rules = frozen['design']
    if ecology not in rules['ecologies'] or architecture not in ARCHITECTURES or mode not in rules['modes']:
        raise ValueError('Unregistered ecology, architecture or mode')
    if phase in ('calibration', 'pilot', 'primary'):
        spec = rules[phase]
        if seed not in spec['seeds'] or mode not in spec['modes'] or ticks != spec['ticks'] or not observe:
            raise ValueError('Unregistered combination')
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=ticks)
    schedule = schedule_for(seed, ecology)
    schedule_path = root / 'schedules' / f'{ecology}_{seed}.json'
    verify_hashes({str(schedule_path): frozen['schedules'][str(schedule_path)]})
    if json.loads(schedule_path.read_text())['checksum'] != schedule.checksum():
        raise ValueError('Schedule differs from preregistration')
    kwargs = dict(settings(mode), resource_ecology=ecology_config('E2'),
                  physical_architecture=architecture)
    if ecology == 'D2':
        kwargs['dynamic_resource'] = DynamicResourceConfig(50)
    path = case_path(root, phase, ecology, architecture, mode, seed)
    start, cpu = perf_counter(), process_time()
    action_hash = sha256()
    def events(event):
        if event.kind != 'agent_step':
            return
        d = event.details
        after = d['after']
        payload = (event.tick, event.agent_id, event.x, event.y, d['action'], d['signal_emitted'],
                   after['x'], after['y'], after['age'], after['hunger'], after['thirst'], after['energy'], after['alive'])
        action_hash.update(json.dumps(payload, separators=(',', ':')).encode())
    with ExitStack() as stack:
        if observe:
            writer = StudyWriter(stack, path.parent)
            observer = SharedLearningObserver(writer, architecture, mode, schedule)
            kwargs.update(resource_observer=observer, social_learning_observer=observer)
            action_hash = observer.action_sha
        else:
            observer = writer = None
            kwargs['event_sink'] = events
        sim = Simulation(cfg, **kwargs)
        if ecology == 'D2' and sim.resource_system.schedule.checksum() != schedule.checksum():
            raise ValueError('Runtime D2 schedule mismatch')
        initial = fingerprints(sim, True)
        initialization = initial_agents(sim)
        checkpoints = {0: fingerprint(sim)}
        actions = {0: action_hash.hexdigest()}
        for _ in range(ticks):
            if not sim.population:
                break
            sim.step()
            if sim.tick % 100 == 0:
                checkpoints[sim.tick] = fingerprint(sim)
                actions[sim.tick] = action_hash.hexdigest()
                print(phase, ecology, architecture, mode, seed, sim.tick, sim.population, flush=True)
        checkpoints[sim.tick] = fingerprint(sim)
        actions[sim.tick] = action_hash.hexdigest()
        if observer:
            observer.finish(sim)
            if observer.total['updates'] != sim.statistics.total_learning_updates:
                raise ValueError('TD accounting mismatch')
        final = state_digest(sim)
    meta = {'version': '0.8.4', 'completed': True, 'phase': phase, 'ecology': ecology,
        'architecture': architecture, 'mode': mode, 'seed': seed, 'tick': sim.tick,
        'config': asdict(cfg), 'social_config': asdict(sim.social_config), 'social_mode': sim.social_learning.mode,
        'schedule_sha256': schedule.checksum(), 'initial_agents_rng_sha256': initialization,
        'fingerprints': {'initial_ecology': initial, 'checkpoints': checkpoints, 'action_checkpoints': actions,
                         'ecological_final': final},
        'action_sha256': action_hash.hexdigest(), 'statistics': asdict(sim.statistics),
        'totals': dict(observer.total) if observer else {}, 'histogram_edges': EDGES,
        'preregistration_sha256': digest(root / 'preregistration.json'),
        'files': {k: {'sha256': digest(p), 'bytes': p.stat().st_size, 'rows': writer.counts[k]}
                  for k, p in writer.paths.items()} if writer else {},
        'runtime': {'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu, 'peak_bytes': peak()}}
    save_json(path, meta)
    return path


def validate(root, frozen):
    inputs = {}
    comparisons = []
    for ecology, seed, archive in [('E2', 0, Path('data/resource_ecology_v080/pilot')),
                                  ('D2', 35, Path('data/dynamic_resource_v083/pilot'))]:
        for mode in 'ABC':
            path = run_case(root, frozen, 'historical', ecology, 'Q0', mode, seed, 100)
            archived = archive / f'{ecology}_{mode}_seed_{seed}.csv.gz.metadata.json'
            a, b = [json.loads(p.read_text()) for p in (path, archived)]
            for key in ('fingerprints', 'action_sha256', 'statistics'):
                if a[key] != b[key]:
                    raise ValueError(f'Historical Q0 mismatch: {archived} {key}')
            inputs.update({str(p): digest(p) for p in (path, archived)})
            comparisons.append({'ecology': ecology, 'mode': mode, 'exact_archive': str(archived)})
    for mode in 'ABC':
        paths = [run_case(root, frozen, phase, 'D2', 'Q1', mode, 0, 30, phase != 'observer_off')
                 for phase in ('observer_off', 'observer_on', 'observer_repeat')]
        a, b, c = [json.loads(p.read_text()) for p in paths]
        for key in ('fingerprints', 'action_sha256', 'statistics'):
            if not a[key] == b[key] == c[key]:
                raise ValueError('Observer or repeat changed Q1 state/actions')
        if b['files'] != c['files']:
            raise ValueError('Q1 repeated streams differ')
        inputs.update({str(p): digest(p) for p in paths})
        comparisons.append({'ecology': 'D2', 'mode': mode, 'on_off_exact': True, 'repeat_exact': True})
    save_json(root / 'validation.json', {'passed': True, 'inputs': inputs, 'comparisons': comparisons,
        'preregistration_sha256': digest(root / 'preregistration.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--phase', choices=('preregister', 'validate', 'calibration', 'pilot', 'primary'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    args = parser.parse_args()
    if args.phase == 'preregister':
        preregister(args.root)
        return
    frozen = plan(args.root)
    if args.phase == 'validate':
        validate(args.root, frozen)
        return
    spec = frozen['design'][args.phase]
    seeds = spec['seeds'] if args.seeds is None else args.seeds
    if len(seeds) != len(set(seeds)) or not set(seeds) <= set(spec['seeds']):
        parser.error('Unregistered or repeated seeds')
    gate(args.root, {'calibration': 'validation', 'pilot': 'calibration_review', 'primary': 'pilot_review'}[args.phase])
    for seed in sorted(seeds):
        for ecology in frozen['design']['ecologies']:
            for architecture in ARCHITECTURES:
                for mode in spec['modes']:
                    run_case(args.root, frozen, args.phase, ecology, architecture, mode, seed, spec['ticks'])


if __name__ == '__main__':
    main()
