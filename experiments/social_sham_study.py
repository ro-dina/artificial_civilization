"""Freeze existing donor evidence and run only the registered short D2 study."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import argparse
import csv
import gzip
import io
import json
import sys

import pandas as pd

from agents.social_sham import ShamReference
from config import Config
from experiments.choice_ablation_study import head, IDENTITY_KEYS
from experiments.dense_resource_study import settings
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.resource_ecology_experiments import ecology_config, fingerprint, peak
from experiments.social_learning_experiments import fingerprints
from experiments.social_verification import digest as state_digest
from experiments.state_generalization_study import schedule_for
from simulation.shared_learning_observer import StudyWriter, EDGES
from simulation.simulation import Simulation
from simulation.social_sham_observer import ShamObserver
from world.dynamic_resources import DynamicResourceConfig

ROOT = Path('data/social_sham_v086')
DESIGN = Path('experiments/social_sham_design.json')
SOURCE_CASES = Path('data/choice_ablation_v085/primary')


def count_transitions(frame):
    """Count immediate own-turn transitions without crossing absence or gaps."""
    ordered = frame.sort_values(['agent_id', 'own_index'])
    own = ordered.groupby('agent_id', sort=False)
    prior_token = own.b_token.shift()
    previous_turn = own.own_index.shift()
    positive = ordered.b_token.gt(0)
    previous = prior_token.where(ordered.own_index.eq(previous_turn + 1), 0).fillna(0)
    counts = pd.crosstab(previous[positive], ordered.b_token[positive])
    return counts.reindex(index=range(11), columns=range(1, 11), fill_value=0)


def prepare(root, archive):
    rules = json.loads(DESIGN.read_text())
    receipt = json.loads((archive / 'analysis/choice_ablation_v085/manifest.json').read_text())
    donor_summary = []
    total = None
    for seed in rules['donors']['seeds']:
        metadata = SOURCE_CASES / f'{seed}_B' / 'metadata.json'
        path = archive / metadata
        verify_hashes({str(path): receipt['primary_metadata_sha256'][str(metadata)]})
        meta = json.loads(path.read_text())
        if (meta['seed'], meta['arm'], meta['ecology'], meta['tick']) != (seed, 'B', 'D2', 500):
            raise ValueError('Wrong donor case')
        file = path.parent / 'decisions.csv.gz'
        verify_hashes({str(file): meta['files']['decisions']['sha256']})
        # Only archived input tokens and within-agent ordering enter the donor model.
        frame = pd.read_csv(file, usecols=['tick', 'agent_id', 'own_index', 'b_token'])
        frame = frame[frame.tick.le(rules['donors']['ticks'])]
        if frame.duplicated(['agent_id', 'own_index']).any() or not frame.b_token.between(0, 10).all():
            raise ValueError('Invalid donor decision keys or tokens')
        counts = count_transitions(frame)
        total = counts if total is None else total + counts
        adjacent = counts.iloc[1:]
        donor_summary.append({'seed': seed, 'decisions': len(frame), 'positive': int(frame.b_token.gt(0).sum()),
            'support': [int(i) for i in sorted(frame.b_token.unique())],
            'lag1_positive_agreement': float(adjacent.to_numpy().trace() / adjacent.to_numpy().sum()),
            'input_files': {str(path):digest(path), str(file):digest(file)}})
    counts = tuple(tuple(map(int, row)) for row in total.to_numpy())
    ShamReference(counts)
    recorded = {'counts': counts, 'donors': donor_summary,
                'pooled_positive_transition_n': int(total.iloc[1:].to_numpy().sum())}
    save_json(root / 'reference.json', recorded)
    sources = ['agents/social_sham.py','simulation/simulation.py','simulation/social_sham_observer.py',
               'agents/learning.py','agents/shared_learning.py','agents/social_learning.py',
               'simulation/shared_learning_observer.py','experiments/social_sham_study.py',
               'experiments/social_sham_analysis.py',str(DESIGN)]
    save_json(root / 'preregistration.json', {'design': rules, 'sources': {p:digest(p) for p in sources},
        'git_commit': head(), 'python': sys.version, 'reference_sha256': digest(root / 'reference.json'),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'schedule_sha256': {str(seed):schedule_for(seed,'D2').checksum() for seed in
            [*rules['pilot']['seeds'],rules['technical_gate']['seed'],rules['technical_gate']['archive_seed']]}})


def plan(root):
    frozen = json.loads((root / 'preregistration.json').read_text())
    verify_hashes({**frozen['sources'], str(root / 'reference.json'): frozen['reference_sha256']})
    if frozen['design'] != json.loads(DESIGN.read_text()):
        raise ValueError('Frozen design differs')
    ref = json.loads((root / 'reference.json').read_text())
    return frozen, ShamReference(tuple(tuple(row) for row in ref['counts']))


def case(root, stage, seed, arm, ticks, frozen, reference, *, observed=True):
    root = Path(root)
    folder = root / stage / f'{seed}_{arm}'
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=ticks)
    schedule = schedule_for(seed, 'D2')
    if schedule.checksum() != frozen['schedule_sha256'][str(seed)]:
        raise ValueError('Frozen D2 schedule mismatch')
    kwargs = dict(settings('B'), physical_architecture='Q1', resource_ecology=ecology_config('E2'),
                  dynamic_resource=DynamicResourceConfig(50), social_sham=reference if arm == 'B-sham' else None)
    action_digest = sha256()
    start, cpu = perf_counter(), process_time()

    def events(event):
        if event.kind == 'agent_step':
            details = event.details
            h = details['after']
            values = (event.tick,event.agent_id,event.x,event.y,details['action'],details['signal_emitted'],
                      h['x'],h['y'],h['age'],h['hunger'],h['thirst'],h['energy'],h['alive'])
            action_digest.update(json.dumps(values,separators=(',', ':')).encode())

    with ExitStack() as stack:
        if observed:
            writer = StudyWriter(stack, folder)
            raw = stack.enter_context((folder / 'inputs.csv.gz').open('xb'))
            gz = stack.enter_context(gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=1))
            stream = stack.enter_context(io.TextIOWrapper(gz,encoding='utf8',newline=''))
            input_writer = csv.writer(stream)
            input_writer.writerow(('sequence','used_token'))
            observer = ShamObserver(writer,schedule,input_writer)
            action_digest = observer.action_sha
            kwargs.update(resource_observer=observer,social_learning_observer=observer)
        else:
            folder.mkdir(parents=True,exist_ok=False)
            kwargs['event_sink'] = events
            writer = observer = None
        sim = Simulation(cfg,**kwargs)
        if sim.resource_system.schedule.checksum() != schedule.checksum():
            raise ValueError('Runtime schedule mismatch')
        initial = fingerprints(sim,True)
        checkpoints = {0:fingerprint(sim)}
        actions = {0:action_digest.hexdigest()}
        # Record the matched initial environment and distinguish the sham RNG state.
        stock0 = tuple((t.food,t.water) for row in sim.world.tiles for t in row)
        spawns0 = tuple((h.id,h.x,h.y,h.genome,h.brain.rng.getstate(),h.brain.vocal_rng.getstate()) for h in sim.agents)
        initial_common = sha256(repr((stock0,spawns0)).encode()).hexdigest()
        for _ in range(ticks):
            if not sim.population:
                break
            sim.step()
            if sim.tick % 100 == 0:
                checkpoints[sim.tick] = fingerprint(sim)
                actions[sim.tick] = action_digest.hexdigest()
        checkpoints[sim.tick] = fingerprint(sim)
        actions[sim.tick] = action_digest.hexdigest()
        if observer:
            observer.finish(sim)
        final = state_digest(sim)
    metadata = {'version':'0.8.4','study_version':'0.8.6-pilot','completed':True,'arm':arm,'mode':'B',
        'architecture':'Q1','seed':seed,'ecology':'D2','tick':sim.tick,'config':asdict(cfg),
        'social_mode':sim.social_learning.mode,'schedule_sha256':schedule.checksum(),'observation_enabled':observed,
        'resource_ecology':asdict(sim.resource_ecology),'dynamic_resource':asdict(kwargs['dynamic_resource']),
        'reference_sha256':frozen['reference_sha256'],'code_commit':frozen['git_commit'],
        'initial_matched_sha256':initial_common,'histogram_edges':EDGES,'statistics':asdict(sim.statistics),
        'action_sha256':action_digest.hexdigest(),
        'fingerprints':{'initial_ecology':initial,'checkpoints':checkpoints,'action_checkpoints':actions,'ecological_final':final},
        'files':{k:{'sha256':digest(path),'bytes':path.stat().st_size,'rows':writer.counts[k]}
                 for k,path in writer.paths.items()} if writer else {},
        'inputs_sha256':digest(folder/'inputs.csv.gz') if writer else None,
        'preregistration_sha256':digest(root/'preregistration.json'),
        'runtime':{'wall_seconds':perf_counter()-start,'cpu_seconds':process_time()-cpu,'peak_bytes':peak()}}
    save_json(folder/'metadata.json',metadata)
    print(stage,seed,arm,'tick',sim.tick,flush=True)
    return folder/'metadata.json'


def gate(root, v084, test_log):
    from experiments.social_sham_analysis import audit_case
    frozen, reference = plan(root)
    text = test_log.read_text()
    if '\nOK\n' not in text or 'FAILED' in text or 'Ran 734 tests' not in text:
        raise ValueError('Full regression suite must pass before gate')
    spec = frozen['design']['technical_gate']
    seed, ticks = spec['seed'],spec['ticks']
    previous = v084 / 'pilot/D2_Q1_B_45/metadata.json'
    p = case(root,'legacy',spec['archive_seed'],'B',spec['archive_ticks'],frozen,reference,observed=False)
    historic, latest = [json.loads(path.read_text()) for path in (previous,p)]
    if any(historic[k] != latest[k] for k in IDENTITY_KEYS):
        raise ValueError('Archived B behavior changed')
    inputs = {str(path):digest(path) for path in (test_log,previous,p)}
    for arm in frozen['design']['arms']:
        saved = [case(root,kind,seed,arm,ticks,frozen,reference,observed=observed)
                 for kind,observed in (('gate-on',True),('gate-off',False),('gate-repeat',True))]
        a,b,c = [json.loads(path.read_text()) for path in saved]
        if any(not a[k] == b[k] == c[k] for k in IDENTITY_KEYS):
            raise ValueError('Observation changed state, actions or RNG')
        if a['files'] != c['files'] or a['inputs_sha256'] != c['inputs_sha256']:
            raise ValueError('Repeated observation streams differ')
        audit_case(saved[0],root,ticks)
        inputs.update({str(path):digest(path) for path in saved})
    save_json(root/'technical_gate.json',{'passed':True,'exact_archived_B_observer_off':True,
        'exact_observer_on_off_and_repeat':True,'resource_balance_verified':True,'suite':734,
        'inputs':inputs,'preregistration_sha256':digest(root/'preregistration.json')})


def pilot(root):
    frozen, reference = plan(root)
    gate = json.loads((root/'technical_gate.json').read_text())
    if not gate['passed'] or gate['preregistration_sha256'] != digest(root/'preregistration.json'):
        raise ValueError('Gate missing or outdated')
    verify_hashes(gate['inputs'])
    for seed in frozen['design']['pilot']['seeds']:
        for arm in frozen['design']['arms']:
            case(root,'pilot',seed,arm,frozen['design']['pilot']['ticks'],frozen,reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gate','pilot'))
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--v084',type=Path)
    parser.add_argument('--test-log',type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.archive is None:
            parser.error('prepare requires --archive')
        prepare(args.root,args.archive)
    elif args.stage == 'gate':
        if args.v084 is None or args.test_log is None:
            parser.error('gate requires --v084 and --test-log')
        gate(args.root,args.v084,args.test_log)
    else:
        pilot(args.root)


if __name__ == '__main__':
    main()
