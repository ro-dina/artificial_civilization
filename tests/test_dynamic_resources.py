"""v083 schedule isolation, ecological accounting and actual-outcome estimands."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from random import Random
import json
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import Config, ResourceEcologyConfig
from world.world import World
from world.resource_ecology import ResourceEcology, spatial_weights
from world.dynamic_resources import DynamicResourceConfig, DynamicResourceEcology, PatchSchedule
from simulation.simulation import Simulation
from simulation.dense_resources import DenseResourceWriter, read_dense
from simulation.dynamic_resource_observer import DynamicResourceObserver, open_writer, paths, ZONES
from experiments.dense_resource_study import settings
from experiments.resource_ecology_experiments import fingerprint
from experiments.dynamic_resource_metrics import (transition_windows, adaptation_latency, origin_integrity,
    patch_distances, acquisition_intervals, paired_effects, effect_summary, founder_survival)
from experiments.dynamic_resource_study import preregister, plan, run_phase, run_one, check_receipt, schedule_for
from experiments.dynamic_resource_analysis import tick_metrics, window_metrics


def config(**kwargs):
    return Config.evolution(brain='learning', random_seed=9, max_ticks=30, initial_population=4, **kwargs)


def decisions():
    return pd.DataFrame({'sequence': [0, 1, 2, 3], 'tick': [1, 1, 2, 2], 'agent_id': [0, 1, 0, 1],
        'own_index': [0, 0, 1, 1], 'birth_tick': [0] * 4, 'age': [0, 0, 1, 1],
        'x': [1, 5, 2, 5], 'y': [1] * 4, 'post_x': [2, 5, 2, 5], 'post_y': [1] * 4,
        'action': [2, 5, 5, 5], 'water_here': [0, 0, 1, 2], 'water_consumed': [0, 0, 1, 1],
        'food_consumed': [0] * 4, 'terminal': [0, 0, 1, 0]})


class ScheduleTests(unittest.TestCase):
    def test_configuration_validation_and_static_default(self):
        self.assertIsNone(DynamicResourceConfig().interval)
        for field, values in [('interval', [0, -1, True, 2.1]), ('step_cells', [0, -1, True]), ('horizon', [0, -1, 2.3])]:
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    DynamicResourceConfig(**{field: value})
        with self.assertRaises(ValueError): Simulation(config(), dynamic_resource={})
        with self.assertRaises(ValueError): Simulation(config(), dynamic_resource=DynamicResourceConfig(5))
        with self.assertRaises(ValueError): Simulation(config(), resource_ecology=ResourceEcologyConfig(1, .75), dynamic_resource=DynamicResourceConfig(5, horizon=2))

    def test_deterministic_distinct_private_seed_schedules(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75); dynamic = DynamicResourceConfig(25)
        a, b = [PatchSchedule.generate(cfg, eco, dynamic) for _ in range(2)]
        self.assertEqual(a, b); self.assertEqual(a.checksum(), b.checksum())
        c = PatchSchedule.generate(replace(cfg, random_seed=10), eco, dynamic)
        self.assertNotEqual(a.centers, c.centers)

    def test_bounds_cardinal_small_steps_and_intervals(self):
        s = PatchSchedule.generate(config(), ResourceEcologyConfig(1, .75), DynamicResourceConfig(25))
        self.assertEqual(s.ticks, tuple(range(0, 501, 25)))
        for previous, following in zip(s.centers, s.centers[1:]):
            for (x, y), (xx, yy) in zip(previous, following):
                self.assertTrue(0 <= xx < 40 and 0 <= yy < 30)
                self.assertLessEqual(abs(xx - x) + abs(yy - y), 2)
                self.assertTrue(xx == x or yy == y)
        self.assertEqual([s.epoch(t) for t in (0, 24, 25, 26, 49, 50)], [0, 0, 1, 1, 1, 2])
        self.assertIsNone(s.geometry(24, former=True))
        self.assertEqual(s.geometry(25, former=True).centers, s.geometry(24).centers)
        self.assertEqual(s.geometry(26).centers, s.centers[1])
        with self.assertRaises(ValueError): s.epoch(501)

    def test_degenerate_small_grid_reflection_remains_valid(self):
        cfg = Config.evolution(world_width=1, world_height=2, initial_population=0, initial_food=1, initial_water=1)
        s = PatchSchedule.generate(cfg, ResourceEcologyConfig(1, .75, 1, 0), DynamicResourceConfig(1, 7, 4))
        self.assertTrue(all(0 <= x < 1 and 0 <= y < 2 for epoch in s.centers for x, y in epoch))

    def test_schedule_generation_does_not_consume_global_randomness(self):
        state = random.getstate(); numpy_state = np.random.get_state()
        PatchSchedule.generate(config(), ResourceEcologyConfig(1, .75), DynamicResourceConfig(25))
        self.assertEqual(state, random.getstate())
        self.assertTrue(np.array_equal(numpy_state[1], np.random.get_state()[1]))

    def test_modes_agents_and_consumption_cannot_change_schedule(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75); dyn = DynamicResourceConfig(2)
        checks = []
        for mode in 'ABC':
            sim = Simulation(cfg, **settings(mode), resource_ecology=eco, dynamic_resource=dyn)
            before = sim.resource_system.schedule.checksum()
            sim.agents[0].x = 0; sim.world.tile_at(0, 0).water = 0
            for _ in range(4): sim.step()
            self.assertEqual(before, sim.resource_system.schedule.checksum())
            checks.append(before)
        self.assertEqual(len(set(checks)), 1)

    def test_transition_changes_weights_only_and_keeps_positive_normalization(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75); system = DynamicResourceEcology(cfg, eco, DynamicResourceConfig(2))
        world = World.generate(cfg, Random(10)); system.initialize(world)
        units = [(t.food, t.water) for row in world.tiles for t in row]
        rng = {k: r.getstate() for k, r in system.placement_rng.items()}
        original = system.geometry.centers
        system.prepare_tick(1); self.assertEqual(system.geometry.centers, original)
        system.prepare_tick(2); self.assertNotEqual(system.geometry.centers, original)
        self.assertEqual(units, [(t.food, t.water) for row in world.tiles for t in row])
        self.assertEqual(rng, {k: r.getstate() for k, r in system.placement_rng.items()})
        self.assertAlmostEqual(sum(system.weights), 1.)
        self.assertGreater(min(system.weights), 0.)
        system.prepare_tick(3); self.assertEqual(system.geometry.centers, system.schedule.centers[1])
        with self.assertRaises(ValueError): system.prepare_tick(5)

    def test_static_configuration_exact_full_state_all_old_ecologies_modes(self):
        for strength, multiplier in ((0, 1), (0, .5), (.75, 1), (.75, .5)):
            for mode in 'ABC':
                with self.subTest(strength=strength, multiplier=multiplier, mode=mode):
                    eco = ResourceEcologyConfig(multiplier, strength); cfg = config()
                    a = Simulation(cfg, **settings(mode), resource_ecology=eco)
                    b = Simulation.create_default(config=cfg, **settings(mode), resource_ecology=eco, dynamic_resource=DynamicResourceConfig())
                    self.assertEqual(fingerprint(a), fingerprint(b))
                    for _ in range(6):
                        a.step(); b.step(); self.assertEqual(fingerprint(a), fingerprint(b))

    def test_supply_offers_and_named_rng_match_given_equal_eligibility(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75)
        systems = [ResourceEcology(cfg, eco), DynamicResourceEcology(cfg, eco, DynamicResourceConfig(2))]
        worlds = [World.generate(cfg, Random(4)) for _ in systems]
        rngs = [[Random('food'), Random('water')] for _ in systems]
        for system, world in zip(systems, worlds): system.initialize(world)
        for _ in range(5):
            for world in worlds:
                for row in world.tiles:
                    for tile in row: tile.food = tile.water = 0
            gains = [system.regenerate(world, *streams) for system, world, streams in zip(systems, worlds, rngs)]
            self.assertEqual(gains[0], gains[1])
            self.assertEqual([r.getstate() for r in rngs[0]], [r.getstate() for r in rngs[1]])
            for system in systems:
                for r in ('food', 'water'):
                    self.assertEqual(system.last_supply[r + '_attempted'], system.last_supply[r + '_realized'])
                    self.assertEqual(system.last_supply[r + '_rejected'], 0)

    def test_dynamic_replay_and_reproduction_determinism(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75); dyn = DynamicResourceConfig(3)
        a, b = [Simulation(cfg, **settings('C'), resource_ecology=eco, dynamic_resource=dyn) for _ in range(2)]
        for sim in (a, b):
            sim.agents[0].age = sim.agents[1].age = 21
            sim.agents[1].x, sim.agents[1].y = sim.agents[0].x, sim.agents[0].y
            sim.agents[0].reproductive_type, sim.agents[1].reproductive_type = 0, 1
            sim._offspring(sim.agents[0], sim.agents[1])
        self.assertEqual(fingerprint(a), fingerprint(b))
        for _ in range(8): a.step(); b.step(); self.assertEqual(fingerprint(a), fingerprint(b))

    def test_observer_is_pure_all_modes_and_transition_supply_balances(self):
        cfg = config(); eco = ResourceEcologyConfig(1, .75); dyn = DynamicResourceConfig(3)
        for mode in 'ABC':
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                csv = Path(tmp) / 'case.csv.gz'; binary = Path(tmp) / 'case.resources.u8.gz'
                writer = open_writer(stack, csv); dense = stack.enter_context(DenseResourceWriter(binary, cfg))
                schedule = PatchSchedule.generate(cfg, eco, dyn)
                observer = DynamicResourceObserver(writer, mode, 'D3', schedule, dense)
                a = Simulation(cfg, **settings(mode), resource_ecology=eco, dynamic_resource=dyn)
                b = Simulation(cfg, **settings(mode), resource_ecology=eco, dynamic_resource=dyn,
                    resource_observer=observer, social_learning_observer=observer)
                self.assertEqual(fingerprint(a), fingerprint(b))
                for _ in range(8):
                    a.step(); b.step(); self.assertEqual(fingerprint(a), fingerprint(b))
                observer.finish(b); self.assertEqual(fingerprint(a), fingerprint(b))
                stack.close()
                dt = pd.read_csv(paths(csv)['dynamic_ticks']); rt = pd.read_csv(paths(csv)['resource_ticks'])
                self.assertEqual(dt.loc[dt.transition.eq(1), 'tick'].tolist(), [3, 6])
                self.assertTrue(dt.loc[dt.transition.eq(1), 'weight_tv_change'].gt(0).all())
                for r in ('food', 'water'):
                    self.assertTrue(np.array_equal(dt[[r + '_supply_' + z for z in ZONES]].sum(axis=1), rt[r + '_realized'].fillna(0)))
                    self.assertTrue(np.array_equal(dt[[r + '_stock_' + z for z in ZONES]].sum(axis=1), rt[r + '_stock']))
                self.assertEqual(len(list(read_dense(binary))), 9)
                old = pd.read_csv(paths(csv)['acquisitions'])
                self.assertEqual(int(old.water_consumed.sum()), b.statistics.water_consumed)
                self.assertEqual(int(dt.decisions.sum()), len(old))
                probes = pd.read_csv(paths(csv)['memory_probes'])
                self.assertEqual(len(probes), 2 if mode == 'C' else 0)


class OutcomeTests(unittest.TestCase):
    def test_actual_origin_eligibility_and_acquisition_accounting(self):
        a = decisions(); origin_integrity(a, 40, 30)
        a.loc[2, 'water_consumed'] = 0
        with self.assertRaises(ValueError): origin_integrity(a, 40, 30)

    def test_missing_duplicate_and_newborn_history_rejected(self):
        for change in ('duplicate', 'missing', 'birth', 'coordinate', 'noninteger', 'missing_value'):
            a = decisions()
            if change == 'duplicate': a.loc[2, 'sequence'] = 0
            elif change == 'missing': a = a.drop(index=0)
            elif change == 'birth': a.loc[0, 'birth_tick'] = 1
            elif change == 'coordinate': a.loc[0, 'x'] = 40
            elif change == 'noninteger': a['x'] = a.x.astype(float); a.loc[0, 'x'] = 1.5
            else: a.loc[0, 'water_here'] = np.nan
            with self.subTest(change=change), self.assertRaises(ValueError): origin_integrity(a, 40, 30)

    def test_footprint_current_former_and_actual_steps(self):
        schedule = PatchSchedule(40, 30, 0, 2, 30, 2, 'test', (0, 2), (((1, 1),), ((3, 1),)))
        a = patch_distances(decisions(), schedule)
        self.assertTrue(np.isnan(a.former_distance.iloc[0]))
        self.assertEqual(a.current_distance.iloc[2], 1)
        self.assertEqual(a.former_distance.iloc[2], 1)
        self.assertEqual(a.moved.tolist(), [1, 0, 0, 0])
        intervals = acquisition_intervals(a)
        self.assertEqual(intervals.own_decisions_since_water_or_birth.tolist(), [2, 2])
        self.assertEqual(intervals.steps_since_water_or_birth.tolist(), [1, 0])

    def test_founders_survive_to_end_or_die_without_fabricated_deaths(self):
        life = pd.DataFrame({'founder': [1, 1, 0], 'duration': [100, 500, 12], 'censored': [0, 1, 1]})
        r = founder_survival(life, 500)
        self.assertEqual(r['founder_rmst'], 300)
        self.assertEqual(r['founder_n'], 2); self.assertEqual(r['founder_censored'], 1)
        life.loc[1, 'duration'] = 499
        with self.assertRaises(ValueError): founder_survival(life, 500)

    def test_transition_windows_do_not_overlap_and_boundary_timing(self):
        for interval in (25, 50, 100):
            windows = transition_windows(100, interval)
            self.assertEqual(windows['before'], (90, 99)); self.assertEqual(windows['immediate'], (100, 104))
            sets = [set(range(a, b + 1)) for a, b in windows.values()]
            self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
            self.assertLess(max(set.union(*sets)), 100 + interval)

    def test_latency_no_drop_and_recovery(self):
        ticks = pd.DataFrame({'tick': range(1, 60), 'decisions': 100, 'water': 10})
        self.assertEqual(adaptation_latency(ticks, 25, 25)['status'], 'no_detectable_drop')
        ticks.loc[ticks.tick.between(25, 30), 'water'] = 0
        result = adaptation_latency(ticks, 25, 25)
        self.assertEqual(result['status'], 'recovered'); self.assertEqual(result['latency'], 10)

    def test_latency_nonrecovery_boundary_and_zero_baseline(self):
        ticks = pd.DataFrame({'tick': range(1, 60), 'decisions': 100, 'water': 10})
        ticks.loc[ticks.tick.ge(25), 'water'] = 0
        r = adaptation_latency(ticks, 25, 25)
        self.assertEqual(r['status'], 'no_recovery_by_bound'); self.assertTrue(np.isnan(r['latency']))
        self.assertEqual(adaptation_latency(ticks[ticks.tick.le(26)], 25, 25)['status'], 'administrative_unavailable')
        ticks.loc[ticks.tick.lt(25), 'water'] = 0
        self.assertEqual(adaptation_latency(ticks, 25, 25)['status'], 'no_positive_baseline')

    def test_paired_seed_order_missingness_and_sample_sd(self):
        run = pd.DataFrame([{'condition': d, 'mode': m, 'seed': s, 'decisions': 100, 'value': s + i}
            for d in ('D0', 'D1', 'D2', 'D3') for i, m in enumerate('ABC') for s in (30, 31, 32)])
        a, ia = paired_effects(run, ['value'])
        b, ib = paired_effects(run.iloc[::-1], ['value'])
        pd.testing.assert_frame_equal(a, b); pd.testing.assert_frame_equal(ia, ib)
        self.assertTrue(a.loc[a.contrast.eq('B-A'), 'difference'].eq(1).all())
        self.assertTrue(ia.difference.eq(0).all())
        a.loc[a.index[0], 'difference'] = 3
        group = effect_summary(a).iloc[0]
        self.assertAlmostEqual(group['std'], np.std([3, 1, 1], ddof=1))
        missing, _ = paired_effects(run[~(run['mode'].eq('A') & run.seed.eq(30))], ['value'])
        self.assertTrue(missing.loc[missing.contrast.eq('B-A') & missing.seed.eq(30), 'missing'].all())

    def test_per_tick_metrics_match_real_opportunities_and_remain_rng_pure(self):
        a = decisions(); a['visible_individuals'] = [1, 2, 1, 1]; a['generation'] = 0
        a['b_token'] = 1; a['rd_token'] = 0
        schedule = PatchSchedule(40, 30, 0, 2, 30, 2, 'test', (0, 2), (((1, 1),), ((3, 1),)))
        patch_distances(a, schedule)
        dt = pd.DataFrame({'tick': [0, 1, 2], 'decisions': [0, 2, 2], 'first_agent_states': [0, 2, 1],
            'masked': [0, 0, 1], 'identified': [0, 2, 1]})
        state = random.getstate(); ns = np.random.get_state()
        result = tick_metrics(a, dt)
        self.assertEqual(result.water.tolist(), [0, 0, 2])
        self.assertEqual(result.water_per_decision.iloc[2], 1)
        self.assertTrue(pd.isna(result.water_per_decision.iloc[0]))
        self.assertEqual(random.getstate(), state); self.assertTrue(np.array_equal(np.random.get_state()[1], ns[1]))
        pd.testing.assert_frame_equal(result, tick_metrics(a, dt))

    def test_incomplete_transition_window_is_na_with_exposure_retained(self):
        series = pd.DataFrame({'tick': range(1, 27), 'decisions': 100, 'water': 10,
            'drink_attempt': 20, 'failed_drink': 10, 'moved_steps': 30, 'former_moved_n': 30,
            'current_toward': 10, 'former_toward': 8, 'vocal_counts_json': '[20,80]'})
        for c in ('in_current_patch', 'water_rich', 'water_present', 'identified', 'masked', 'signals_emitted',
                  'first_agent_states', 'updates', 'occupancy_sum', 'exploratory'):
            series[c] = 20
        for c in ('mean_current_distance', 'mean_former_distance', 'mean_visible_individuals', 'mean_age', 'mean_generation', 'mean_origin_water_units'):
            series[c] = 1.; series[c + '_n'] = 100
        for c in [*['B_' + str(i) for i in range(11)], *['RD_' + str(i) for i in range(6)], *['action_' + str(i) for i in range(8)]]:
            series[c] = 0
        schedule = PatchSchedule(40, 30, 4, 25, 500, 2, 'test', (0, 25), (((1, 1),), ((3, 1),)))
        windows, latency = window_metrics(series, decisions(), schedule)
        immediate = next(r for r in windows if r['window'] == 'immediate')
        self.assertFalse(immediate['complete']); self.assertEqual(immediate['decisions'], 200)
        self.assertEqual(immediate['water'], 20); self.assertTrue(np.isnan(immediate['water_per_decision']))
        self.assertEqual(latency[0]['status'], 'administrative_unavailable')


class StudyTests(unittest.TestCase):
    def test_frozen_plan_schedule_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); preregister(root); rules = plan(root)
            self.assertEqual(rules['primary_seeds'], [30, 31, 32]); self.assertEqual(rules['horizon'], 500)
            self.assertEqual(schedule_for(30, 'D0').centers[0], schedule_for(30, 'D3').centers[0])
            with self.assertRaises(ValueError): preregister(root)
            receipt = json.loads((root / 'preregistration.json').read_text())
            receipt['design_sha256'] = 'invalid'
            (root / 'preregistration.json').write_text(json.dumps(receipt))
            with self.assertRaises(ValueError): plan(root)

    def test_closed_and_tampered_gate_never_runs_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); preregister(root)
            self.assertFalse(check_receipt(root, 'pilot_review.json', 'allowed'))
            with patch('experiments.dynamic_resource_study.Simulation') as sim:
                with self.assertRaises(ValueError): run_phase(root, 'primary', [30])
                with self.assertRaises(ValueError): run_one(root, 'primary', 'D0', 'A', 30, 500)
                sim.assert_not_called()
            from experiments.future_resource_io import digest
            evidence = root / 'evidence'; evidence.write_text('observed')
            value = {'allowed': True, 'preregistration_sha256': digest(root / 'preregistration.json'), 'inputs': {str(evidence): digest(evidence)}}
            (root / 'pilot_review.json').write_text(json.dumps(value))
            self.assertTrue(check_receipt(root, 'pilot_review.json', 'allowed'))
            evidence.write_text('changed')
            with self.assertRaises(ValueError): check_receipt(root, 'pilot_review.json', 'allowed')

    def test_unregistered_seed_horizon_and_calibration_mode_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); preregister(root)
            with patch('experiments.dynamic_resource_study.Simulation') as sim:
                for args in [('primary', 'D1', 'A', 30, 1000), ('primary', 'D1', 'A', 20, 500),
                             ('calibration', 'D1', 'B', 33, 200), ('pilot', 'D1', 'A', 34, 100)]:
                    with self.subTest(args=args), self.assertRaises(ValueError): run_one(root, *args)
                sim.assert_not_called()

    def test_recorded_observer_and_no_observer_actions_state_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); preregister(root)
            a = run_one(root, 'validation_off', 'D3', 'C', 0, 30, False)
            b = run_one(root, 'validation_on', 'D3', 'C', 0, 30, True)
            aa, bb = [json.loads(p.read_text()) for p in (a, b)]
            for key in ('fingerprints', 'action_sha256', 'statistics'):
                self.assertEqual(aa[key], bb[key])
            self.assertEqual(aa['totals']['decisions'], bb['totals']['decisions'])
            from experiments.dynamic_resource_study import load
            from experiments.dynamic_resource_analysis import integrity
            m, files = load(b); integrity(b, m, files)
            with self.assertRaises(ValueError): run_one(root, 'validation_on', 'D3', 'C', 0, 30, True)

    def test_historical_protection_detects_changes(self):
        from experiments.dynamic_resource_verify import verify_protected
        from experiments.future_resource_io import digest
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'old'; p.write_text('historical')
            before = {'files': {str(p): {'sha256': digest(p)}}, 'allowed_existing_edits': []}
            self.assertEqual(verify_protected(before), 1)
            p.write_text('changed')
            with self.assertRaises(ValueError): verify_protected(before)


if __name__ == '__main__': unittest.main()
