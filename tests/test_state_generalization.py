"""Synthetic updates, seeded controls, and observational outcome checks."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from agents.learning import LearningBrain, Physiology, Transition
from agents.observation import Observation, SILENCE
from agents.shared_learning import SharedLearningBrain, BASE, RESIDUAL
from agents.social_learning import SocialFeatures, SocialLearningObservation
from config import Config
from experiments.dense_resource_study import settings
from experiments.resource_ecology_experiments import ecology_config, fingerprint
from experiments.state_generalization_analysis import contrasts, ratio, founder_survival
from experiments.state_generalization_replay import replay
from experiments.state_generalization_study import schedule_for
from simulation.shared_learning_observer import SharedLearningObserver, StudyWriter
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig

BODY = Physiology(12, 20, 60, True)
CFG = Config.evolution(brain='learning', random_seed=0, max_ticks=30, initial_population=6)


def brain(mode='perception', capacity=256):
    return SharedLearningBrain(Random(5), replace(CFG, learning_memory_capacity=capacity), mode)


class SharedLearningTests(unittest.TestCase):
    def test_original_and_social_state_decomposition(self):
        for mode, features in [('none', None), ('perception', SocialFeatures(3)), ('memory', SocialFeatures(3, 3))]:
            b = brain(mode)
            observation = Observation(1, (), SILENCE) if features is None else SocialLearningObservation(1, (), SILENCE, features)
            x = b.state(BODY, observation)
            key = b.physical_state(BODY, observation, x)
            self.assertEqual(b.components(key), ((BASE, x), (RESIDUAL, key) if features else None))
            self.assertEqual(key, x + (features.suffix if features else ()))
            self.assertEqual(b.inspect_physical_q(key), (False, (0.0,) * 8))
            self.assertEqual(b.memory_size, 0)

    def test_base_split_residual_initialization_and_transfer(self):
        b = brain()
        b._remember((0, 4))
        b._pending = Transition((0, 4), 2, BODY, 1.)
        b._update(.5)
        correction = .2 * (1 + .9 * .5)
        self.assertAlmostEqual(b._values[BASE, (0,)][2], correction / 2)
        self.assertAlmostEqual(b._values[RESIDUAL, (0, 4)][2], correction / 2)
        self.assertAlmostEqual(b._prediction((0, 4))[2], correction)
        self.assertAlmostEqual(b._prediction((0, 5))[2], correction / 2)
        self.assertEqual(b.memory_size, 2)
        b._remember((0, 5))
        self.assertEqual(b._values[RESIDUAL, (0, 5)][2], 0)
        self.assertEqual(b.learning_updates, 1)

    def test_terminal_ignores_bootstrap(self):
        b = brain('memory')
        state = (0, 5, 0)
        b._pending = Transition(state, 0, BODY, -.5)
        b._update(9., terminal=True)
        self.assertAlmostEqual(b._prediction(state)[0], -.1)
        self.assertIsNone(b._pending)

    def test_shared_lru_orphans_and_read_only(self):
        b = brain(capacity=3)
        b._remember((0, 1))
        b._values[RESIDUAL, (0, 1)][0] = .7
        b._remember((1, 1))
        self.assertEqual(list(b._values), [(RESIDUAL, (0, 1)), (BASE, (1,)), (RESIDUAL, (1, 1))])
        self.assertEqual(b._prediction((0, 1))[0], .7)
        self.assertEqual(list(b._values)[0], (RESIDUAL, (0, 1)))
        b._remember((0, 1))
        self.assertEqual(list(b._values), [(RESIDUAL, (1, 1)), (BASE, (0,)), (RESIDUAL, (0, 1))])
        self.assertEqual(b._prediction((0, 1))[0], 0)
        self.assertEqual(b.memory_size, 3)

    def test_budget_with_many_states(self):
        b = brain()
        for x in range(500):
            b._remember((x, x % 11))
            self.assertLessEqual(b.memory_size, 256)
        self.assertEqual(b.memory_size, 256)
        self.assertEqual(sum(k[0] == BASE for k in b._values), 128)

    def test_q1_option_validation(self):
        with self.assertRaises(ValueError):
            brain(capacity=1)
        with self.assertRaises(ValueError):
            brain(capacity=257)
        with self.assertRaises(ValueError):
            Simulation(Config(), physical_architecture='Q1')
        with self.assertRaises(ValueError):
            Simulation(CFG, physical_architecture='wrong')

    def test_combined_next_prediction_and_pending_live(self):
        cfg = replace(CFG, initial_population=1)
        sim = Simulation(cfg, **settings('B'), physical_architecture='Q1')
        h = sim.agents[0]
        b = h.brain
        obs = SocialLearningObservation(1, (), SILENCE, SocialFeatures(3))
        previous = b.choose_action(h, obs)
        pending = b._pending
        old = pending.state
        with self.assertRaises(RuntimeError):
            b.choose_action(h, obs)
        b.observe_outcome(Physiology.capture(h))
        next_obs = SocialLearningObservation(2, (), SILENCE, SocialFeatures(4))
        nxt = b.physical_state(Physiology.capture(h), next_obs)
        base, residual = b.components(nxt)
        b._remember(nxt)
        b._values[base][7] = 1.1
        b._values[residual][7] = 1.4
        i = b.actions.index(previous.action)
        existing = b._prediction(old)[i]
        expected = existing + b.learning_rate * (.9 * 2.5 - existing)
        b.choose_action(h, next_obs)
        self.assertAlmostEqual(b._prediction(old)[i], expected)
        self.assertIsNone(b._pending.reward)
        b.observe_outcome(Physiology(0, 0, 0, False))
        self.assertIsNone(b._pending)
        self.assertIsNone(b._vocal_pending)

    def test_q0_default_explicit_and_a_equivalence(self):
        a = Simulation(CFG, **settings('A'))
        b = Simulation.create_default(config=CFG, **settings('A'), physical_architecture='Q0')
        c = Simulation(CFG, **settings('A'), physical_architecture='Q1')
        for _ in range(12):
            a.step(); b.step(); c.step()
            self.assertEqual(fingerprint(a), fingerprint(b))
            self.assertEqual(a.statistics, c.statistics)
            for left, right in zip(a.agents, c.agents):
                self.assertEqual(left.brain.rng.getstate(), right.brain.rng.getstate())
                self.assertEqual(left.brain._pending, right.brain._pending)
                self.assertEqual(left.brain._vocal_values, right.brain._vocal_values)
                self.assertEqual(list(left.brain._values.items()), [(k[1],v) for k,v in right.brain._values.items()])

    def test_q1_observer_purity_and_retained_capacity(self):
        for mode in 'ABC':
            with TemporaryDirectory() as directory, ExitStack() as stack:
                schedule = schedule_for(0, 'D2')
                kwargs = dict(settings(mode), physical_architecture='Q1', resource_ecology=ecology_config('E2'),
                              dynamic_resource=DynamicResourceConfig(50))
                writer = StudyWriter(stack, Path(directory) / 'case')
                obs = SharedLearningObserver(writer, 'Q1', mode, schedule)
                a = Simulation(CFG, **kwargs)
                b = Simulation(CFG, **kwargs, resource_observer=obs, social_learning_observer=obs)
                for _ in range(10):
                    a.step(); b.step()
                    self.assertEqual(fingerprint(a), fingerprint(b))
                obs.finish(b)
                self.assertEqual(fingerprint(a), fingerprint(b))
                self.assertEqual(obs.total['updates'], b.statistics.total_learning_updates)

    def test_modes_and_architectures_share_schedule(self):
        checks = set()
        for q in ('Q0','Q1'):
            for mode in 'ABC':
                sim = Simulation(CFG, **settings(mode), physical_architecture=q,
                    resource_ecology=ecology_config('E2'), dynamic_resource=DynamicResourceConfig(50))
                checks.add(sim.resource_system.schedule.checksum())
                obs = sim.observe(sim.agents[0])
                self.assertFalse(hasattr(obs, 'schedule'))
                self.assertFalse(hasattr(obs, 'patch_centers'))
        self.assertEqual(checks, {schedule_for(0,'D2').checksum()})

    def test_seeded_offspring_q1(self):
        sims = [Simulation(CFG, **settings('C'), physical_architecture='Q1') for _ in range(2)]
        for sim in sims:
            child = sim._offspring(*sim.agents[:2])
            sim.agents.append(child)
            self.assertIsInstance(child.brain, SharedLearningBrain)
            self.assertEqual(child.brain.memory_size, 0)
        self.assertEqual(fingerprint(sims[0]), fingerprint(sims[1]))

    def test_exploration_uses_same_seeded_choice_despite_different_estimates(self):
        cfg = replace(CFG, learning_epsilon=1.0)
        a, b = [Simulation(cfg, **settings('B'), physical_architecture=q) for q in ('Q0', 'Q1')]
        obs = SocialLearningObservation(1, (), SILENCE, SocialFeatures(3))
        ha, hb = a.agents[0], b.agents[0]
        key = hb.brain.physical_state(Physiology.capture(hb), obs)
        hb.brain._remember(key)
        hb.brain._values[RESIDUAL, key][2] = 10
        self.assertEqual(ha.brain.choose_action(ha, obs), hb.brain.choose_action(hb, obs))
        for h in (ha, hb):
            self.assertTrue(h.brain.last_exploratory)
        self.assertEqual(ha.brain.rng.getstate(), hb.brain.rng.getstate())


class AnalysisTests(unittest.TestCase):
    def test_water_and_founder_denominators(self):
        self.assertEqual(ratio(1, 3), 1 / 3)
        self.assertTrue(np.isnan(ratio(0, 0)))
        life = pd.DataFrame({'founder':[1,1,0], 'duration':[120,500,1], 'censored':[0,1,1]})
        self.assertEqual(founder_survival(life, 500)['founder_rmst'], 310)
        with self.assertRaises(ValueError):
            founder_survival(life, 501)

    def test_seed_paired_interactions_and_missingness(self):
        frame = pd.DataFrame([{'ecology':'E2','seed':40,'architecture':q,'mode':m,'v':v,'decisions':100}
            for q,m,v in [('Q0','A',4),('Q0','B',2),('Q0','C',1),('Q1','A',4),('Q1','B',5),('Q1','C',7)]])
        result = contrasts(frame.iloc[::-1], ['v']).set_index('contrast')
        self.assertEqual(result.loc['perception_interaction','difference'], 3)
        self.assertEqual(result.loc['memory_interaction','difference'], 3)
        self.assertEqual(result.loc['perception_interaction','decisions4'], 100)
        self.assertTrue(contrasts(frame.iloc[:-1],['v']).set_index('contrast').loc['memory_interaction','missing'])

    def test_fixed_experience_replay_preserves_pending_and_terminal(self):
        frame = pd.DataFrame({'agent_id':[0,0,1,1],'x_key':[(0,)]*4,'b_token':[1,2,1,2],
            'c_token':[0]*4,'action':[0,0,1,1],'reward':[1.,.5,-.1,1.],'terminal':[0,1,0,0]})
        q0 = replay(frame,'Q0','B',CFG)
        q1 = replay(frame,'Q1','B',CFG)
        self.assertEqual(q1,replay(frame,'Q1','B',CFG))
        for output in (q0,q1):
            self.assertEqual(output['pending'],1)
            self.assertEqual(output['updates'],3)
            self.assertEqual(output['terminal'],1)
        self.assertEqual(q0['first_full_nonzero'],0)
        self.assertEqual(q1['first_full_nonzero'],2)

    def test_archive_hash_protection(self):
        from experiments.dynamic_resource_verify import verify_protected
        from experiments.future_resource_io import digest
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'archived'
            path.write_text('original')
            before = {'allowed_existing_edits': [], 'files': {str(path): {'sha256': digest(path)}}}
            self.assertEqual(verify_protected(before), 1)
            path.write_text('edited')
            with self.assertRaises(ValueError):
                verify_protected(before)
