"""Check the scope and purity of the Q1 choice intervention."""
from dataclasses import replace
from random import Random
import unittest

from agents.learning import Physiology, Transition
from agents.shared_learning import ChoiceAblatedBrain, SharedLearningBrain
from agents.observation import SILENCE
from agents.social_learning import SocialFeatures, SocialLearningObservation
from config import Config
from experiments.dense_resource_study import settings
from experiments.resource_ecology_experiments import ecology_config, fingerprint
from experiments.state_generalization_study import schedule_for
from simulation.choice_ablation_observer import ChoiceAblationObserver, matched_choices
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig


class ChoiceAblationTests(unittest.TestCase):
    cfg = Config.evolution(brain='learning', random_seed=85, max_ticks=60, initial_population=5)

    def make_brains(self, epsilon):
        cfg = replace(self.cfg, learning_epsilon=epsilon)
        options = dict(settings('B'))
        sim = Simulation(cfg, **options)
        human = sim.agents[0]
        return human, [cls(Random(5), cfg, 'perception') for cls in (SharedLearningBrain, ChoiceAblatedBrain)]

    def test_only_exploitation_uses_base_ranking_and_bootstrap_uses_combined(self):
        human, brains = self.make_brains(1e-12)
        obs = SocialLearningObservation(1, (), SILENCE, SocialFeatures(3))
        for brain in brains:
            state = brain.physical_state(Physiology.capture(human), obs)
            brain._remember(state)
            base, residual = brain.components(state)
            brain._values[base][0] = 1
            brain._values[residual][2] = 4
            previous = state[:-1] + (4,)
            brain._remember(previous)
            brain._pending = Transition(previous, 5, Physiology.capture(human), .5)
        a, b = [brain.choose_action(human, obs) for brain in brains]
        self.assertEqual(a.action, brains[0].actions[2])
        self.assertEqual(b.action, brains[1].actions[0])
        self.assertEqual(a.signal_id, b.signal_id)
        self.assertEqual(brains[0]._values, brains[1]._values)
        self.assertEqual(brains[0].rng.getstate(), brains[1].rng.getstate())
        for key in brains[1].components(previous):
            self.assertAlmostEqual(brains[1]._values[key][5], .5 * .2 * (.5 + .9 * 4))
        self.assertEqual(brains[1]._pending.action_index, 0)

    def test_exploration_keeps_original_seeded_choice(self):
        human, brains = self.make_brains(1.0)
        obs = SocialLearningObservation(1, (), SILENCE, SocialFeatures(3))
        for brain in brains:
            state = brain.physical_state(Physiology.capture(human), obs)
            brain._remember(state)
            base, residual = brain.components(state)
            brain._values[base][0] = 1
            brain._values[residual][2] = 4
        self.assertEqual(brains[0].choose_action(human, obs), brains[1].choose_action(human, obs))
        self.assertEqual(brains[0].rng.getstate(), brains[1].rng.getstate())

    def test_probe_matches_identical_starting_rng_with_different_tie_sizes(self):
        rng = Random(4321)
        state = rng.getstate()
        expected = []
        for candidates in ((1, 2), (2, 3, 4)):
            rng.setstate(state)
            expected.append(rng.choice(candidates))
        rng.setstate(state)
        self.assertEqual(matched_choices(rng, (1, 2), (2, 3, 4)), tuple(expected))
        self.assertEqual(rng.getstate(), state)

    def test_observer_probe_does_not_change_state_and_respects_budget(self):
        cfg = replace(self.cfg, learning_memory_capacity=8)
        schedule = schedule_for(cfg.random_seed, 'D2')
        for arch in ('Q1', 'Q1-choice-ablation'):
            observer = ChoiceAblationObserver(lambda *_: None, 'B', schedule)
            kwargs = dict(settings('B'), physical_architecture=arch, resource_ecology=ecology_config('E2'),
                          dynamic_resource=DynamicResourceConfig(50))
            plain = Simulation(cfg, **kwargs)
            observed = Simulation(cfg, **kwargs, resource_observer=observer, social_learning_observer=observer)
            for _ in range(12):
                plain.step()
                observed.step()
                self.assertEqual(fingerprint(observed), fingerprint(plain))
                self.assertTrue(all(h.brain.memory_size <= 8 for h in observed.agents))
            self.assertGreater(observer.total['base_evictions'] + observer.total['residual_evictions'], 0)

    def test_ablation_requires_perception(self):
        with self.assertRaisesRegex(ValueError, 'perception'):
            Simulation(self.cfg, physical_architecture='Q1-choice-ablation')
