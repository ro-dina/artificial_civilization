from dataclasses import replace
from random import Random
import unittest

import pandas as pd

from agents.learning import Physiology
from agents.observation import SILENCE, TileObservation
from agents.social_learning import SocialFeatures, SocialLearningObservation
from agents.social_sham import ShamLearningBrain, ShamReference
from config import Config
from experiments.dense_resource_study import settings
from experiments.resource_ecology_experiments import ecology_config, fingerprint
from experiments.social_sham_analysis import corrected_mi
from experiments.social_sham_study import count_transitions
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig


# Episode starts use whole token 6, subsequent positive input uses whole token 2.
def row(token):
    return tuple(int(i == token) for i in range(1, 11))


REFERENCE = ShamReference((row(6), *(row(2) for _ in range(10))))
CFG = Config.evolution(brain='learning', random_seed=89, max_ticks=60, initial_population=3)


class ShamTests(unittest.TestCase):
    def test_reference_uses_own_adjacent_turns_and_resets_at_absence(self):
        frame = pd.DataFrame({'agent_id':[2,1,1,2,1,1], 'own_index':[0,3,0,1,1,5],
                              'b_token':[8,3,2,9,0,1]})
        counts = count_transitions(frame)
        self.assertEqual(int(counts.loc[0, [1,2,3,8]].sum()), 4)
        self.assertEqual(int(counts.loc[8,9]), 1)
        self.assertEqual(int(counts.to_numpy().sum()), 5)

    def test_actual_mask_and_whole_tokens_used_in_pending_learning_state(self):
        h = Simulation(CFG).agents[0]
        b = ShamLearningBrain(Random(7),CFG,REFERENCE,0)
        states = []
        for tick, real in enumerate([1,7,0,4],1):
            obs = SocialLearningObservation(tick,(TileObservation(0,0,0,1),),SILENCE,SocialFeatures(real))
            original = b.state(Physiology.capture(h),obs)
            b.choose_action(h,obs)
            states.append(b.decision_state[-1])
            self.assertEqual(b.decision_state[:-1],original)
            self.assertEqual(b._vocal_pending.state,original)
            b.observe_outcome(Physiology.capture(h))
        self.assertEqual(states,[6,2,0,6])
        self.assertEqual(b.learning_updates,3)
        self.assertIn(b.components((*original,6))[1],b._values)

    def test_rng_is_separate_and_replayable(self):
        ref = ShamReference(tuple((1,)*10 for _ in range(11)))
        b1 = ShamLearningBrain(Random(7),CFG,ref,1)
        b2 = ShamLearningBrain(Random(7),CFG,ref,1)
        b3 = ShamLearningBrain(Random(7),CFG,ref,2)
        before = b1.rng.getstate(), b1.vocal_rng.getstate()
        streams = [[ref.sample(0,b.sham_rng) for _ in range(20)] for b in (b1,b2,b3)]
        self.assertEqual(streams[0],streams[1])
        self.assertNotEqual(streams[0],streams[2])
        self.assertEqual(before,(b1.rng.getstate(),b1.vocal_rng.getstate()))

    def test_sham_ignores_which_positive_target_token_occurs(self):
        h = Simulation(CFG).agents[0]
        brains = [ShamLearningBrain(Random(7),CFG,REFERENCE,0) for _ in range(2)]
        choices = []
        for b, real in zip(brains,(2,10)):
            obs = SocialLearningObservation(1,(),SILENCE,SocialFeatures(real))
            choices.append(b.choose_action(h,obs))
        self.assertEqual(choices[0],choices[1])
        self.assertEqual(brains[0].decision_state,brains[1].decision_state)
        self.assertEqual(brains[0].sham_rng.getstate(),brains[1].sham_rng.getstate())

    def test_sham_construction_and_seeded_replay(self):
        with self.assertRaises(ValueError):
            Simulation(CFG,social_sham=REFERENCE)
        with self.assertRaises(ValueError):
            ShamReference(((0,)*10,)*11)
        cfg = replace(CFG,learning_memory_capacity=8)
        args = dict(settings('B'), physical_architecture='Q1',social_sham=REFERENCE,
                    resource_ecology=ecology_config('E2'),dynamic_resource=DynamicResourceConfig(50))
        a,b = [Simulation.create_default(config=cfg,**args) for _ in range(2)]
        for _ in range(10):
            a.step()
            b.step()
            self.assertEqual(fingerprint(a),fingerprint(b))
            self.assertTrue(all(h.brain.memory_size <= 8 for h in a.agents))

    def test_corrected_mi_distinguishes_independent_and_aligned_tokens(self):
        x = pd.Series([1,1,2,2]*100)
        self.assertEqual(corrected_mi(x,pd.Series([0,1,0,1]*100)),0)
        self.assertGreater(corrected_mi(x,x),.99)
