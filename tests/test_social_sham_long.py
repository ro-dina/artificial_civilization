"""Independent coverage for the window and allocation validity rules."""
import json
import unittest
from collections import Counter
from unittest.mock import Mock

import pandas as pd

from agents.shared_learning import BASE, RESIDUAL
from experiments.social_sham_long_analysis import compare, lag_counts, repeat_exposure, PASS, FAIL, UNKNOWN
from experiments.social_sham_long_study import DESIGN
from experiments.social_sham_pressure import PressureObserver


class LongValidityTests(unittest.TestCase):
    def test_lags_do_not_cross_absence_gap_or_agent(self):
        frame = pd.DataFrame({
            'agent_id': [1]*8 + [2]*3,
            'own_index': [0, 1, 2, 3, 4, 6, 7, 8, 0, 1, 2],
            'token': [1, 1, 0, 1, 1, 1, 2, 1, 1, 2, 1],
        })
        self.assertEqual(lag_counts(frame, 'token', (1, 2, 3)), {1: (6, 2), 2: (2, 2), 3: (0, 0)})
        self.assertEqual(lag_counts(frame.iloc[1:2], 'token', (1,)), {1: (0, 0)})

    def test_prior_revisits_include_earlier_windows_but_are_agent_local(self):
        frame = pd.DataFrame({'tick': [99, 101, 103, 103], 'agent_id': [1, 1, 1, 2],
                              'base_id': [2, 2, 2, 2], 'b_token': [1, 1, 2, 1], 'used': [1, 2, 2, 1]})
        result = repeat_exposure(frame)
        later = result[result.tick.gt(100)]
        self.assertEqual(list(later.actual_revisit), [True, False, False])
        self.assertEqual(list(later.used_revisit), [False, True, False])
        self.assertNotIn('actual_revisit', frame.columns)

    def test_capacity_below_minimum_is_unknown_even_at_zero_gaps(self):
        thresholds = json.loads(DESIGN.read_text())['thresholds']
        row = Counter({'actual_positive_n': 5500, 'actual_water_direction_mi_bits': .01,
                       'used_water_direction_mi_bits': .003, 'base_retained_mean_rows': 90,
                       'residual_retained_mean_rows': 140, 'choice_at_cap_n': 201,
                       'opportunities': 99, 'agents_with_eviction': 21})
        for lag in thresholds['lags']:
            row[f'actual_lag{lag}_n'] = row[f'used_lag{lag}_n'] = 1001
        check = compare(row, row, thresholds)
        self.assertEqual((check['distribution_status'], check['occupancy_status'], check['capacity_status']),
                         (PASS, PASS, UNKNOWN))
        row['opportunities'] = 100
        self.assertEqual(compare(row, row, thresholds)['capacity_status'], PASS)
        changed = row.copy()
        changed['residual_evictions_per_1000_decisions'] = 6
        self.assertEqual(compare(row, changed, thresholds)['capacity_status'], FAIL)
        changed['actual_water_direction_mi_bits'] = .003
        self.assertEqual(compare(row, changed, thresholds)['water_direction_attenuation'], UNKNOWN)

    def test_incoming_opportunity_is_distinct_from_victim_component(self):
        observer = PressureObserver(Mock(), None, Mock(), Mock())
        observer.allocations = [0, 0]
        observer.opportunities = [0, 0]
        observer.evictions = [0, 0]
        observer.awaiting_replacement = False
        observer.history = Mock()
        observer.history.rows = {}
        observer.history.occupancy = Counter()
        observer.allocated((RESIDUAL, 'resident'))
        observer.evicted((RESIDUAL, 'resident'))
        observer.allocated((BASE, 'replacement'))
        self.assertEqual(observer.opportunities, [1, 0])
        self.assertEqual(observer.evictions, [0, 1])
        self.assertEqual(observer.residency(), (1, 0))
