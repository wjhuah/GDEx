import unittest
import numpy as np
from modeling import unit_mass, normalized_context_bags, overlap_matrix, representative_coverage


class CoverageTests(unittest.TestCase):
    def test_unit_mass_is_invariant_to_count_scaling(self):
        self.assertEqual(unit_mass({'a': 1, 'b': 3}), unit_mass({'a': 2, 'b': 6}))
        self.assertAlmostEqual(sum(unit_mass({'a': 1, 'b': 3}).values()), 1.)

    def test_unrelated_features_dilute_similarity(self):
        matrix = overlap_matrix([{'a': 1}, {'a': 1, 'b': 1}, {'b': 1}])
        self.assertAlmostEqual(matrix[0, 1], .5)
        self.assertEqual(matrix[0, 2], 0.)
        self.assertEqual(matrix[0, 0], 1.)

    def test_complementary_selection_covers_two_usages(self):
        matrix = overlap_matrix([{'a': 1}, {'a': 1}, {'b': 1}, {'b': 1}])
        self.assertAlmostEqual(representative_coverage(matrix, [0, 1]), .5)
        self.assertAlmostEqual(representative_coverage(matrix, [0, 2]), 1.)
        self.assertEqual(representative_coverage(matrix, []), 0.)

    def test_empty_context_is_not_given_perfect_similarity(self):
        self.assertEqual(overlap_matrix([{}])[0, 0], 0.)

    def test_occurrences_get_equal_mass_despite_dependency_degree(self):
        def token(i, head, pos='NOUN'):
            return dict(id=str(i), form='word'+str(i), pos=pos, dep='obj', head=str(head))
        sentence = {'tokens': [token(i, 1 if i < 5 else 8) for i in range(10)]}
        a = normalized_context_bags(sentence, ['1'])
        b = normalized_context_bags(sentence, ['8'])
        combined = normalized_context_bags(sentence, ['1', '8'])
        for channel in range(2):
            self.assertAlmostEqual(sum(combined[channel].values()), 1.)
            for key in a[channel].keys() | b[channel].keys():
                self.assertAlmostEqual(combined[channel].get(key, 0.),
                                       (a[channel].get(key, 0.) + b[channel].get(key, 0.)) / 2)

    def test_invalid_feature_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            unit_mass({'a': -1})
