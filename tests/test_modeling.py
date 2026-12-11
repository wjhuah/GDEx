import unittest

try:
    import numpy as np
    from modeling import ContextProjection, combine_contexts, select_set
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Optional training dependencies are unavailable')
class ProjectionTests(unittest.TestCase):
    def test_pca_centers_training_matrix_and_limits_dimensions(self):
        bags = [{'a': 2}, {'b': 3}, {'a': 1, 'b': 1}]
        projection = ContextProjection(73).fit(bags)
        matrix = projection.tfidf.transform(projection.vectorizer.transform(bags)).toarray()
        np.testing.assert_allclose(projection.pca.mean_, matrix.mean(axis=0))
        result = projection.transform(bags)
        self.assertEqual(result.shape, (3, 2))
        self.assertTrue(np.isfinite(result).all())

    def test_pca_fused_sets_preserve_length_and_subset_constraints(self):
        bags = [{'a': 1}, {'b': 1}, {'c': 1}, {'a': 1, 'b': 1}, {'b': 1, 'c': 1}, {'d': 1}]
        a = ContextProjection(3).fit(bags).transform(bags)
        b = ContextProjection(2).fit(bags).transform(bags)
        vectors = combine_contexts(a, b)
        self.assertEqual(vectors.shape, (6, 5))
        quality = [.9, .85, .8, .75, .7, .65]
        lengths = [5, 8, 12, 15, 25, 30]
        three = select_set(quality, vectors, lengths)
        five = select_set(quality, vectors, lengths, size=5, contains=three)
        self.assertTrue(set(three) <= set(five))
        self.assertTrue(all(lengths[i] <= 20 for i in three))

    def test_surface_forms_are_rewarded_independently_of_source(self):
        def row(form):
            return dict(source='same', urn='same:chapter', target_token_ids=['u1'],
                        tokens=[dict(id='u1', form=form)])
        rows = [row('like'), row('like'), row('liked')]
        chosen = select_set([.8] * 3, np.zeros((3, 2)), [10] * 3,
                            rows=rows, size=2, gamma=.2)
        self.assertIn(2, chosen)
        self.assertEqual(len(chosen), 2)
        changed = [dict(r, source=str(i), urn=str(i)) for i, r in enumerate(rows)]
        self.assertEqual(chosen, select_set([.8] * 3, np.zeros((3, 2)), [10] * 3,
                                           rows=changed, size=2, gamma=.2))

    def test_lexical_weight_and_optional_length_coordinate(self):
        v = combine_contexts([[1, 0], [1, 0]], [[0, 1], [0, 1]],
                             lexical_weight=.25, length_feature_beta=3, lengths=[12, 19])
        self.assertEqual(v.shape, (2, 5))
        self.assertGreater(v[0, -1], v[1, -1])
        self.assertAlmostEqual(v[0, 0] ** 2 / v[0, 3] ** 2, .25 / .75)
        with self.assertRaises(ValueError):
            combine_contexts([[1]], [[1]], length_feature_beta=1)


if __name__ == '__main__':
    unittest.main()
