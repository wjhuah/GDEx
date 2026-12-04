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


if __name__ == '__main__':
    unittest.main()
