import unittest
from examples import ExampleCatalog


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ExampleCatalog()

    def test_full_table_includes_model_decisions(self):
        rows = self.catalog.get_table('C998')
        self.assertGreater(len(rows), 10)
        self.assertTrue(all('tokens' in row and 'inclusion' in row and 'eligible' in row for row in rows))

    def test_barley_recommendations(self):
        rows = self.catalog.get_examples('C998')
        self.assertEqual(len(rows), 10)
        self.assertTrue(all('barley' in row['translation'].lower() for row in rows))

    def test_sets_are_nested(self):
        ids = lambda rows: {r['catalog_index'] for r in rows}
        self.assertTrue(ids(self.catalog.get_set('C998',size=3)) <= ids(self.catalog.get_set('C998',size=5)) <= ids(self.catalog.get_examples('C998')))

    def test_pca_selection_metadata(self):
        group = self.catalog.entry('C998')['dialects']['sahidic']
        selection = self.catalog.index['set_selection']['sahidic']
        self.assertEqual(group['example_sets']['method'], selection['method'])
        self.assertEqual(selection['parameters']['lexical_dimensions'] + selection['parameters']['dependency_dimensions'], 100)
        self.assertIn('unit mass', selection['coverage_evaluation']['occurrence_weighting'])
        self.assertFalse(selection['coverage_evaluation']['expert_labels_used'])

    def test_child_gender(self):
        self.assertTrue(self.catalog.get_examples('C49'))
        self.assertEqual(self.catalog.get_examples('C48'), [])

    def test_bohairic_lookup(self):
        self.assertTrue(self.catalog.get_examples('C3553','bohairic'))

    def test_alignment_repairs(self):
        rows = self.catalog.get_table('C6850')
        target = next(r for r in rows if r['id']=='sahidic.ot/22_Song_of_Solomon_06.tt#7')
        self.assertIn('thread',target['translation'])
        self.assertNotIn('queens',target['translation'])

    def test_reviewed_aorist_is_retained_in_table_and_excluded_from_recommendations(self):
        bad = 'sahidic.ot/18_Job_12.tt#10'
        row = next(r for r in self.catalog.get_table('C5675') if r['id'] == bad)
        self.assertFalse(row['eligible'])
        self.assertEqual(row['review_reason'], 'reviewed_aorist_segmentation_conflict')
        self.assertNotIn(bad, {r['id'] for r in self.catalog.get_examples('C5675')})
        self.assertNotIn(bad, {r['id'] for r in self.catalog.get_set('C5675', size=5)})


if __name__ == '__main__':
    unittest.main()
