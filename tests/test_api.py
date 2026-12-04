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
        self.assertEqual(group['example_sets']['method'], 'fused_pca_20261204')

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


if __name__ == '__main__':
    unittest.main()
