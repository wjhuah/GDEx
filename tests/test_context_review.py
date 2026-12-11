import unittest
from examples import ExampleCatalog


class ContextReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ExampleCatalog()

    def test_say_targets_exclude_take_without_discarding_mixed_sentences(self):
        rows = self.catalog.get_table('C7089')
        for row in rows:
            self.assertFalse(any(t['lemma'] == 'ϫⲓ' for t in row['tokens']
                                 if t['id'] in row['target_token_ids']))
        self.assertGreater(self.catalog.index['target_alignment_review_20261211']['mixed_sentences_eligible'], 0)

    def test_sow_targets_exclude_say(self):
        for row in self.catalog.get_table('C7075'):
            self.assertFalse(any(t['lemma'] == 'ϫⲱ' for t in row['tokens']
                                 if t['id'] in row['target_token_ids']))

    def test_native_analysis_is_preserved(self):
        row = next(r for r in self.catalog.get_table('C1785')
                   if r['id'] == 'sahidica.nt/43_John_14.tt#15')
        token = next(t for t in row['tokens'] if t['id'] == 'u415')
        self.assertEqual(token['pos'], 'VERB')
        self.assertEqual(token['native_analysis_before_20261211']['pos'], 'NOUN')

    def test_clause_translation_repair_reaches_all_entry_views(self):
        row = next(r for r in self.catalog.get_table('C615')
                   if r['id'].endswith('psephrem.asceticon.01.tt#49'))
        self.assertEqual(row['translation'], 'We have come to be in subjection.')
        self.assertIn('refuse', row['native_translation_before_20261211'])
