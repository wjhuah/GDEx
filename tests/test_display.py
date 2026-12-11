import unittest
from examples import marked_targets


class DisplayTests(unittest.TestCase):
    def test_same_form_different_pos_and_target_ids(self):
        row = dict(sent='ϣⲁϥϣⲁ', target_token_ids=['u3'], tokens=[
            dict(id='u1', form='ϣⲁ', pos='AUX'),
            dict(id='u2', form='ϥ', pos='PRON'),
            dict(id='u3', form='ϣⲁ', pos='VERB')])
        self.assertEqual(marked_targets(row, 'VERB'), ('ϣⲁϥ【ϣⲁ】', True))
        self.assertEqual(marked_targets(row, 'NOUN'), ('ϣⲁϥ【ϣⲁ】', False))

    def test_misaligned_text_is_left_unchanged(self):
        row = dict(sent='ϣⲁⲣⲉ', target_token_ids=['u1'], tokens=[dict(id='u1', form='ϣⲁ', pos='AUX')])
        self.assertEqual(marked_targets(row), ('ϣⲁⲣⲉ', False))


if __name__ == '__main__':
    unittest.main()
