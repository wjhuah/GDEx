import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from examples import AmbiguousEntryError, ExampleCatalog, main


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ExampleCatalog()

    def test_child_options_keep_gender_and_meaning(self):
        entries = {e['tla']: e for e in self.catalog.find_entries('ⲁⲗⲟⲩ')}
        self.assertIn('C48', entries)
        self.assertIn('C49', entries)
        self.assertEqual(entries['C48']['genders'], ['f'])
        self.assertEqual(entries['C49']['genders'], ['m'])
        self.assertIn('girl', entries['C48']['meaning'])
        self.assertIn('boy', entries['C49']['meaning'])

    def test_coptic_case_insensitive(self):
        self.assertEqual(self.catalog.find_entries('Ϩⲟⲟⲩ'), self.catalog.find_entries('ϩⲟⲟⲩ'))

    def test_other_homograph_families(self):
        for form, expected in [('ⲉⲓⲱⲧ', {'C992','C993','C998'}), ('ⲉϩⲉ', {'C771','C772','C773'}), ('ⲧⲱⲙⲧ', {'C4324','C4325','C4327','C4328'})]:
            self.assertTrue(expected <= {e['tla'] for e in self.catalog.find_entries(form)})

    def test_variant_dialect_is_respected(self):
        self.assertIn('C6965', {e['tla'] for e in self.catalog.find_entries('ⲉϩⲟⲟⲩ','bohairic')})
        self.assertNotIn('C6965', {e['tla'] for e in self.catalog.find_entries('ⲉϩⲟⲟⲩ','sahidic')})

    def test_substrings_do_not_match_child(self):
        self.assertFalse({'C48','C49'} & {e['tla'] for e in self.catalog.find_entries('ⲁⲗⲟ')})

    def test_ambiguous_api_exposes_options(self):
        with self.assertRaises(AmbiguousEntryError) as caught:
            self.catalog.get_table('ⲁⲗⲟⲩ')
        self.assertIn('C49', {e['tla'] for e in caught.exception.entries})

    def test_tla_lookup_is_unchanged(self):
        self.assertEqual(self.catalog.find_entries(' c998 ')[0]['tla'], 'C998')
        self.assertEqual(self.catalog.resolve('c998'), 'C998')

    def test_noninteractive_options_and_explicit_choice(self):
        script = str(Path(__file__).resolve().parents[1] / 'examples.py')
        options = subprocess.run([sys.executable,script,'ⲁⲗⲟⲩ','--list','--json'],capture_output=True,text=True,check=True)
        self.assertIn('C49', {e['tla'] for e in json.loads(options.stdout)})
        result = subprocess.run([sys.executable,script,'ⲁⲗⲟⲩ','--entry','C49','--top','1','--json'],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout)[0]['tla'], 'C49')

    def test_interactive_choice_accepts_tla_id(self):
        output = io.StringIO()
        with patch.object(sys,'argv',['examples.py','ⲁⲗⲟⲩ','--top','1']), patch('sys.stdin.isatty',return_value=True), patch('builtins.input',side_effect=['wrong','C49']), contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            main()
        self.assertIn('(C49)',output.getvalue())
        self.assertNotIn('\"tokens\"',output.getvalue())


if __name__ == '__main__':
    unittest.main()
