import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def query_key(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split()).rstrip('-⸗† ')


class AmbiguousEntryError(ValueError):
    def __init__(self, query, entries):
        self.entries = entries
        super().__init__('Choose a TLA ID for ' + query + ': ' + ', '.join(e['tla'] for e in entries))


class ExampleCatalog:
    def __init__(self, folder=None):
        self.folder = Path(folder or Path(__file__).resolve().parent)
        self.index = json.loads((self.folder / 'index.json').read_text(encoding='utf-8'))

    def entry(self, tla):
        return self.index['entries'][query_key(tla).upper()]

    def find_entries(self, query, dialect='sahidic'):
        if dialect not in self.index['dialects']:
            raise ValueError('Unknown dialect: ' + dialect)
        wanted = query_key(query)
        codes = set(self.index['dialects'][dialect]['codes'])
        matches = []
        direct = bool(re.fullmatch(r'c\d+', wanted))
        for tla, entry in self.index['entries'].items():
            group = entry['dialects'][dialect]
            if direct:
                if tla.casefold() != wanted:
                    continue
                matched = []
            else:
                if group['dictionary_dialect_scope'] != 'attested':
                    continue
                matched = [form for form in entry['forms']
                           if query_key(form) == wanted
                           and (not entry.get('form_dialects', {}).get(form)
                                or codes.intersection(entry['form_dialects'][form]))]
                if query_key(entry['lemma']) != wanted and not matched:
                    continue
            matches.append(dict(tla=tla, lemma=entry['lemma'], meaning=entry['gloss'],
                                pos=entry['pos'], genders=entry.get('genders', []),
                                matching_forms=matched, dialect=dialect,
                                candidate_count=group['basic_candidates'],
                                recommendation_count=len(group['rf_recommended_indices'])))
        return sorted(matches, key=lambda entry: int(entry['tla'][1:]))

    def resolve(self, query, dialect='sahidic'):
        if re.fullmatch(r'c\d+', query_key(query)):
            return self.entry(query)['tla']
        entries = self.find_entries(query, dialect)
        if not entries:
            raise KeyError('No matching lemma or form: ' + query)
        if len(entries) > 1:
            raise AmbiguousEntryError(query, entries)
        return entries[0]['tla']

    def _read(self, location):
        with (self.folder / location['file']).open('rb') as handle:
            handle.seek(location['offset'])
            return json.loads(handle.read(location['nbytes']))

    def _rows(self, tla, dialect, indices=None):
        entry = self.entry(tla)
        group = entry['dialects'][dialect]
        refs = self._read(group['references'])['refs']
        scores = self._read(group['rf_scores'])['scores']
        handles = {}
        try:
            for i in range(len(refs)) if indices is None else indices:
                filename, offset, size, length, target_ids, evidence, negative, retrieval = refs[i]
                if filename not in handles:
                    handles[filename] = (self.folder / filename).open('rb')
                handle = handles[filename]
                handle.seek(offset)
                row = json.loads(handle.read(size))
                probability, rank, accepted, peer, reason = scores[i]
                row.update(tla=entry['tla'], lemma=entry['lemma'], entry_pos=entry['pos'], meaning=entry['gloss'],
                           target_token_ids=target_ids, bound_groups=length,
                           inclusion=probability, ranking=rank, classifier_accepted=probability >= .5, eligible=accepted, accepted=accepted,
                           competing_score=peer, review_reason=reason,
                           status=reason or ('rf_accepted_sense_review_pending' if accepted else 'rf_rejected'),
                           source_evidence=evidence, known_negative=negative,
                           retrieval_evidence=retrieval, length_fallback=length > 20,
                           catalog_index=i)
                yield row
        finally:
            for handle in handles.values():
                handle.close()

    def get_table(self, tla, dialect='sahidic'):
        return list(self._rows(self.resolve(tla, dialect), dialect))

    def get_examples(self, tla, dialect='sahidic', limit=10):
        if not 0 <= limit <= 10:
            raise ValueError('Limit must lie between zero and ten')
        tla = self.resolve(tla, dialect)
        indices = self.entry(tla)['dialects'][dialect]['rf_recommended_indices'][:limit]
        return list(self._rows(tla, dialect, indices))

    def get_set(self, tla, dialect='sahidic', size=3):
        if size not in (3, 5):
            raise ValueError('Set size must be three or five')
        tla = self.resolve(tla, dialect)
        group = self.entry(tla)['dialects'][dialect]
        if 'example_sets' not in group:
            raise LookupError('Set selection is unavailable for this dialect')
        indices = group['example_sets']['three' if size == 3 else 'five']
        return list(self._rows(tla, dialect, indices))


def find_entries(query, dialect='sahidic'):
    return ExampleCatalog().find_entries(query, dialect)


def get_table(tla, dialect='sahidic'):
    return ExampleCatalog().get_table(tla, dialect)


def get_examples(tla, dialect='sahidic', limit=10):
    return ExampleCatalog().get_examples(tla, dialect, limit)


def get_set(tla, dialect='sahidic', size=3):
    return ExampleCatalog().get_set(tla, dialect, size)


def marked_targets(row, entry_pos=None):
    text = row['sent']
    positions = []
    characters = []
    for index, char in enumerate(text):
        if not char.isspace():
            value = unicodedata.normalize('NFKC', char).casefold()
            characters.extend(value)
            positions.extend([index] * len(value))
    compact = ''.join(characters)
    forms = [''.join(unicodedata.normalize('NFKC', t['form']).casefold().split()) for t in row['tokens']]
    native = ''.join(forms)
    mapping = {i: i for i in range(len(native))} if native == compact else {}
    if not mapping:
        matcher = SequenceMatcher(None, native, compact, autojunk=False)
        if matcher.ratio() < .9:
            return text, False
        for tag, a, b, start, end in matcher.get_opcodes():
            if tag == 'equal':
                mapping.update({i: start + i - a for i in range(a, b)})
    wanted = set(row['target_token_ids'])
    spans = []
    offset = 0
    pos_match = True
    for token, form in zip(row['tokens'], forms):
        if form and token['id'] in wanted:
            end = offset + len(form)
            if all(i in mapping for i in range(offset, end)) and mapping[end - 1] - mapping[offset] == len(form) - 1:
                spans.append((positions[mapping[offset]], positions[mapping[end - 1]] + 1))
                pos_match &= entry_pos is None or token['pos'] == entry_pos
        offset += len(form)
    result = []
    cursor = 0
    for start, end in spans:
        result.extend([text[cursor:start], '【', text[start:end], '】'])
        cursor = end
    result.append(text[cursor:])
    return ''.join(result), len(spans) == len(wanted) and pos_match


def print_options(entries, file=None):
    for number, entry in enumerate(entries, 1):
        gender = ','.join(entry['genders']) or 'unspecified'
        print(f"{number}. {entry['tla']} | {entry['lemma']} | {entry['pos']} | {gender} | {entry['meaning']} | {entry['recommendation_count']} recommendations", file=file)


def print_examples(entry, dialect, rows, show_scores=False, show_status=False):
    print(f"{entry['lemma']} ({entry['tla']}) · {entry['pos']} — {entry['gloss']}")
    print('Dialect: ' + dialect)
    print()
    if not rows:
        print('No examples to display.')
    for number, row in enumerate(rows, 1):
        marked, aligned = marked_targets(row, entry['pos'])
        print(f"{number}. {marked}")
        if not aligned:
            native_pos = ', '.join(sorted({t['pos'] for t in row['tokens'] if t['id'] in row['target_token_ids']}))
            print('Target/POS alignment: review pending; native target POS: ' + native_pos)
        print(row['translation'])
        print('Source: ' + (row.get('title') or row['source']))
        if show_scores:
            print(f"Inclusion: {row['inclusion']:.3f} | Ranking: {row['ranking']:.3f}")
        if show_status:
            print('Status: ' + row['status'])
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('query', help='TLA ID, lemma or exact dictionary form')
    parser.add_argument('--dialect', default='sahidic')
    parser.add_argument('--entry', help='Choose a matching TLA ID')
    parser.add_argument('--list', action='store_true', help='List matching entries without loading examples')
    parser.add_argument('--json', action='store_true', help='Output full JSON records, including TT tokens')
    parser.add_argument('--scores', action='store_true', help='Show scores in readable output')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--top', type=int, help='Number of recommendations in RF ranking order')
    selection.add_argument('--all', action='store_true', help='Show the full candidate table')
    selection.add_argument('--set-size', type=int, choices=[3, 5])
    args = parser.parse_args()
    catalog = ExampleCatalog()
    try:
        entries = catalog.find_entries(args.query, args.dialect)
        if not entries:
            parser.error('No matching lemma or form: ' + args.query)
        if args.list or (len(entries) > 1 and not args.entry and not sys.stdin.isatty()):
            if args.json:
                print(json.dumps(entries, ensure_ascii=False, indent=2))
            else:
                print_options(entries)
            return
        if args.entry:
            tla = args.entry.strip().upper()
            if tla not in {e['tla'] for e in entries}:
                parser.error('--entry must be one of the matching TLA IDs')
        elif len(entries) == 1:
            tla = entries[0]['tla']
        else:
            print_options(entries, file=sys.stderr)
            while True:
                try:
                    answer = input('TLA ID or option number (Enter to stop): ').strip()
                except EOFError:
                    return
                if not answer:
                    return
                if answer.isdigit() and 1 <= int(answer) <= len(entries):
                    tla = entries[int(answer) - 1]['tla']
                    break
                if answer.upper() in {e['tla'] for e in entries}:
                    tla = answer.upper()
                    break
                print('Choose one of the listed TLA IDs or numbers.', file=sys.stderr)
        if args.set_size:
            rows = catalog.get_set(tla, args.dialect, args.set_size)
        elif args.all:
            rows = catalog.get_table(tla, args.dialect)
        elif args.top is not None:
            rows = catalog.get_examples(tla, args.dialect, args.top)
        elif 'example_sets' in catalog.entry(tla)['dialects'][args.dialect]:
            rows = catalog.get_set(tla, args.dialect, 3)
        else:
            rows = catalog.get_examples(tla, args.dialect, 3)
    except (KeyError, ValueError, LookupError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print_examples(catalog.entry(tla), args.dialect, rows, args.scores, args.all)


if __name__ == '__main__':
    main()
