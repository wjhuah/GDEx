import argparse
import json
from pathlib import Path


class ExampleCatalog:
    def __init__(self, folder=None):
        self.folder = Path(folder or Path(__file__).resolve().parent)
        self.index = json.loads((self.folder / 'index.json').read_text(encoding='utf-8'))

    def entry(self, tla):
        return self.index['entries'][tla.strip().upper()]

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
                row.update(tla=entry['tla'], lemma=entry['lemma'], meaning=entry['gloss'],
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
        return list(self._rows(tla, dialect))

    def get_examples(self, tla, dialect='sahidic', limit=10):
        if not 0 <= limit <= 10:
            raise ValueError('Limit must lie between zero and ten')
        indices = self.entry(tla)['dialects'][dialect]['rf_recommended_indices'][:limit]
        return list(self._rows(tla, dialect, indices))

    def get_set(self, tla, dialect='sahidic', size=3):
        if size not in (3, 5):
            raise ValueError('Set size must be three or five')
        group = self.entry(tla)['dialects'][dialect]
        if 'example_sets' not in group:
            raise LookupError('Set selection is unavailable for this dialect')
        indices = group['example_sets']['three' if size == 3 else 'five']
        return list(self._rows(tla, dialect, indices))


def get_table(tla, dialect='sahidic'):
    return ExampleCatalog().get_table(tla, dialect)


def get_examples(tla, dialect='sahidic', limit=10):
    return ExampleCatalog().get_examples(tla, dialect, limit)


def get_set(tla, dialect='sahidic', size=3):
    return ExampleCatalog().get_set(tla, dialect, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tla')
    parser.add_argument('--dialect', default='sahidic', choices=['sahidic', 'bohairic'])
    parser.add_argument('--top', type=int)
    parser.add_argument('--set-size', type=int, choices=[3, 5])
    args = parser.parse_args()
    catalog = ExampleCatalog()
    rows = catalog.get_set(args.tla, args.dialect, args.set_size) if args.set_size else catalog.get_examples(args.tla, args.dialect, args.top) if args.top is not None else catalog.get_table(args.tla, args.dialect)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
