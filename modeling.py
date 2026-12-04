from itertools import combinations
from collections import Counter
import unicodedata
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize

FEATURES = [
    'bound_group_len', 'mean_log_word_frequency', 'pronoun_ratio',
    'n_subordinate_clauses', 'mean_dep_distance', 'context_content_count',
    'filled_argument_roles', 'sense_cosine', 'sense_cosine_margin',
    'sense_overlap', 'target_pos_match_ratio', 'frame_probability',
    'collocation_log_mean', 'target_position_ratio',
]


def fit_inclusion(features, labels, dialect='sahidic'):
    if dialect not in ('sahidic', 'bohairic'):
        raise ValueError('Unknown dialect')
    forest = RandomForestClassifier(
        n_estimators=200 if dialect == 'sahidic' else 100,
        max_depth=16, min_samples_leaf=5, max_features='sqrt',
        class_weight='balanced', random_state=42, n_jobs=4,
    )
    return make_pipeline(SimpleImputer(keep_empty_features=True), forest).fit(features, labels)


def fit_ranking(features, grades, dialect='sahidic'):
    if dialect not in ('sahidic', 'bohairic'):
        raise ValueError('Unknown dialect')
    forest = RandomForestRegressor(
        n_estimators=200 if dialect == 'sahidic' else 100,
        max_depth=16, min_samples_leaf=5,
        max_features=1.0 if dialect == 'sahidic' else 'sqrt',
        random_state=42, n_jobs=4,
    )
    return make_pipeline(SimpleImputer(keep_empty_features=True), forest).fit(features, grades)


def _context_bags(candidate, indices, radius=3):
    tokens = candidate['tokens']
    words = [i for i, t in enumerate(tokens) if t['pos'] != 'PUNCT'
             and any(ch.isalpha() for ch in t['form'])]
    positions = {i: j for j, i in enumerate(words)}
    lexical, syntax, dependency = Counter(), Counter(), Counter()
    windows = []
    byid = {t['id']: i for i, t in enumerate(tokens)}
    weight = 1 / max(1, len(indices))
    for index in indices:
        if index not in positions:
            continue
        window = {'target_id': tokens[index]['id'], 'word': [], 'syntax': []}
        for offset in range(-radius, radius + 1):
            j = positions[index] + offset
            if offset == 0 or not 0 <= j < len(words):
                continue
            i = words[j]
            token = tokens[i]
            tag = f'_#{offset:+d}'
            form = unicodedata.normalize('NFKC', token['form']).casefold()
            head = byid.get(token['head'])
            direction = 'root' if head is None else ('left' if head < i else 'right')
            lexical[form + tag] += weight
            syntag = token['pos'] + ':' + (token['dep'] or 'unknown') + ':' + direction + tag
            syntax[syntag] += weight
            window['word'].append(form + tag)
            window['syntax'].append(syntag)
        target = tokens[index]
        dependency['in:' + (target['dep'] or 'unknown')] += weight
        for child in tokens:
            if child['head'] == target['id']:
                dependency['out:' + (child['dep'] or 'unknown')] += weight
        windows.append(window)
    return lexical, syntax, dependency, windows

def context_bags(sentence, target_ids):
    indices = [i for i,t in enumerate(sentence['tokens']) if t['id'] in target_ids]
    lexical, syntax, target, windows = _context_bags(sentence, indices)
    dependency = {'window:' + k:v for k,v in syntax.items()}
    dependency.update({'target:' + k:v for k,v in target.items()})
    return dict(lexical), dependency


class ContextProjection:
    def __init__(self, dimensions, seed=42):
        self.dimensions, self.seed = dimensions, seed

    def fit(self, bags):
        self.vectorizer = DictVectorizer()
        counts = self.vectorizer.fit_transform(bags)
        self.tfidf = TfidfTransformer()
        values = self.tfidf.fit_transform(counts)
        n = min(self.dimensions, *values.shape)
        self.svd = TruncatedSVD(n_components=n, random_state=self.seed, n_iter=7).fit(values) if values.shape[1] > 1 else None
        return self

    def transform(self, bags):
        values = self.tfidf.transform(self.vectorizer.transform(bags))
        return normalize(self.svd.transform(values) if self.svd is not None else values.toarray())


def combine_contexts(words, dependencies, lexical_weight=.25):
    if not 0 <= lexical_weight <= 1:
        raise ValueError('Weight must lie between zero and one')
    return normalize(np.hstack((np.sqrt(lexical_weight) * normalize(words),
                               np.sqrt(1 - lexical_weight) * normalize(dependencies))))


def select_set(quality, vectors, lengths, size=3, diversity=.7, regret=.15, contains=()):
    size = min(size, len(quality))
    if not size:
        return []
    distance = np.clip(euclidean_distances(vectors) / 2, 0, 1)
    short_quota = min(size, sum(n <= 20 for n in lengths))
    groups = [s for s in combinations(range(len(quality)), size)
              if set(contains) <= set(s) and sum(lengths[i] <= 20 for i in s) == short_quota]
    best = max(np.mean([quality[i] for i in s]) for s in groups)
    groups = [s for s in groups if np.mean([quality[i] for i in s]) >= best - regret - 1e-12]
    def score(s):
        pairs = list(combinations(s, 2))
        difference = np.mean([distance[i,j] for i,j in pairs]) if pairs else 0
        return np.mean([quality[i] for i in s]) + diversity * difference
    return list(max(groups, key=score))


def contrast_decision(probability,tla,competing,contrasts,threshold=.5,margin=.1):
    peers=[float(value) for other,value in competing.items() if frozenset((tla,other)) in contrasts]
    best=max(peers) if peers else None
    if probability<threshold:return False,best,'rf_rejected'
    if best is None:return True,None,None
    if best-probability>=margin:return False,best,'rf_rejected_explicit_contrast'
    if abs(probability-best)<margin:return False,best,'contrast_margin_unresolved'
    return True,best,None
