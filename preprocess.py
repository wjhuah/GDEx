import copy
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
import unicodedata

PROJECT = Path(__file__).resolve().parent / "corpora"


@lru_cache(maxsize=1)
def target_reviews():
    path = PROJECT / 'target_reviews.json'
    return json.loads(path.read_text()) if path.exists() else []


@lru_cache(maxsize=1)
def context_reviews():
    path = PROJECT / 'source_reviews_20261211.json'
    return {r['id']: r for r in json.loads(path.read_text())} if path.exists() else {}


def apply_context_review(candidate):
    review = context_reviews().get(candidate.get('id'))
    if not review or review.get('exclude') or pair_digest(candidate) != review['pair_sha256']:
        return candidate
    if 'translation' in review:
        candidate.setdefault('native_translation_before_20261211', candidate['translation'])
        candidate['translation'] = review['translation']
    for token in candidate.get('tokens', []):
        change = review.get('token_changes', {}).get(token['id'])
        if change:
            token.setdefault('native_analysis_before_20261211', {k: token.get(k) for k in change})
            token.update(change)
            token['annotation_repair'] = 'bilingual_context_review_20261211'
    candidate['context_review_20261211'] = review
    return candidate


def reviewed_target_issue(candidate, tla, target_ids):
    if tla == 'C7089' and target_ids and all(t['lemma'] == 'ϫⲓ' for t in candidate['tokens'] if t['id'] in target_ids):
        return 'canonical_lemma_conflict_take_vs_say'
    review = context_reviews().get(candidate.get('id'))
    if review and review.get('exclude') and pair_digest(candidate) == review['pair_sha256']:
        scope = review['reason']
        if tla == review['tla'] or any(x in scope for x in ['remainder of the verse', 'Source span begins', 'Town-name list', 'Coptic ends']):
            return 'source_or_target_review_pending_20261211'
    for review in target_reviews():
        if review['tla'] != tla or review['id'] != candidate['id']:
            continue
        forms = {t['id']: t['form'] for t in candidate['tokens']}
        if (set(target_ids) & set(review['target_token_ids'])
                and pair_digest(candidate) == review['pair_sha256']
                and all(forms.get(t['id']) == t['form'] for t in review['expected_tokens'])):
            return review['reason']
    return None

def norm(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip()


@lru_cache(maxsize=1)
def translation_records():
    path=PROJECT/'translation_alignments.json'
    return {r['id']:r for r in json.loads(path.read_text())} if path.exists() else {}


@lru_cache(maxsize=1)
def boundary_records():
    path=PROJECT/'boundary_alignments.json'
    return {r['id']:r for r in json.loads(path.read_text())} if path.exists() else {}


def pair_digest(candidate):
    return hashlib.sha256((norm(candidate['sent'])+'\0'+norm(candidate['translation'])).encode()).hexdigest()


def repair_translation(candidate):
    if 'sent' not in candidate or 'translation' not in candidate:return candidate
    if candidate.get('source_pair_repaired'):return candidate
    signature=pair_digest(candidate)
    record=translation_records().get(candidate.get('id'))
    if record and signature==record['pair_sha256']:
        candidate['native_translation']=candidate['translation']
        candidate['translation']=record['translation']
        candidate['translation_alignment']=record
    boundary=boundary_records().get(candidate.get('id'))
    if boundary and signature==boundary['pair_sha256']:
        candidate['native_sent']=candidate['sent']
        candidate['native_tokens']=copy.deepcopy(candidate['tokens'])
        candidate['tokens']=copy.deepcopy(boundary['tokens'])
        candidate['sent']=boundary['sent']
        candidate['original_groups']=boundary['original_groups']
        candidate['boundary_alignment']=boundary['provenance']
    text=candidate['translation']
    if text.startswith('('):
        depth=0
        for i,ch in enumerate(text):
            depth+=(ch=='(')-(ch==')')
            if depth==0:
                prefix=text[:i+1]
                if re.search(r'\b(?:page\s+lacuna|continuation of this list|Shenoute[’\x27]s argument)\b',prefix,re.I) and re.search(r'[A-Za-z]{2,}',text[i+1:]):
                    candidate.setdefault('native_translation',text)
                    candidate['translation']=text[i+1:].strip()
                    candidate['editorial_material_removed']=prefix
                break
    candidate['source_pair_repaired']=True
    return candidate


def repair_annotations(candidate):
    apply_context_review(candidate)
    repair_translation(candidate)
    tokens = candidate.get('tokens', [])
    for i,token in enumerate(tokens[:-1]):
        if token.get('form')=='ϯ' and tokens[i+1].get('form')=='ⲥⲱϣ' and any('ϯⲥⲱϣ' in g for g in candidate.get('original_groups',[])):
            unit=dict(tla='C3915',lemma='ϯⲥⲱϣ',token_ids=[token['id'],tokens[i+1]['id']],source='Dictionary C3915; contiguous TT components in one bound group')
            token['lexical_unit']=unit
            tokens[i+1]['lexical_unit']=unit
    for i, token in enumerate(tokens):
        if token.get('form') != 'ϩⲱⲥ' or token.get('pos') != 'CCONJ':
            continue
        previous = tokens[i - 1] if i else {}
        if previous.get('xpos') != 'ART' or previous.get('head') != token.get('id'):
            continue
        token.setdefault('native_pos', token['pos'])
        token.setdefault('native_xpos', token['xpos'])
        token['pos'] = 'NOUN'
        token['xpos'] = 'N'
        token['annotation_repair'] = 'hws_nominal_head_with_direct_article'
    return candidate


def unit_targets(candidate,entry,indices):
    selected={i for i in indices if not candidate['tokens'][i].get('lexical_unit') or candidate['tokens'][i]['lexical_unit']['tla']==entry.tla}
    selected.update(i for i,t in enumerate(candidate['tokens']) if t.get('lexical_unit',{}).get('tla')==entry.tla)
    blocked = {'C7089': 'ϫⲓ', 'C7075': 'ϫⲱ'}.get(entry.tla)
    if blocked:
        selected = {i for i in selected if candidate['tokens'][i]['lemma'] != blocked}
    return sorted(selected)
