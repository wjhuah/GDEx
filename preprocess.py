import copy
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
import unicodedata

PROJECT = Path(__file__).resolve().parent / "corpora"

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
    return sorted(selected)
