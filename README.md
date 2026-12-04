# GDEx

Coptic dictionary examples by TLA ID and dialect. Python 3; no server or runtime dependencies.

On a new computer, install Python 3 and Git, then run:

```sh
git clone --depth 1 https://github.com/wjhuah/GDEx.git
cd GDEx
python3 examples.py C998
```

On Windows, use `py` in place of `python3`. For an existing clone, run `git pull` inside `GDEx` to update.

```python
from examples import get_table, get_examples, get_set

rows = get_table("C998", "sahidic")
top10 = get_examples("C998", "sahidic")
three = get_set("C998", "sahidic", size=3)
```

```sh
python3 examples.py C998 --dialect sahidic
python3 examples.py C998 --all --json
python3 examples.py C998 --dialect sahidic --top 3
python3 examples.py ⲁⲗⲟⲩ --top 3
```

Lemma/form queries are case-insensitive. If several entries match, the terminal lists their TLA IDs, meanings, gender and available recommendations, then accepts a TLA ID or option number. Use `--entry C49` to choose directly or `--list` to list entries. Piped/non-interactive queries list the entry options without prompting. Matches use whole lemmas or dialect-attested forms.

```python
from examples import find_entries, get_table

options = find_entries("ⲁⲗⲟⲩ", "sahidic")
rows = get_table("C49", "sahidic")
```

Unique lemma/form matches also work with `get_table`, `get_examples` and `get_set`. Ambiguous calls raise `AmbiguousEntryError`, whose `entries` attribute contains the options; choose a TLA ID explicitly.

The terminal shows the PCA-selected Sahidic set of three as readable Coptic, English and source text by default; other dialects use the first three RF recommendations. Use `--top 3` for RF ranking order, `--scores` for scores, `--json` for full records including TT tokens, or `--all` for every retained candidate.

`get_table` returns all retained candidates, including model rejections and pending cases. Rows contain Coptic, English, TT tokens, dependencies, source, target token IDs and precomputed inclusion/ranking scores. `classifier_accepted` applies the 0.5 RF threshold; `eligible` also applies alignment, context and duplicate checks. Pending cases retain their scores and reasons.

`index.json` and `corpora/` must stay beside `examples.py`. Data shards support direct byte-offset reads and stay below 25 MB. The two dialects have separate candidate groups. Sahidic has precomputed three/five-example sets.

Set selection uses separate TF-IDF and centered PCA projections: 73 lexical dimensions and 27 dependency dimensions, weighted 0.25/0.75. Inclusion and ranking forests are unchanged. To read a complementary set of three:

```sh
python3 examples.py C998 --set-size 3
```

Inclusion: Random Forest classification. Ranking: Random Forest regression. Each stage uses 14 features, 200 trees for Sahidic and 100 for Bohairic. `modeling.py` contains optional fitting and set-selection utilities (`pip install -r requirements-training.txt`). Shared spelling alone triggers no winner-takes-all exclusion: `sense_contrasts.json` lists explicit contrasts; close cases remain pending. Source alignment fixes and native tags remain traceable.

Sources: [Coptic Scriptorium](https://github.com/CopticScriptorium/corpora), [KELLIA](https://github.com/KELLIA/dictionary), and Crum citations. Dictionary data: CC BY-SA 4.0; corpus licenses are stored per sentence. Corrected English alignments use the public-domain Brenton translation. Code: Apache 2.0.
