# GDEx

Get Coptic examples by TLA ID or word form. Python 3, no extra install for lookup.

```sh
git clone --depth 1 https://github.com/wjhuah/GDEx.git
cd GDEx
python3 examples.py C998
python3 examples.py ⲁⲗⲟⲩ
```

Word search ignores case. For several meanings, choose a TLA ID from the list.
On Windows, use `py` instead of `python3`. To update an existing copy: `git pull`.

```python
from examples import get_table, get_examples, get_set

rows = get_table("C998", "sahidic")
ten = get_examples("C998", "sahidic")
three = get_set("C998", "sahidic", size=3)
five = get_set("C998", "sahidic", size=5)
```

Keep `index.json` and `corpora/` beside `examples.py`. For website integration, these two contain the data and saved scores/sets. `get_table` also includes rejected and pending candidates. Use `--json` only when full TT token records are needed.

Current steps: RF inclusion → RF ranking → choose 3 or 5 examples. Each RF has 200 trees for Sahidic, 100 for Bohairic. Sahidic set selection uses BOW + dependency, TF-IDF and PCA (73 + 27 dimensions, weights 0.25/0.75). Target positions have equal weight; each sentence's bag has total weight 1. Coverage checks how well the selected examples represent the candidate pool.

Current γ = 0.2 for word-form coverage; β = 1 for the `β / length` bonus. Prefer at most 20 whitespace groups; keep longer ones when short examples are too few. Same chapter is allowed. The new sets are shorter; expert review will check the quality/diversity tradeoff.

Optional training tools: `pip install -r requirements-training.txt`.

Sources: [Coptic Scriptorium](https://github.com/CopticScriptorium/corpora), [KELLIA](https://github.com/KELLIA/dictionary), Crum. Code: Apache 2.0. Dictionary: CC BY-SA 4.0. Corpus licenses stay with the records.
