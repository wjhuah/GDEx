# GDEx

Get Coptic examples by TLA ID or word form.

```sh
git clone --depth 1 https://github.com/wjhuah/GDEx.git
cd GDEx
python3 examples.py C998
python3 examples.py ⲁⲗⲟⲩ
```

Word search will ignore case. For polysemies, please choose a TLA ID from the list.
On Windows, use `py` instead of `python3`. 

```python
from examples import get_table, get_examples, get_set

rows = get_table("C998", "sahidic")
ten = get_examples("C998", "sahidic")
three = get_set("C998", "sahidic", size=3)
five = get_set("C998", "sahidic", size=5)
```

Current pipeline: Random forest (RF) inclusion → RF ranking → choose 3 or 5 examples. Each RF has 200 trees for Sahidic, 100 for Bohairic (Sahidic has larger data). Sahidic set selection uses BOW + dependency, TF-IDF and PCA (73 + 27 dimensions). Coverage checks how well the selected examples represent the entire candidate pool.

Current γ = 0.2 for word-form coverage in the pool; β = 1 for the `β / length` bonus. Prefer at most 20 whitespace groups; keep longer ones when short examples are too few. 

Optional training tools: `pip install -r requirements-training.txt`.

Sources: [Coptic Scriptorium](https://github.com/CopticScriptorium/corpora), [KELLIA](https://github.com/KELLIA/dictionary), Crum. Code: Apache 2.0. Dictionary: CC BY-SA 4.0. Corpus licenses stay with the records.
