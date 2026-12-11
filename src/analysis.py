# %% [markdown]
# # Рекомендации на чековых данных: правила, гибрид и проверка качества
# Данные: обезличенные чеки Флоры (supermarket и discounter), май–октябрь 2026.
# Сначала запустите `python src/prepare_data.py "Флора (1).xlsb"`.

# %%
import itertools
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(42)
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
lines = pd.read_csv(ROOT / "data" / "flora_lines.csv.gz", parse_dates=["dt"])
SHEET = "1_supermarket"          # можно поменять на "3_discounter"
K = 3                            # длина списка рекомендаций
A, B = 0.7, 0.3                  # веса гибрида: score = A·rule_norm + B·category_sim
MIN_ITEM_CHECKS = 30             # товар участвует, если он есть хотя бы в 30 чеках обучения
MIN_PAIR_CHECKS = 10             # пара учитывается, если она встретилась хотя бы в 10 чеках

# %% [markdown]
# ## 1. Подготовка корзин
# Убираем возвраты и пакеты (пакет есть почти в каждом третьем чеке и забивает все правила),
# повторные строки одного товара в чеке схлопываем.

# %%
df = lines[(lines.sheet == SHEET) & (lines.operation_type == "Приход") & (lines.category_2 != "Пакеты")]
products = df.drop_duplicates("pn_id_external").set_index("pn_id_external")[["product_name_cleaned", "category_1", "category_2"]]
checks = df.groupby("receipt_id").agg(dt=("dt", "min"), items=("pn_id_external", lambda s: sorted(set(s))), total=("line_total", "sum"))
print(f"Чеков: {len(checks):,}, товаров: {df.pn_id_external.nunique():,}, "
      f"в среднем уникальных товаров в чеке: {checks['items'].str.len().mean():.2f}")

# %% [markdown]
# ## 2. Разбиение по времени 80/20
# Первые 80% периода — обучение, последние 20% — проверка «в будущем». Случайно не перемешиваем.

# %%
cut = checks.dt.min() + 0.8 * (checks.dt.max() - checks.dt.min())
train, test = checks[checks.dt < cut], checks[checks.dt >= cut]
print(f"Граница: {cut:%d.%m.%Y}. Обучение: {len(train):,} чеков, проверка: {len(test):,} чеков")

# %% [markdown]
# ## 3. Ассоциативные правила A → B (support, confidence, lift)
# Считаем пары напрямую по чекам обучения: это то же, что Apriori для правил длины 2,
# но быстрее на тысячах товаров. Ниже есть сверка с mlxtend.

# %%
N = len(train)
item_cnt = Counter(i for items in train["items"] for i in items)
keep = {i for i, c in item_cnt.items() if c >= MIN_ITEM_CHECKS}
pair_cnt = Counter()
for items in train["items"]:
    its = [i for i in items if i in keep]
    pair_cnt.update(itertools.combinations(its, 2))

rows = []
for (a, b), n in pair_cnt.items():
    if n < MIN_PAIR_CHECKS:
        continue
    for x, y in ((a, b), (b, a)):
        rows.append((x, y, n / N, n / item_cnt[x], n * N / (item_cnt[x] * item_cnt[y]), n))
rules = pd.DataFrame(rows, columns=["a", "b", "support", "confidence", "lift", "n_checks"])
short = products.product_name_cleaned.str.replace(r"\s*\(\(\d+\)\)", "", regex=True)
rules["a_name"] = rules.a.map(short)
rules["b_name"] = rules.b.map(short)
rules["same_cat"] = rules.a.map(products.category_2) == rules.b.map(products.category_2)
print(f"Товаров в модели: {len(keep):,}, правил: {len(rules):,}")
rules.sort_values("lift", ascending=False).head(10)[["a_name", "b_name", "support", "confidence", "lift"]]

# %% [markdown]
# Самые сильные правила — это вкусы одного продукта (корм с курицей → тот же корм с ягнёнком).
# Для предпринимателя полезнее связки между разными товарами (не вкусами одной линейки):

# %%
first2 = lambda x: " ".join(x.lower().split()[:2])
cross = rules[~rules.same_cat & (rules.a_name.map(first2) != rules.b_name.map(first2)) & (rules.n_checks >= 30)]
cross = cross[cross.a < cross.b].sort_values("lift", ascending=False)  # одна запись на пару
cross.head(10)[["a_name", "b_name", "support", "confidence", "lift"]]

# %% [markdown]
# ## 4. Связки на уровне категорий (что докупить в магазин)
# Здесь товаров мало, поэтому работает классический Apriori из mlxtend.

# %%
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

te = TransactionEncoder()
cat_df = pd.DataFrame(te.fit(train["items"].apply(lambda its: sorted({products.category_2[i] for i in its})))
                      .transform(train["items"].apply(lambda its: sorted({products.category_2[i] for i in its}))), columns=te.columns_)
freq = apriori(cat_df, min_support=0.01, use_colnames=True)
cat_ap = association_rules(freq, metric="lift", min_threshold=1.2)
cat_ap = cat_ap[(cat_ap.antecedents.apply(len) == 1) & (cat_ap.consequents.apply(len) == 1)]
cat_ap.sort_values("lift", ascending=False).head(10)[["antecedents", "consequents", "support", "confidence", "lift"]]

# %%
cat_checks = train["items"].apply(lambda its: sorted({products.category_2[i] for i in its}))
cat_cnt = Counter(c for cs in cat_checks for c in cs)
cat_pair = Counter(p for cs in cat_checks for p in itertools.combinations(cs, 2))
cat_rules = pd.DataFrame(
    [(a, b, n / N, n / cat_cnt[a], n * N / (cat_cnt[a] * cat_cnt[b])) for (a, b), n in cat_pair.items() for a, b in ((a, b), (b, a))
     if n >= 100],
    columns=["a", "b", "support", "confidence", "lift"])
cat_rules.sort_values("lift", ascending=False).head(10)

# %% [markdown]
# ## 5. Рекомендатели
# * **База** — всегда 3 самых популярных товара (кроме уже лежащих в корзине).
# * **Правила** — кандидат B получает максимум confidence(A → B) по товарам A в корзине.
# * **Правила по lift** — то же, но сила связи = lift. Для сравнения: lift завышает редкие товары.
# * **Гибрид** — `score = 0.7·rule_norm + 0.3·category_sim`, где
#   `rule_norm` — сила связи по правилам (confidence, делённый на максимум среди кандидатов, от 0 до 1),
#   `category_sim` — доля товаров корзины из той же категории category_2, что и B (от 0 до 1).
#   Контентная часть подтягивает популярные товары нужной категории, даже когда правил нет.

# %%
popular = [i for i, _ in item_cnt.most_common() if i in keep]
by_a, by_a_lift = defaultdict(list), defaultdict(list)
for r in rules.itertuples():
    by_a[r.a].append((r.b, r.confidence))
    by_a_lift[r.a].append((r.b, r.lift))
cat_of = products.category_2.to_dict()
pop_rank = {i: r for r, i in enumerate(popular)}
top_in_cat = defaultdict(list)
for i in popular:
    top_in_cat[cat_of[i]].append(i)


def rec_popular(basket, k=K):
    return [i for i in popular if i not in basket][:k]


def rule_scores(basket, table=None):
    table = by_a if table is None else table
    s = defaultdict(float)
    for a in basket:
        for b, conf in table.get(a, ()):
            if b not in basket:
                s[b] = max(s[b], conf)
    return s


def rec_rules(basket, k=K, table=None):
    s = rule_scores(basket, table)
    ranked = sorted(s, key=lambda b: (-s[b], pop_rank.get(b, 1e9)))[:k]
    return (ranked + [i for i in rec_popular(basket, k + len(ranked)) if i not in ranked])[:k]


def rec_hybrid(basket, k=K, a=A, b=B):
    s = rule_scores(basket)
    mx = max(s.values(), default=0) or 1
    cats = Counter(cat_of.get(i) for i in basket)
    cand = set(s)
    for c in cats:                         # контентные кандидаты: топ-10 популярных в категориях корзины
        cand.update(top_in_cat[c][:10])
    cand -= set(basket)
    score = {x: a * s.get(x, 0) / mx + b * cats.get(cat_of.get(x), 0) / len(basket) for x in cand}
    ranked = sorted(score, key=lambda x: (-score[x], pop_rank.get(x, 1e9)))[:k]
    return (ranked + [i for i in rec_popular(basket, k + len(ranked)) if i not in ranked])[:k]

# %% [markdown]
# ## 6. Метрики на периоде проверки
# **hit rate@3** — из чека прячем один случайный товар, по остальным строим топ-3; попадание, если спрятанный товар в топ-3.
# **precision@3 / recall@3** — прячем половину товаров чека; precision@3 = угаданные / 3, recall@3 = угаданные / число спрятанных.
# Берём чеки, где хотя бы 2 товара известны модели.

# %%
rng = np.random.default_rng(42)
test_baskets = [[i for i in its if i in keep] for its in test["items"]]
test_baskets = [b for b in test_baskets if len(b) >= 2]
models = {"База: топ популярных": rec_popular,
          "Правила по lift": lambda b, k=K: rec_rules(b, k, by_a_lift),
          "Правила по confidence": rec_rules,
          "Гибрид 0,7/0,3": rec_hybrid}


def evaluate(rec):
    hits, prec, rec_ = [], [], []
    for b in test_baskets:
        b = list(rng.permutation(b))
        hidden, visible = b[0], b[1:]
        hits.append(hidden in rec(visible))
        half = len(b) // 2
        vis, hid = b[half:], set(b[:half])
        got = len(set(rec(vis)) & hid)
        prec.append(got / K)
        rec_.append(got / len(hid))
    return np.mean(hits), np.mean(prec), np.mean(rec_)


res = {}
for name, f in models.items():
    rng = np.random.default_rng(42)  # одинаковые спрятанные товары для всех моделей
    res[name] = evaluate(f)
metrics = pd.DataFrame(res, index=["hit rate@3", "precision@3", "recall@3"]).T.round(4)
print(f"Чеков в проверке: {len(test_baskets):,}")
metrics

# %% [markdown]
# ## 7. Подбор весов гибрида

# %%
grid = []
for a in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3]:
    rng = np.random.default_rng(42)
    h, p, r = evaluate(lambda bs, k=K, a=a: rec_hybrid(bs, k, a, round(1 - a, 2)))
    grid.append((a, round(1 - a, 2), h, p, r))
pd.DataFrame(grid, columns=["a (lift)", "b (категория)", "hit rate@3", "precision@3", "recall@3"]).round(4)

# %% [markdown]
# ## 8. Графики для отчёта и слайдов

# %%
import matplotlib.pyplot as plt

FIG = ROOT / "notebooks" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ax = checks.dt.dt.hour.value_counts().sort_index().plot.bar(color="#1f4e79", figsize=(8, 4))
ax.set_xlabel("Час"); ax.set_ylabel("Чеков"); ax.set_title("Чеки по часам")
plt.tight_layout(); plt.savefig(FIG / "checks_by_hour.png", dpi=150); plt.show()

ax = (metrics * 100).plot.bar(figsize=(8, 4), color=["#1f4e79", "#2a9d8f", "#e76f51"], rot=0)
ax.set_ylabel("%"); ax.set_title("Качество рекомендаций на периоде проверки (k = 3)")
plt.tight_layout(); plt.savefig(FIG / "metrics.png", dpi=150); plt.show()

top = cat_ap.sort_values("lift", ascending=False)
top = top[top.antecedents.astype(str) < top.consequents.astype(str)].head(8).copy()  # одна запись на пару
top["pair"] = top.antecedents.apply(lambda x: next(iter(x))) + " + " + top.consequents.apply(lambda x: next(iter(x)))
ax = top.set_index("pair").lift[::-1].plot.barh(color="#2a9d8f", figsize=(9, 4.5))
ax.set_xlabel("lift"); ax.set_ylabel(""); ax.set_title("Категории, которые покупают вместе (Apriori)")
plt.tight_layout(); plt.savefig(FIG / "top_rules.png", dpi=150); plt.show()

metrics.to_csv(ROOT / "notebooks" / "metrics.csv")
