# Данные

Файл `Флора (1).xlsb` (20 МБ) не хранится в репозитории: это обезличенные данные, предоставленные организаторами.
Положите его рядом и выполните:

```
pip install -r requirements.txt
python src/prepare_data.py "Флора (1).xlsb"
```

Скрипт создаст `data/flora_lines.csv.gz` (около 30 МБ, тоже не коммитится).

| Лист | Чеков | Товаров | Позиций в чеке (медиана) | Чеков с 2+ товарами |
| --- | --- | --- | --- | --- |
| 1_supermarket | 53 233 | 2 979 | 4 | 78% |
| 3_discounter | 56 324 | 2 788 | 3 | 78% |
| 2_pharmacy | 12 937 | 3 150 | 1 | 36% |
| 4_autoservice | 3 443 | 2 | 1 | 0% |

Период: 01.05–31.10.2026. Поля: receipt_id, pn_id_external, product_name_cleaned, category_1, category_2,
quantity, unit_price, line_total, shop_type, shop_num, req_doc_date_time, operation_type, pay_method.
Перед расчётом убираем возвраты и пакеты (пакет есть в 29–33% чеков).
