"""Чтение Флора (1).xlsb и сохранение очищенных строк чеков в data/flora_lines.csv.gz.

Запуск:  python src/prepare_data.py "путь/к/Флора (1).xlsb"
Нужно:   pip install pyxlsb pandas
Чтение xlsb занимает несколько минут, поэтому делаем это один раз.
"""
import sys
from pathlib import Path

import pandas as pd
from pyxlsb import open_workbook

OUT = Path(__file__).resolve().parent.parent / "data" / "flora_lines.csv.gz"


def read_xlsb(path):
    frames = []
    with open_workbook(path) as wb:
        for sheet in wb.sheets:
            with wb.get_sheet(sheet) as sh:
                rows = [[c.v for c in r] for r in sh.rows()]
            df = pd.DataFrame(rows[1:], columns=rows[0])
            df["sheet"] = sheet
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df):
    # дата Excel (число дней от 1899-12-30) -> datetime
    df["dt"] = pd.to_datetime("1899-12-30") + pd.to_timedelta(df["req_doc_date_time"].astype(float), unit="D")
    df["dt"] = df["dt"].dt.round("min")
    df = df.drop(columns=["req_doc_date_time"])
    for c in ["quantity", "unit_price", "line_total"]:
        df[c] = df[c].astype(float)
    return df


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "Флора (1).xlsb"
    df = clean(read_xlsb(src))
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, compression="gzip")
    print(f"Сохранено {len(df):,} строк в {OUT}")
