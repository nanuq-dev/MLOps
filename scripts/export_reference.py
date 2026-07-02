"""Exporte un echantillon des donnees d'entrainement comme reference de drift.

Le service Evidently compare la production a cette reference. On extrait les
memes features que celles exposees par l'API, depuis le dataset preprocesse.

Usage : uv run python scripts/export_reference.py
"""

from pathlib import Path
import pandas as pd

# Features suivies pour le drift (memes que l'API expose)
FEATURES = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
]

SRC = Path("data/processed/credit_merged.parquet")
OUT = Path("monitoring/evidently/reference.parquet")


def main():
    df = pd.read_parquet(SRC)
    # Ne garder que les features suivies (en minuscules pour matcher l'API)
    available = [c for c in FEATURES if c in df.columns]
    sample = df[available].sample(n=min(1000, len(df)), random_state=42)
    # Renommer en minuscules (convention de l'API / des logs de production)
    sample.columns = [c.lower() for c in sample.columns]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(OUT, index=False)
    print(f"Reference exportee : {OUT} ({len(sample)} lignes, {len(sample.columns)} features)")


if __name__ == "__main__":
    main()
