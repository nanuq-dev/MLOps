"""Construit le dataset fusionne et le sauvegarde dans data/processed/.

Lancable via `make data` ou `uv run python -m project_6.build_dataset`.

C'est l'etape qui transforme les 8 CSV bruts en un unique fichier pret a
explorer/modeliser. On sauvegarde en Parquet (plus compact et plus rapide
que CSV, conserve les types).
"""

from pathlib import Path

from project_6.data import load_credit_data

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_FILE = OUT_DIR / "credit_merged.parquet"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement et fusion des tables (cela peut prendre 1-2 min)...")
    df = load_credit_data(RAW_DIR, train=True)

    print(f"Dataset fusionne : {df.shape[0]} clients x {df.shape[1]} colonnes")
    df.to_parquet(OUT_FILE, index=False)
    print(f"Sauvegarde -> {OUT_FILE}")


if __name__ == "__main__":
    main()
