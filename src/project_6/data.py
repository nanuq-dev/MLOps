"""Chargement et fusion des tables Home Credit Default Risk.

Le dataset est compose de 8 tables liees par des identifiants :

    application (1 ligne / client, contient la cible TARGET)
        |-- SK_ID_CURR --> bureau (credits aupres d'autres institutions)
        |                      |-- SK_ID_BUREAU --> bureau_balance (solde mensuel)
        |-- SK_ID_CURR --> previous_application (demandes precedentes)
        |-- SK_ID_CURR --> POS_CASH_balance
        |-- SK_ID_CURR --> installments_payments
        |-- SK_ID_CURR --> credit_card_balance

Les tables satellites ont PLUSIEURS lignes par client (relation one-to-many).
Or le modele attend UNE ligne par client. La strategie est donc :
    1. Agreger chaque satellite par SK_ID_CURR (moyenne, somme, min, max...).
    2. Joindre ces agregats a la table application (left join).

La fonction principale est `load_credit_data()`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Cartographie des tables (verifiee sur les donnees reelles)
# --------------------------------------------------------------------------- #
# Cle client universelle : relie tous les satellites a application
KEY_CLIENT = "SK_ID_CURR"
# Cle de credit bureau : relie bureau_balance a bureau
KEY_BUREAU = "SK_ID_BUREAU"
# Cle de credit precedent : niveau intermediaire, non utilise pour l'agregation finale
KEY_PREV = "SK_ID_PREV"

# Noms de fichiers (tels que fournis par Kaggle)
FILES = {
    "application_train": "application_train.csv",
    "application_test": "application_test.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous": "previous_application.csv",
    "pos_cash": "POS_CASH_balance.csv",
    "installments": "installments_payments.csv",
    "credit_card": "credit_card_balance.csv",
}


# --------------------------------------------------------------------------- #
# Brique generique d'agregation
# --------------------------------------------------------------------------- #
def aggregate_by_key(
    df: pd.DataFrame,
    key: str,
    prefix: str,
    num_agg: tuple[str, ...] = ("mean", "sum", "max", "min"),
) -> pd.DataFrame:
    """Resume une table a plusieurs lignes par cle en une seule ligne par cle.

    Pour chaque colonne numerique (hors cles d'identifiant), calcule les
    statistiques demandees. Les colonnes resultantes sont renommees de facon
    explicite : par ex. AMT_CREDIT -> BUREAU_AMT_CREDIT_mean.

    Les colonnes categorielles sont d'abord transformees en indicatrices
    (one-hot) puis moyennees, ce qui donne la frequence de chaque modalite.

    Parameters
    ----------
    df : DataFrame a agreger.
    key : nom de la colonne d'agregation (ex. "SK_ID_CURR").
    prefix : prefixe ajoute aux noms de colonnes (ex. "BUREAU").
    num_agg : liste des fonctions d'agregation pour les colonnes numeriques.

    Returns
    -------
    DataFrame indexe par `key`, une ligne par valeur de cle.

    Notes
    -----
    Cette fonction est GENERIQUE : c'est une bonne candidate a remonter dans
    la librairie nanuq (module aggregation/joining) apres validation.
    """
    df = df.copy()

    # On retire les autres cles d'identifiant pour ne pas les agreger betement
    id_cols = [c for c in df.columns if c.startswith("SK_ID") and c != key]
    df = df.drop(columns=id_cols)

    # Separation numerique / categoriel
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # One-hot des categorielles : chaque modalite devient une colonne 0/1
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, dummy_na=False)

    # Toutes les colonnes (hors cle) sont desormais numeriques
    grouped = df.groupby(key).agg(num_agg)

    # Aplatissement du MultiIndex de colonnes : ("AMT_CREDIT", "mean") -> "AMT_CREDIT_mean"
    grouped.columns = [f"{prefix}_{col}_{stat}" for col, stat in grouped.columns]

    # Nombre de lignes agregees par cle (ex. nb de credits du client) : feature utile
    counts = df.groupby(key).size().rename(f"{prefix}_COUNT")
    grouped = grouped.join(counts)

    return grouped


# --------------------------------------------------------------------------- #
# Agregations specifiques Home Credit
# --------------------------------------------------------------------------- #
def build_bureau_features(raw_dir: Path) -> pd.DataFrame:
    """Construit les features bureau (+ bureau_balance) agregees par client.

    bureau_balance n'a que SK_ID_BUREAU : on l'agrege d'abord par credit bureau,
    on le rattache a bureau, puis on agrege le tout par client.
    """
    bureau = pd.read_csv(raw_dir / FILES["bureau"])
    bureau_balance = pd.read_csv(raw_dir / FILES["bureau_balance"])

    # Etape 1 : agregation de bureau_balance au niveau du credit bureau
    bb_agg = aggregate_by_key(
        bureau_balance, key=KEY_BUREAU, prefix="BB", num_agg=("mean", "min", "max")
    )

    # Etape 2 : rattachement a bureau (left join sur SK_ID_BUREAU)
    bureau = bureau.merge(bb_agg, how="left", on=KEY_BUREAU)

    # Etape 3 : agregation finale par client
    bureau_agg = aggregate_by_key(bureau, key=KEY_CLIENT, prefix="BUREAU")
    return bureau_agg


def build_previous_features(raw_dir: Path) -> pd.DataFrame:
    """Agrege previous_application par client."""
    previous = pd.read_csv(raw_dir / FILES["previous"])
    return aggregate_by_key(previous, key=KEY_CLIENT, prefix="PREV")


def build_pos_cash_features(raw_dir: Path) -> pd.DataFrame:
    """Agrege POS_CASH_balance par client."""
    pos = pd.read_csv(raw_dir / FILES["pos_cash"])
    return aggregate_by_key(pos, key=KEY_CLIENT, prefix="POS")


def build_installments_features(raw_dir: Path) -> pd.DataFrame:
    """Agrege installments_payments par client."""
    inst = pd.read_csv(raw_dir / FILES["installments"])
    return aggregate_by_key(inst, key=KEY_CLIENT, prefix="INST")


def build_credit_card_features(raw_dir: Path) -> pd.DataFrame:
    """Agrege credit_card_balance par client."""
    cc = pd.read_csv(raw_dir / FILES["credit_card"])
    return aggregate_by_key(cc, key=KEY_CLIENT, prefix="CC")


# --------------------------------------------------------------------------- #
# Fonction principale
# --------------------------------------------------------------------------- #
def load_credit_data(raw_dir: str | Path = "data/raw", train: bool = True) -> pd.DataFrame:
    """Charge et fusionne toutes les tables en un seul DataFrame par client.

    Parameters
    ----------
    raw_dir : repertoire contenant les CSV bruts Kaggle.
    train : si True, utilise application_train (avec TARGET) ;
            si False, application_test (sans TARGET, pour la prediction).

    Returns
    -------
    DataFrame avec une ligne par client (SK_ID_CURR) et toutes les features
    agregees des tables satellites jointes a la table application.
    """
    raw_dir = Path(raw_dir)

    # Table centrale
    base_file = FILES["application_train"] if train else FILES["application_test"]
    df = pd.read_csv(raw_dir / base_file)

    # Construction et jointure de chaque bloc de features satellites
    for builder in (
        build_bureau_features,
        build_previous_features,
        build_pos_cash_features,
        build_installments_features,
        build_credit_card_features,
    ):
        feats = builder(raw_dir)
        df = df.merge(feats, how="left", on=KEY_CLIENT)

    return df
