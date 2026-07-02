"""Preprocessing du dataset Home Credit : nettoyage, feature engineering, pipeline.

L'organisation suit une separation stricte pour eviter toute FUITE DE DONNEES
(data leakage) :

1. Operations "sans apprentissage" (faites une fois, en amont, sur le DataFrame) :
   - tri des colonnes (suppression du quasi-vide et de la variance nulle) ;
   - feature engineering metier (ratios calcules ligne a ligne).
   Ces operations ne calculent aucun parametre a partir des donnees : les faire
   avant le split train/test ne cree pas de fuite.

2. Operations "avec apprentissage" (dans un Pipeline sklearn, apprises pli par pli) :
   - imputation (apprend une mediane / un mode) ;
   - encodage (apprend la liste des categories) ;
   - scaling (apprend moyenne / ecart-type).
   Elles DOIVENT etre dans le pipeline pour etre reapprises sur chaque pli de
   cross-validation, sur le train uniquement.

La logique generique (tri de colonnes, construction de pipeline) est une bonne
candidate a remonter dans nanuq apres validation. La connaissance metier
(quelles colonnes, quels ratios Home Credit) reste ici.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Colonnes a ne jamais traiter comme des features
# --------------------------------------------------------------------------- #
ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"


# --------------------------------------------------------------------------- #
# 1. Operations sans apprentissage (en amont, pas de fuite)
# --------------------------------------------------------------------------- #
def drop_uninformative_columns(
    df: pd.DataFrame,
    nan_threshold: float = 0.90,
    drop_constant: bool = True,
    protect: tuple[str, ...] = (ID_COL, TARGET_COL),
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Supprime les colonnes quasi-vides et constantes.

    Approche volontairement CONSERVATRICE : on ne retire que ce qui est
    quasiment inexploitable (taux de NaN > seuil) ou sans information (variance
    nulle). On ne supprime PAS sur un seuil de NaN agressif, car une colonne
    partiellement vide peut rester predictive (l'absence d'information a parfois
    du sens). La reduction fine de dimension est laissee au modele (regularisation).

    Parameters
    ----------
    df : DataFrame d'entree.
    nan_threshold : proportion de NaN au-dela de laquelle une colonne est retiree.
    drop_constant : si True, retire aussi les colonnes a valeur unique.
    protect : colonnes a ne jamais supprimer (id, cible).

    Returns
    -------
    (df_filtre, rapport) ou rapport detaille les colonnes retirees et pourquoi.
    """
    df = df.copy()
    protected = set(protect)

    # Colonnes trop vides
    nan_ratio = df.isna().mean()
    too_empty = [
        c for c in df.columns
        if c not in protected and nan_ratio[c] > nan_threshold
    ]

    # Colonnes constantes (une seule valeur unique, NaN exclus)
    constant = []
    if drop_constant:
        for c in df.columns:
            if c in protected or c in too_empty:
                continue
            if df[c].nunique(dropna=True) <= 1:
                constant.append(c)

    to_drop = too_empty + constant
    df = df.drop(columns=to_drop)

    report = {
        "dropped_too_empty": too_empty,
        "dropped_constant": constant,
        "n_dropped": len(to_drop),
        "n_remaining": df.shape[1],
    }
    return df, report


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cree des ratios metier a partir des colonnes d'application.

    Ces features sont calculees ligne a ligne (aucun parametre appris -> pas de
    fuite). Ce sont des indicateurs financiers classiques du credit scoring,
    souvent tres predictifs sur ce dataset. Chaque ratio n'est cree que si ses
    colonnes sources sont presentes.

    Ratios crees :
    - CREDIT_INCOME_RATIO : montant du credit / revenu (capacite d'endettement).
    - ANNUITY_INCOME_RATIO : annuite / revenu (taux d'effort).
    - CREDIT_TERM : annuite / credit (proxy de la duree du pret).
    - DAYS_EMPLOYED_RATIO : anciennete emploi / age (stabilite professionnelle).
    """
    df = df.copy()

    def safe_div(num, den):
        # Division protegee : evite les divisions par zero (-> NaN, imputes ensuite)
        return num / den.replace(0, np.nan)

    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(df.columns):
        df["CREDIT_INCOME_RATIO"] = safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])

    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(df.columns):
        df["ANNUITY_INCOME_RATIO"] = safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])

    if {"AMT_ANNUITY", "AMT_CREDIT"} <= set(df.columns):
        df["CREDIT_TERM"] = safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])

    if {"DAYS_EMPLOYED", "DAYS_BIRTH"} <= set(df.columns):
        df["DAYS_EMPLOYED_RATIO"] = safe_div(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])

    return df


# --------------------------------------------------------------------------- #
# 2. Construction du pipeline sklearn (avec apprentissage, pli par pli)
# --------------------------------------------------------------------------- #
def split_feature_types(
    df: pd.DataFrame,
    ordinal_cols: list[str] | None = None,
    protect: tuple[str, ...] = (ID_COL, TARGET_COL),
) -> dict[str, list[str]]:
    """Range les colonnes en trois familles selon leur traitement.

    - numeric  : imputation mediane + scaling.
    - ordinal  : categorielles AVEC ordre naturel -> encodage ordinal.
    - nominal  : categorielles SANS ordre -> one-hot.

    `ordinal_cols` liste les colonnes a traiter en ordinal (le reste du
    categoriel est nominal).
    """
    ordinal_cols = ordinal_cols or []
    protected = set(protect)

    feature_cols = [c for c in df.columns if c not in protected]

    numeric, ordinal, nominal = [], [], []
    for c in feature_cols:
        # On considere comme categorielle toute colonne non numerique :
        # object (texte classique), category, ou string (dtype pandas natif).
        is_categorical = not pd.api.types.is_numeric_dtype(df[c])
        if is_categorical:
            if c in ordinal_cols:
                ordinal.append(c)
            else:
                nominal.append(c)
        else:
            numeric.append(c)

    return {"numeric": numeric, "ordinal": ordinal, "nominal": nominal}


def build_preprocessor(
    feature_types: dict[str, list[str]],
    ordinal_categories: list[list[str]] | None = None,
) -> ColumnTransformer:
    """Assemble le ColumnTransformer qui prepare les features.

    Chaque famille de colonnes recoit son propre sous-pipeline :
    - numeric : imputation par la MEDIANE (robuste aux valeurs extremes) + scaling.
    - ordinal : imputation par le mode + encodage ordinal (respecte l'ordre fourni).
    - nominal : imputation par le mode + one-hot (ignore les categories inconnues).

    Le tout est encapsule dans un ColumnTransformer, lui-meme inserable dans un
    Pipeline avec le modele. Resultat : toutes les transformations s'apprennent
    sur le train de chaque pli -> pas de fuite.

    Note sur l'imputation : les NaN "structurels" (clients sans historique) ont
    deja ete mis a 0 en amont par `fill_structural_nans`. L'imputation mediane
    ici ne concerne donc plus que les NaN "natifs" residuels.
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    transformers = [("num", numeric_pipe, feature_types["numeric"])]

    if feature_types["ordinal"]:
        ordinal_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(
                categories=ordinal_categories or "auto",
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )),
        ])
        transformers.append(("ord", ordinal_pipe, feature_types["ordinal"]))

    if feature_types["nominal"]:
        nominal_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("nom", nominal_pipe, feature_types["nominal"]))

    return ColumnTransformer(transformers, remainder="drop")


# --------------------------------------------------------------------------- #
# 3. Imputation des NaN structurels (en amont)
# --------------------------------------------------------------------------- #
def fill_structural_nans(
    df: pd.DataFrame,
    prefixes: tuple[str, ...] = ("BUREAU", "BB", "PREV", "POS", "INST", "CC"),
) -> pd.DataFrame:
    """Impute par 0 les NaN structurels des colonnes agregees.

    Les colonnes issues des satellites (prefixees BUREAU_, PREV_, etc.) sont NaN
    pour les clients sans historique correspondant. Ce NaN signifie "absence"
    (zero credit, zero paiement) : on l'impute donc par 0, ce qui est porteur de
    sens, plutot que par une mediane qui inventerait un historique fictif.

    Les colonnes natives d'application (non prefixees) ne sont PAS touchees ici :
    leurs NaN seront imputes par la mediane/mode dans le pipeline.
    """
    df = df.copy()
    structural_cols = [
        c for c in df.columns
        if any(c.startswith(p + "_") for p in prefixes)
    ]
    df[structural_cols] = df[structural_cols].fillna(0)
    return df
