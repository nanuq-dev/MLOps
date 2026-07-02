"""Tests de project_6.preprocessing sur des donnees factices.

On verifie la logique de chaque etape sur de petits DataFrames controles :
tri des colonnes, feature engineering, imputation structurelle, et construction
du pipeline sklearn (qui doit s'entrainer et transformer sans erreur).
"""

import numpy as np
import pandas as pd
import pytest

from project_6.preprocessing import (
    add_business_features,
    build_preprocessor,
    drop_uninformative_columns,
    fill_structural_nans,
    split_feature_types,
)


# --------------------------------------------------------------------------- #
# drop_uninformative_columns
# --------------------------------------------------------------------------- #
def test_drop_too_empty_columns():
    """Une colonne au-dela du seuil de NaN doit etre retiree."""
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "good": [1.0, 2.0, 3.0, 4.0],
        "mostly_nan": [1.0, np.nan, np.nan, np.nan],  # 75% NaN
    })
    out, report = drop_uninformative_columns(df, nan_threshold=0.5)
    assert "mostly_nan" in report["dropped_too_empty"]
    assert "good" in out.columns


def test_drop_constant_columns():
    """Une colonne constante (variance nulle) doit etre retiree."""
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3],
        "varies": [1, 2, 3],
        "constant": [5, 5, 5],
    })
    out, report = drop_uninformative_columns(df)
    assert "constant" in report["dropped_constant"]
    assert "varies" in out.columns


def test_protected_columns_never_dropped():
    """ID et TARGET ne doivent jamais etre supprimes, meme si vides/constants."""
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3],
        "TARGET": [1, 1, 1],          # constante, mais protegee
        "feature": [10, 20, 30],
    })
    out, _ = drop_uninformative_columns(df)
    assert "SK_ID_CURR" in out.columns
    assert "TARGET" in out.columns


# --------------------------------------------------------------------------- #
# add_business_features
# --------------------------------------------------------------------------- #
def test_business_features_created():
    """Les ratios metier doivent etre crees quand les colonnes existent."""
    df = pd.DataFrame({
        "AMT_CREDIT": [10000.0, 20000.0],
        "AMT_INCOME_TOTAL": [50000.0, 40000.0],
        "AMT_ANNUITY": [1000.0, 2000.0],
        "DAYS_EMPLOYED": [-1000.0, -2000.0],
        "DAYS_BIRTH": [-10000.0, -20000.0],
    })
    out = add_business_features(df)
    assert "CREDIT_INCOME_RATIO" in out.columns
    assert out["CREDIT_INCOME_RATIO"].iloc[0] == pytest.approx(0.2)
    assert "ANNUITY_INCOME_RATIO" in out.columns
    assert "CREDIT_TERM" in out.columns
    assert "DAYS_EMPLOYED_RATIO" in out.columns


def test_business_features_safe_division():
    """Une division par zero doit donner NaN, pas une erreur."""
    df = pd.DataFrame({
        "AMT_CREDIT": [10000.0],
        "AMT_INCOME_TOTAL": [0.0],  # revenu nul
    })
    out = add_business_features(df)
    assert pd.isna(out["CREDIT_INCOME_RATIO"].iloc[0])


def test_business_features_skipped_if_missing_columns():
    """Si les colonnes sources manquent, aucun ratio n'est cree (pas d'erreur)."""
    df = pd.DataFrame({"AUTRE": [1, 2, 3]})
    out = add_business_features(df)
    assert "CREDIT_INCOME_RATIO" not in out.columns


# --------------------------------------------------------------------------- #
# fill_structural_nans
# --------------------------------------------------------------------------- #
def test_structural_nans_filled_with_zero():
    """Les NaN des colonnes satellites (prefixees) sont remplaces par 0."""
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2],
        "BUREAU_AMT_mean": [100.0, np.nan],   # structurel -> 0
        "AMT_INCOME_TOTAL": [50000.0, np.nan], # natif -> reste NaN
    })
    out = fill_structural_nans(df)
    assert out["BUREAU_AMT_mean"].iloc[1] == 0.0
    assert pd.isna(out["AMT_INCOME_TOTAL"].iloc[1])  # natif non touche


# --------------------------------------------------------------------------- #
# split_feature_types
# --------------------------------------------------------------------------- #
def test_split_feature_types():
    """Les colonnes doivent etre rangees en numeric / ordinal / nominal."""
    df = pd.DataFrame({
        "SK_ID_CURR": [1, 2],
        "TARGET": [0, 1],
        "age": [30, 40],                       # numeric
        "education": ["primaire", "superieur"], # ordinal (declare)
        "type_revenu": ["salarie", "retraite"], # nominal
    })
    types = split_feature_types(df, ordinal_cols=["education"])
    assert "age" in types["numeric"]
    assert "education" in types["ordinal"]
    assert "type_revenu" in types["nominal"]
    # id et target exclus
    assert "SK_ID_CURR" not in types["numeric"]
    assert "TARGET" not in types["numeric"]


# --------------------------------------------------------------------------- #
# build_preprocessor (test d'integration : fit + transform)
# --------------------------------------------------------------------------- #
def test_preprocessor_fit_transform():
    """Le pipeline doit s'entrainer et transformer sans erreur, sortie numerique."""
    df = pd.DataFrame({
        "age": [30, 40, 50, np.nan],
        "education": ["primaire", "superieur", "primaire", "superieur"],
        "type_revenu": ["salarie", "retraite", "salarie", "retraite"],
    })
    types = split_feature_types(df, ordinal_cols=["education"])
    pre = build_preprocessor(
        types,
        ordinal_categories=[["primaire", "superieur"]],
    )
    X = pre.fit_transform(df)
    # Sortie entierement numerique (rien ne doit rester en texte)
    assert X.dtype.kind in "fi"
    # Pas de NaN en sortie (imputation faite)
    assert not np.isnan(X).any()
    # Autant de lignes qu'en entree
    assert X.shape[0] == 4
