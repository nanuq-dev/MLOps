"""Tests de project_6.data sur des mini-tables factices.

On ne teste PAS sur les 2.5 Go reels (trop lent, pas en CI). On fabrique
de petites tables qui reproduisent la STRUCTURE Home Credit (memes cles,
relation one-to-many) et on verifie que la logique d'agregation et de
jointure se comporte comme prevu.
"""

import pandas as pd
import pytest

from project_6.data import (
    aggregate_by_key,
    build_bureau_features,
    load_credit_data,
)


# --------------------------------------------------------------------------- #
# Fixtures : mini-dataset Home Credit factice
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_raw(tmp_path):
    """Cree un repertoire raw/ minuscule mimant la structure Home Credit.

    2 clients (100, 200). Le client 100 a 2 credits bureau et 2 demandes
    precedentes ; le client 200 en a 1 de chaque. Cela permet de verifier
    l'agregation one-to-many.
    """
    raw = tmp_path / "raw"
    raw.mkdir()

    # application_train : 1 ligne par client + cible
    pd.DataFrame(
        {
            "SK_ID_CURR": [100, 200],
            "TARGET": [0, 1],
            "AMT_CREDIT": [50000.0, 30000.0],
        }
    ).to_csv(raw / "application_train.csv", index=False)

    # application_test : meme structure, sans TARGET
    pd.DataFrame(
        {"SK_ID_CURR": [300], "AMT_CREDIT": [20000.0]}
    ).to_csv(raw / "application_test.csv", index=False)

    # bureau : client 100 a 2 credits (bureau 1 et 2), client 200 en a 1 (bureau 3)
    pd.DataFrame(
        {
            "SK_ID_CURR": [100, 100, 200],
            "SK_ID_BUREAU": [1, 2, 3],
            "AMT_CREDIT_SUM": [1000.0, 3000.0, 500.0],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
        }
    ).to_csv(raw / "bureau.csv", index=False)

    # bureau_balance : solde mensuel, relie par SK_ID_BUREAU uniquement
    pd.DataFrame(
        {
            "SK_ID_BUREAU": [1, 1, 2, 3],
            "MONTHS_BALANCE": [-1, -2, -1, -1],
            "STATUS": ["0", "1", "0", "C"],
        }
    ).to_csv(raw / "bureau_balance.csv", index=False)

    # previous_application
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 11, 12],
            "SK_ID_CURR": [100, 100, 200],
            "AMT_APPLICATION": [2000.0, 4000.0, 1000.0],
        }
    ).to_csv(raw / "previous_application.csv", index=False)

    # POS_CASH_balance
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 11, 12],
            "SK_ID_CURR": [100, 100, 200],
            "CNT_INSTALMENT": [12.0, 24.0, 6.0],
        }
    ).to_csv(raw / "POS_CASH_balance.csv", index=False)

    # installments_payments
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 11, 12],
            "SK_ID_CURR": [100, 100, 200],
            "AMT_PAYMENT": [200.0, 400.0, 100.0],
        }
    ).to_csv(raw / "installments_payments.csv", index=False)

    # credit_card_balance
    pd.DataFrame(
        {
            "SK_ID_PREV": [10, 12],
            "SK_ID_CURR": [100, 200],
            "AMT_BALANCE": [800.0, 300.0],
        }
    ).to_csv(raw / "credit_card_balance.csv", index=False)

    return raw


# --------------------------------------------------------------------------- #
# Tests de la brique generique
# --------------------------------------------------------------------------- #
def test_aggregate_by_key_one_row_per_key():
    """L'agregation doit produire exactement une ligne par cle."""
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "VAL": [10.0, 20.0, 5.0],
        }
    )
    out = aggregate_by_key(df, key="SK_ID_CURR", prefix="T")
    assert len(out) == 2  # deux cles distinctes
    assert out.index.tolist() == [1, 2]


def test_aggregate_by_key_computes_stats():
    """Les statistiques mean/sum/max/min doivent etre correctes."""
    df = pd.DataFrame({"SK_ID_CURR": [1, 1], "VAL": [10.0, 20.0]})
    out = aggregate_by_key(df, key="SK_ID_CURR", prefix="T")
    assert out.loc[1, "T_VAL_mean"] == 15.0
    assert out.loc[1, "T_VAL_sum"] == 30.0
    assert out.loc[1, "T_VAL_max"] == 20.0
    assert out.loc[1, "T_VAL_min"] == 10.0


def test_aggregate_by_key_count():
    """La colonne COUNT doit refleter le nombre de lignes par cle."""
    df = pd.DataFrame({"SK_ID_CURR": [1, 1, 1, 2], "VAL": [1.0, 2.0, 3.0, 4.0]})
    out = aggregate_by_key(df, key="SK_ID_CURR", prefix="T")
    assert out.loc[1, "T_COUNT"] == 3
    assert out.loc[2, "T_COUNT"] == 1


def test_aggregate_drops_other_id_columns():
    """Les autres cles SK_ID ne doivent pas etre agregees comme des features."""
    df = pd.DataFrame(
        {"SK_ID_CURR": [1, 1], "SK_ID_PREV": [99, 98], "VAL": [10.0, 20.0]}
    )
    out = aggregate_by_key(df, key="SK_ID_CURR", prefix="T")
    assert not any("SK_ID_PREV" in c for c in out.columns)


# --------------------------------------------------------------------------- #
# Tests de la chaine bureau (cas le plus complexe : double agregation)
# --------------------------------------------------------------------------- #
def test_build_bureau_features_one_row_per_client(fake_raw):
    out = build_bureau_features(fake_raw)
    # 2 clients presents dans bureau
    assert set(out.index) == {100, 200}


def test_build_bureau_features_count(fake_raw):
    """Le client 100 a 2 credits bureau, le client 200 en a 1."""
    out = build_bureau_features(fake_raw)
    assert out.loc[100, "BUREAU_COUNT"] == 2
    assert out.loc[200, "BUREAU_COUNT"] == 1


# --------------------------------------------------------------------------- #
# Tests de bout en bout
# --------------------------------------------------------------------------- #
def test_load_credit_data_train_shape(fake_raw):
    """Le resultat final a une ligne par client et conserve la cible."""
    df = load_credit_data(fake_raw, train=True)
    assert len(df) == 2  # 2 clients dans application_train
    assert "TARGET" in df.columns
    # Pas de duplication de lignes apres les jointures
    assert df["SK_ID_CURR"].is_unique


def test_load_credit_data_test_no_target(fake_raw):
    """application_test n'a pas de TARGET."""
    df = load_credit_data(fake_raw, train=False)
    assert "TARGET" not in df.columns
    assert len(df) == 1


def test_load_credit_data_left_join_preserves_clients(fake_raw):
    """Un client sans historique satellite doit rester present (left join)."""
    df = load_credit_data(fake_raw, train=True)
    # Les deux clients de application doivent etre la, meme si NaN ailleurs
    assert set(df["SK_ID_CURR"]) == {100, 200}
