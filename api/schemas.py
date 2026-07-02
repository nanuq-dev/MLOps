"""Schemas de donnees pour l'API (validation avec Pydantic).

Pydantic valide automatiquement les donnees entrantes : types, plages, champs
obligatoires. Une requete malformee est rejetee avec un message clair AVANT
d'atteindre le modele, ce qui protege l'API (point de vigilance du sujet :
gerer les donnees manquantes, hors plage, ou de mauvais type).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClientFeatures(BaseModel):
    """Donnees d'entree d'un client pour la prediction.

    On expose un sous-ensemble representatif des features les plus importantes
    (identifiees par SHAP). Les autres features prendront une valeur par defaut
    cote serveur si absentes. On valide les plages plausibles pour rejeter les
    valeurs aberrantes (ex. age negatif).

    Note : les montants et jours suivent les conventions du dataset Home Credit
    (DAYS_* sont negatifs car comptes a rebours depuis la demande).
    """

    # Sources externes de solvabilite (0 a 1), tres predictives
    ext_source_1: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Score externe 1 (entre 0 et 1)",
    )
    ext_source_2: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Score externe 2 (entre 0 et 1)",
    )
    ext_source_3: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Score externe 3 (entre 0 et 1)",
    )

    # Montants (positifs)
    amt_credit: float = Field(
        ..., gt=0, description="Montant du credit demande",
    )
    amt_income_total: float = Field(
        ..., gt=0, description="Revenu total annuel",
    )
    amt_annuity: float = Field(
        ..., gt=0, description="Annuite du credit",
    )

    # Age et emploi (en jours negatifs, convention Home Credit)
    days_birth: int = Field(
        ..., lt=0, description="Age en jours (negatif, ex. -12000)",
    )
    days_employed: int = Field(
        default=0, description="Anciennete emploi en jours (negatif)",
    )

    # Informations personnelles
    cnt_children: int = Field(
        default=0, ge=0, description="Nombre d'enfants",
    )
    cnt_fam_members: float = Field(
        default=1.0, gt=0, description="Nombre de membres du foyer",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "ext_source_1": 0.5,
                "ext_source_2": 0.6,
                "ext_source_3": 0.4,
                "amt_credit": 500000.0,
                "amt_income_total": 150000.0,
                "amt_annuity": 25000.0,
                "days_birth": -12000,
                "days_employed": -2000,
                "cnt_children": 0,
                "cnt_fam_members": 2.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Reponse de l'API : probabilite de defaut et decision metier."""

    probability: float = Field(
        ..., description="Probabilite de defaut (entre 0 et 1)",
    )
    decision: int = Field(
        ..., description="Decision : 1 = credit refuse, 0 = credit accorde",
    )
    decision_label: str = Field(
        ..., description="Libelle lisible de la decision",
    )
    threshold: float = Field(
        ..., description="Seuil metier applique",
    )


class HealthResponse(BaseModel):
    """Reponse du point de sante de l'API."""

    status: str
    model_loaded: bool
