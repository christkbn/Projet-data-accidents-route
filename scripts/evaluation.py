"""Fonctions d'évaluation des modèles de classification."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def calculer_metriques(y_true, y_pred) -> dict[str, float]:
    """Calcule les métriques principales du projet."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def tableau_metriques(resultats: list[dict[str, object]]) -> pd.DataFrame:
    """Transforme une liste de résultats en tableau trié par F1-score macro."""
    return pd.DataFrame(resultats).sort_values("f1_macro", ascending=False).reset_index(drop=True)
