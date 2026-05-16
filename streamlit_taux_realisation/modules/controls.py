from __future__ import annotations

import pandas as pd

from modules.import_data import REQUIRED_COLUMNS


def run_quality_controls(df: pd.DataFrame) -> list[dict[str, str]]:
    """Produit des controles simples affichables dans l'application."""
    controls = []
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    controls.append(
        {
            "controle": "Colonnes obligatoires",
            "statut": "OK" if not missing else "Erreur",
            "detail": "Toutes les colonnes sont presentes" if not missing else ", ".join(missing),
        }
    )

    duplicates = int(df.duplicated().sum())
    controls.append(
        {
            "controle": "Doublons exacts",
            "statut": "OK" if duplicates == 0 else "Attention",
            "detail": f"{duplicates} ligne(s) dupliquee(s)",
        }
    )

    zero_forecast = int((df.get("prevision", pd.Series(dtype=float)) == 0).sum())
    controls.append(
        {
            "controle": "Previsions a zero",
            "statut": "OK" if zero_forecast == 0 else "Attention",
            "detail": f"{zero_forecast} ligne(s) avec prevision a zero",
        }
    )
    return controls
