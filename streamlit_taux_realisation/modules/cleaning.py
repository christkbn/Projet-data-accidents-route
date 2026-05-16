from __future__ import annotations

import pandas as pd


TEXT_COLUMNS = ["mois", "semaine", "constructeur", "modele", "type_produit"]
DATE_COLUMNS = ["date_debut", "date_fin"]
NUMERIC_COLUMNS = ["annee", "prevision", "ventes"]


def clean_sales_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Nettoie les donnees importees et retourne un rapport de qualite."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    for column in TEXT_COLUMNS:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    for column in DATE_COLUMNS:
        cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")

    for column in NUMERIC_COLUMNS:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .str.replace(",", ".", regex=False)
            .str.replace(" ", "", regex=False)
        )
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["annee"] = cleaned["annee"].astype("Int64")
    cleaned["prevision"] = cleaned["prevision"].fillna(0)
    cleaned["ventes"] = cleaned["ventes"].fillna(0)

    required_for_analysis = [
        "annee",
        "mois",
        "semaine",
        "constructeur",
        "modele",
        "type_produit",
    ]
    invalid_mask = cleaned[required_for_analysis].isna().any(axis=1)
    invalid_rows = cleaned.loc[invalid_mask].copy()
    cleaned = cleaned.loc[~invalid_mask].copy()

    negative_mask = (cleaned["prevision"] < 0) | (cleaned["ventes"] < 0)
    negative_rows = cleaned.loc[negative_mask].copy()
    cleaned = cleaned.loc[~negative_mask].copy()

    cleaned["date_debut"] = cleaned["date_debut"].dt.date
    cleaned["date_fin"] = cleaned["date_fin"].dt.date

    report = {
        "lignes_initiales": initial_rows,
        "lignes_nettoyees": len(cleaned),
        "lignes_inexploitables": len(invalid_rows),
        "lignes_valeurs_negatives": len(negative_rows),
        "invalid_rows": invalid_rows,
        "negative_rows": negative_rows,
    }
    return cleaned.reset_index(drop=True), report
