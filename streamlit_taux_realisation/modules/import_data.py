from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd


REQUIRED_COLUMNS = [
    "annee",
    "mois",
    "semaine",
    "date_debut",
    "date_fin",
    "constructeur",
    "modele",
    "type_produit",
    "prevision",
    "ventes",
]

CALENDAR_COLUMNS = ["semaine", "mois_affectation", "annee", "date_debut", "date_fin"]


def normalize_column_name(column: str) -> str:
    """Standardise les noms de colonnes pour rendre l'import plus tolerant."""
    return (
        str(column)
        .lstrip("\ufeff")
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
        .replace("à", "a")
        .replace("ù", "u")
        .replace("ç", "c")
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_column_name(col) for col in df.columns]
    return df


def read_data_file(file: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Lit un fichier CSV ou Excel en detectant les cas usuels."""
    name = filename or getattr(file, "name", "") or str(file)
    suffix = Path(name).suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return normalize_columns(pd.read_excel(file))

    if suffix == ".csv" or not suffix:
        try:
            return normalize_columns(pd.read_csv(file, sep=None, engine="python"))
        except UnicodeDecodeError:
            return normalize_columns(pd.read_csv(file, sep=None, engine="python", encoding="latin-1"))

    raise ValueError("Format non supporte. Importez un fichier CSV, XLSX ou XLS.")


def find_latest_file(raw_dir: str | Path) -> Path | None:
    """Retourne le dernier fichier de donnees depose dans data/raw."""
    raw_path = Path(raw_dir)
    candidates = []
    for pattern in ("*.csv", "*.xlsx", "*.xls"):
        candidates.extend(raw_path.glob(pattern))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def save_uploaded_file(uploaded_file: BinaryIO, destination_dir: str | Path) -> Path:
    """Sauvegarde une piece importee dans le dossier raw pour historiser le depot."""
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    safe_name = Path(getattr(uploaded_file, "name", "import.csv")).name
    target = destination / safe_name
    target.write_bytes(uploaded_file.getvalue())
    return target


def missing_required_columns(df: pd.DataFrame, required_columns: list[str] | None = None) -> list[str]:
    required = required_columns or REQUIRED_COLUMNS
    return [column for column in required if column not in df.columns]


def apply_calendar_mapping(df: pd.DataFrame, calendar_df: pd.DataFrame | None) -> pd.DataFrame:
    """Applique une table calendrier optionnelle pour rattacher les semaines au mois."""
    if calendar_df is None or calendar_df.empty:
        return df

    calendar = normalize_columns(calendar_df)
    missing = [col for col in CALENDAR_COLUMNS if col not in calendar.columns]
    if missing:
        raise ValueError(f"Table calendrier incomplete. Colonnes manquantes: {', '.join(missing)}")

    base = df.copy()
    calendar = calendar[CALENDAR_COLUMNS].drop_duplicates(subset=["annee", "semaine"])
    calendar = calendar.rename(
        columns={
            "mois_affectation": "mois_calendrier",
            "date_debut": "date_debut_calendrier",
            "date_fin": "date_fin_calendrier",
        }
    )
    merged = base.merge(calendar, on=["annee", "semaine"], how="left")

    merged["mois"] = merged["mois_calendrier"].combine_first(merged["mois"])
    merged["date_debut"] = merged["date_debut_calendrier"].combine_first(merged["date_debut"])
    merged["date_fin"] = merged["date_fin_calendrier"].combine_first(merged["date_fin"])
    return merged.drop(columns=["mois_calendrier", "date_debut_calendrier", "date_fin_calendrier"])
