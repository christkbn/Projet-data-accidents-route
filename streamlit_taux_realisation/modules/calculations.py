from __future__ import annotations

import numpy as np
import pandas as pd


GROUP_WEEKLY = ["annee", "mois", "semaine", "constructeur", "modele", "type_produit"]
GROUP_MONTHLY = ["annee", "mois", "constructeur", "modele", "type_produit"]


def add_realisation_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ecart, taux, statut et priorite."""
    result = df.copy()
    result["ecart_volume"] = result["ventes"] - result["prevision"]
    result["taux_realisation"] = np.where(
        result["prevision"] > 0,
        result["ventes"] / result["prevision"] * 100,
        np.nan,
    )

    result["statut"] = np.select(
        [
            result["taux_realisation"].between(90, 110, inclusive="both"),
            result["taux_realisation"] < 90,
            result["taux_realisation"] > 110,
        ],
        ["Conforme", "Sous-realisation", "Sur-realisation"],
        default="Non calculable",
    )

    abs_gap = result["ecart_volume"].abs()
    high = ((result["taux_realisation"] < 80) | (result["taux_realisation"] > 120)) & (abs_gap >= 300)
    medium = (result["statut"].isin(["Sous-realisation", "Sur-realisation"])) & (abs_gap >= 100)
    result["priorite"] = np.select([high, medium], ["Haute", "Moyenne"], default="Faible")
    return result


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    weekly = (
        df.groupby(GROUP_WEEKLY, dropna=False, as_index=False)
        .agg(
            date_debut=("date_debut", "min"),
            date_fin=("date_fin", "max"),
            prevision=("prevision", "sum"),
            ventes=("ventes", "sum"),
        )
    )
    return add_realisation_metrics(weekly)


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        df.groupby(GROUP_MONTHLY, dropna=False, as_index=False)
        .agg(
            prevision=("prevision", "sum"),
            ventes=("ventes", "sum"),
            nb_semaines=("semaine", "nunique"),
        )
    )
    return add_realisation_metrics(monthly)


def calculate_global_kpis(df: pd.DataFrame) -> dict[str, float]:
    total_prevision = float(df["prevision"].sum())
    total_ventes = float(df["ventes"].sum())
    ecart = total_ventes - total_prevision
    taux = (total_ventes / total_prevision * 100) if total_prevision else np.nan
    alertes = int((df["priorite"].isin(["Haute", "Moyenne"])).sum())
    return {
        "total_prevision": total_prevision,
        "total_ventes": total_ventes,
        "ecart_volume": ecart,
        "taux_realisation": taux,
        "modeles_alerte": alertes,
    }


def filter_dataframe(df: pd.DataFrame, filters: dict[str, list[str]]) -> pd.DataFrame:
    filtered = df.copy()
    for column, values in filters.items():
        if values and column in filtered.columns:
            filtered = filtered[filtered[column].astype(str).isin(values)]
    return filtered


def build_alerts(df: pd.DataFrame) -> pd.DataFrame:
    alerts = df[df["statut"].isin(["Sous-realisation", "Sur-realisation"])].copy()
    priority_order = {"Haute": 0, "Moyenne": 1, "Faible": 2}
    alerts["ordre_priorite"] = alerts["priorite"].map(priority_order).fillna(9)
    alerts["impact_abs"] = alerts["ecart_volume"].abs()
    alerts = alerts.sort_values(["ordre_priorite", "impact_abs"], ascending=[True, False])
    return alerts.drop(columns=["ordre_priorite", "impact_abs"]).reset_index(drop=True)


def add_diagnostics(alerts: pd.DataFrame) -> pd.DataFrame:
    result = alerts.copy()
    diagnostics = []
    for row in result.itertuples(index=False):
        direction = "sous-realisation" if row.ecart_volume < 0 else "sur-realisation"
        taux = "non calculable" if pd.isna(row.taux_realisation) else f"{row.taux_realisation:.1f}%"
        diagnostics.append(
            f"{row.constructeur} presente une {direction} significative sur {row.modele} "
            f"avec un taux de {taux} et un ecart de {row.ecart_volume:,.0f} unites. "
            "Ce modele doit etre priorise dans l'analyse prix, stock ou animation commerciale."
        )
    result["diagnostic"] = diagnostics
    return result


def top_under_over(df: pd.DataFrame, limit: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    under = df[df["ecart_volume"] < 0].nsmallest(limit, "ecart_volume")
    over = df[df["ecart_volume"] > 0].nlargest(limit, "ecart_volume")
    return under, over
