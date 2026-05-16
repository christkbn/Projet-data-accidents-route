from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


STATUS_COLORS = {
    "Conforme": "#2e7d32",
    "Sous-realisation": "#c62828",
    "Sur-realisation": "#ef6c00",
    "Non calculable": "#6b7280",
}

PRIORITY_COLORS = {"Haute": "#c62828", "Moyenne": "#ef6c00", "Faible": "#2e7d32"}


def _empty_chart(message: str = "Aucune donnee a afficher") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5)
    fig.update_layout(height=360, template="plotly_white")
    return fig


def rate_by_constructor(df: pd.DataFrame, title: str) -> go.Figure:
    if df.empty:
        return _empty_chart()
    grouped = df.groupby("constructeur", as_index=False).agg(prevision=("prevision", "sum"), ventes=("ventes", "sum"))
    grouped["taux_realisation"] = grouped["ventes"] / grouped["prevision"].replace({0: pd.NA}) * 100
    fig = px.bar(
        grouped.sort_values("taux_realisation"),
        x="constructeur",
        y="taux_realisation",
        title=title,
        text="taux_realisation",
        color="taux_realisation",
        color_continuous_scale=["#c62828", "#ef6c00", "#2e7d32"],
    )
    fig.add_hrect(y0=90, y1=110, fillcolor="#2e7d32", opacity=0.12, line_width=0)
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(template="plotly_white", yaxis_title="Taux de realisation (%)", xaxis_title="")
    return fig


def gap_by_constructor(df: pd.DataFrame, title: str) -> go.Figure:
    if df.empty:
        return _empty_chart()
    grouped = df.groupby("constructeur", as_index=False).agg(ecart_volume=("ecart_volume", "sum"))
    grouped["sens"] = grouped["ecart_volume"].apply(lambda value: "Positif" if value >= 0 else "Negatif")
    fig = px.bar(
        grouped.sort_values("ecart_volume"),
        x="constructeur",
        y="ecart_volume",
        title=title,
        text="ecart_volume",
        color="sens",
        color_discrete_map={"Positif": "#ef6c00", "Negatif": "#c62828"},
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", yaxis_title="Ecart volume", xaxis_title="", showlegend=False)
    return fig


def weekly_evolution(df: pd.DataFrame) -> go.Figure:
    if df.empty or "semaine" not in df.columns:
        return _empty_chart()
    grouped = df.groupby("semaine", as_index=False).agg(prevision=("prevision", "sum"), ventes=("ventes", "sum"))
    grouped["taux_realisation"] = grouped["ventes"] / grouped["prevision"].replace({0: pd.NA}) * 100
    fig = px.line(grouped, x="semaine", y="taux_realisation", markers=True, title="Evolution semaine par semaine")
    fig.add_hrect(y0=90, y1=110, fillcolor="#2e7d32", opacity=0.12, line_width=0)
    fig.update_layout(template="plotly_white", yaxis_title="Taux de realisation (%)", xaxis_title="Semaine")
    return fig


def contribution_gap(df: pd.DataFrame, title: str, limit: int = 15) -> go.Figure:
    if df.empty:
        return _empty_chart()
    data = df.copy()
    data["impact_abs"] = data["ecart_volume"].abs()
    data = data.nlargest(limit, "impact_abs").sort_values("ecart_volume")
    fig = px.bar(
        data,
        x="ecart_volume",
        y="modele",
        orientation="h",
        title=title,
        color="statut",
        color_discrete_map=STATUS_COLORS,
        hover_data=["constructeur", "type_produit", "prevision", "ventes", "taux_realisation"],
    )
    fig.update_layout(template="plotly_white", xaxis_title="Ecart volume", yaxis_title="")
    return fig
