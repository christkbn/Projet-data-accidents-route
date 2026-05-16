from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from modules.calculations import (
    add_diagnostics,
    aggregate_monthly,
    aggregate_weekly,
    build_alerts,
    calculate_global_kpis,
    filter_dataframe,
    top_under_over,
)
from modules.cleaning import clean_sales_data
from modules.controls import run_quality_controls
from modules.export import build_excel_summary, dataframe_to_csv_bytes
from modules.import_data import (
    REQUIRED_COLUMNS,
    apply_calendar_mapping,
    find_latest_file,
    missing_required_columns,
    read_data_file,
    save_uploaded_file,
)
from modules.visuals import contribution_gap, gap_by_constructor, rate_by_constructor, weekly_evolution


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

st.set_page_config(page_title="Pilotage taux de realisation", page_icon="📊", layout="wide")


def format_number(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}".replace(",", " ")


def format_rate(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.1f}%"


def render_kpis(df: pd.DataFrame) -> None:
    kpis = calculate_global_kpis(df)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total prevision", format_number(kpis["total_prevision"]))
    col2.metric("Total ventes", format_number(kpis["total_ventes"]))
    col3.metric("Taux global", format_rate(kpis["taux_realisation"]))
    col4.metric("Ecart volume", format_number(kpis["ecart_volume"]))
    col5.metric("Modeles en alerte", format_number(kpis["modeles_alerte"]))


@st.cache_data(show_spinner=False)
def prepare_dataset(source_path: str, calendar_path: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    raw = read_data_file(source_path)
    calendar = read_data_file(calendar_path) if calendar_path else None
    mapped = apply_calendar_mapping(raw, calendar)
    missing = missing_required_columns(mapped)
    if missing:
        raise ValueError(f"Colonnes obligatoires manquantes: {', '.join(missing)}")

    cleaned, report = clean_sales_data(mapped[REQUIRED_COLUMNS])
    weekly = aggregate_weekly(cleaned)
    monthly = aggregate_monthly(weekly)
    return cleaned, weekly, monthly, report


def load_from_upload(uploaded_file, calendar_file=None):
    source = save_uploaded_file(uploaded_file, RAW_DIR)
    calendar_path = None
    if calendar_file is not None:
        calendar_path = save_uploaded_file(calendar_file, BASE_DIR / "data" / "parametres")
    st.session_state["source_path"] = str(source)
    st.session_state["calendar_path"] = str(calendar_path) if calendar_path else None


def sidebar_filters(weekly: pd.DataFrame) -> dict[str, list[str]]:
    st.sidebar.header("Filtres")
    filter_columns = {
        "semaine": "Semaine",
        "mois": "Mois",
        "constructeur": "Constructeur",
        "modele": "Modele",
        "type_produit": "Type produit",
        "statut": "Statut",
        "priorite": "Priorite",
    }
    filters: dict[str, list[str]] = {}
    for column, label in filter_columns.items():
        values = sorted(weekly[column].dropna().astype(str).unique().tolist())
        filters[column] = st.sidebar.multiselect(label, values)
    return filters


st.title("Pilotage du taux de realisation")
st.caption("Previsions vs ventes reelles, automatise de la semaine au mois.")

latest_file = find_latest_file(RAW_DIR)
if "source_path" not in st.session_state and latest_file is not None:
    st.session_state["source_path"] = str(latest_file)
    st.session_state["calendar_path"] = None

tab_import, tab_weekly, tab_monthly, tab_diag, tab_export = st.tabs(
    ["Import & controle", "Vue hebdomadaire", "Vue mensuelle", "Diagnostic", "Export"]
)

with tab_import:
    st.subheader("Import des donnees")
    uploaded = st.file_uploader("Importer un fichier de donnees CSV ou Excel", type=["csv", "xlsx", "xls"])
    calendar_uploaded = st.file_uploader(
        "Table calendrier optionnelle", type=["csv", "xlsx", "xls"], help="Colonnes attendues: semaine, mois_affectation, annee, date_debut, date_fin"
    )
    if uploaded is not None:
        load_from_upload(uploaded, calendar_uploaded)
        st.success("Fichier importe. Les calculs sont recalcules automatiquement.")

    if latest_file is not None:
        st.info(f"Dernier fichier detecte dans data/raw : {latest_file.name}")
    else:
        st.warning("Aucun fichier detecte. Importez un CSV ou Excel pour demarrer.")

if "source_path" not in st.session_state:
    st.stop()

try:
    cleaned_df, weekly_df, monthly_df, cleaning_report = prepare_dataset(
        st.session_state["source_path"], st.session_state.get("calendar_path")
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()

weekly_df.to_csv(PROCESSED_DIR / "donnees_hebdomadaires_calculees.csv", index=False, sep=";")
monthly_df.to_csv(PROCESSED_DIR / "donnees_mensuelles_calculees.csv", index=False, sep=";")

filters = sidebar_filters(weekly_df)
weekly_filtered = filter_dataframe(weekly_df, filters)
monthly_filter_map = {key: value for key, value in filters.items() if key in monthly_df.columns}
monthly_filtered = filter_dataframe(monthly_df, monthly_filter_map)
alerts_df = add_diagnostics(build_alerts(weekly_filtered))

with tab_import:
    st.subheader("Controle qualite")
    control_df = pd.DataFrame(run_quality_controls(cleaned_df))
    st.dataframe(control_df, use_container_width=True, hide_index=True)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Lignes importees", cleaning_report["lignes_initiales"])
    col_b.metric("Lignes conservees", cleaning_report["lignes_nettoyees"])
    col_c.metric("Lignes signalees", cleaning_report["lignes_inexploitables"] + cleaning_report["lignes_valeurs_negatives"])

    st.subheader("Apercu des donnees nettoyees")
    st.dataframe(cleaned_df.head(50), use_container_width=True, hide_index=True)

    if cleaning_report["lignes_inexploitables"] > 0:
        with st.expander("Lignes inexploitables"):
            st.dataframe(cleaning_report["invalid_rows"], use_container_width=True)

    if cleaning_report["lignes_valeurs_negatives"] > 0:
        with st.expander("Lignes avec valeurs negatives"):
            st.dataframe(cleaning_report["negative_rows"], use_container_width=True)

with tab_weekly:
    st.subheader("Vue hebdomadaire")
    render_kpis(weekly_filtered)
    left, right = st.columns(2)
    left.plotly_chart(rate_by_constructor(weekly_filtered, "Taux de realisation par constructeur"), use_container_width=True)
    right.plotly_chart(gap_by_constructor(weekly_filtered, "Ecarts volumes par constructeur"), use_container_width=True)

    under, over = top_under_over(weekly_filtered)
    col_under, col_over = st.columns(2)
    col_under.subheader("Top sous-realisations")
    col_under.dataframe(
        under[["semaine", "constructeur", "modele", "type_produit", "prevision", "ventes", "ecart_volume", "taux_realisation", "priorite"]],
        use_container_width=True,
        hide_index=True,
    )
    col_over.subheader("Top sur-realisations")
    col_over.dataframe(
        over[["semaine", "constructeur", "modele", "type_produit", "prevision", "ventes", "ecart_volume", "taux_realisation", "priorite"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Detail par modele")
    st.dataframe(weekly_filtered, use_container_width=True, hide_index=True)

with tab_monthly:
    st.subheader("Vue mensuelle")
    render_kpis(monthly_filtered)
    left, right = st.columns(2)
    left.plotly_chart(rate_by_constructor(monthly_filtered, "Taux mensuel par constructeur"), use_container_width=True)
    right.plotly_chart(gap_by_constructor(monthly_filtered, "Ecarts mensuels par constructeur"), use_container_width=True)
    st.plotly_chart(weekly_evolution(weekly_filtered), use_container_width=True)
    st.plotly_chart(contribution_gap(monthly_filtered, "Modeles qui contribuent le plus aux ecarts mensuels"), use_container_width=True)
    st.dataframe(monthly_filtered, use_container_width=True, hide_index=True)

with tab_diag:
    st.subheader("Diagnostic automatique")
    if alerts_df.empty:
        st.success("Aucune alerte significative sur le perimetre filtre.")
    else:
        st.dataframe(alerts_df, use_container_width=True, hide_index=True)
        st.subheader("Phrases de diagnostic")
        for diagnostic in alerts_df["diagnostic"].head(20):
            st.write(f"- {diagnostic}")

with tab_export:
    st.subheader("Exports")
    st.download_button(
        "Telecharger les donnees hebdomadaires filtrees en CSV",
        data=dataframe_to_csv_bytes(weekly_filtered),
        file_name="analyse_hebdomadaire_filtree.csv",
        mime="text/csv",
    )
    excel_bytes = build_excel_summary(cleaned_df, weekly_filtered, monthly_filtered, alerts_df)
    st.download_button(
        "Telecharger la synthese Excel",
        data=excel_bytes,
        file_name="synthese_taux_realisation.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Fichiers generes")
    st.write(f"Donnees hebdomadaires calculees : `{PROCESSED_DIR / 'donnees_hebdomadaires_calculees.csv'}`")
    st.write(f"Donnees mensuelles calculees : `{PROCESSED_DIR / 'donnees_mensuelles_calculees.csv'}`")
