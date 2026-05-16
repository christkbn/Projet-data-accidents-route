from __future__ import annotations

from io import BytesIO

import pandas as pd

from modules.calculations import calculate_global_kpis


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")


def build_excel_summary(
    cleaned: pd.DataFrame,
    weekly: pd.DataFrame,
    monthly: pd.DataFrame,
    alerts: pd.DataFrame,
) -> bytes:
    """Cree un classeur Excel multi-feuilles pret pour partage COPIL."""
    output = BytesIO()
    kpis = calculate_global_kpis(weekly)
    summary = pd.DataFrame(
        [
            {"indicateur": "Total prevision", "valeur": kpis["total_prevision"]},
            {"indicateur": "Total ventes", "valeur": kpis["total_ventes"]},
            {"indicateur": "Taux realisation global", "valeur": kpis["taux_realisation"]},
            {"indicateur": "Ecart volume global", "valeur": kpis["ecart_volume"]},
            {"indicateur": "Nombre de modeles en alerte", "valeur": kpis["modeles_alerte"]},
        ]
    )

    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        summary.to_excel(writer, sheet_name="Synthese globale", index=False)
        weekly.to_excel(writer, sheet_name="Analyse hebdomadaire", index=False)
        monthly.to_excel(writer, sheet_name="Analyse mensuelle", index=False)
        alerts.to_excel(writer, sheet_name="Alertes", index=False)
        cleaned.to_excel(writer, sheet_name="Donnees nettoyees", index=False)

        workbook = writer.book
        header_format = workbook.add_format({"bold": True, "bg_color": "#1f4e78", "font_color": "white"})
        for sheet_name, worksheet in writer.sheets.items():
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, 0, 20)
            for col_num, value in enumerate(writer.sheets[sheet_name].table.keys() if False else []):
                worksheet.write(0, col_num, value, header_format)
            worksheet.set_row(0, None, header_format)
            worksheet.set_column(0, 20, 18)

    return output.getvalue()
