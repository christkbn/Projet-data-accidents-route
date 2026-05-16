"""Préparation des données BAAC 2021 au niveau accident.

Le script produit trois fichiers dans ``donnees/propres`` :

- ``accidents_propres.csv`` : base finale avec une ligne par accident ;
- ``table_anomalies.csv`` : anomalies et contrôles qualité documentés ;
- ``dictionnaire_donnees.csv`` : dictionnaire synthétique de la base finale.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DONNEES_BRUTES = ROOT_DIR / "donnees" / "brutes"
DONNEES_PROPRES = ROOT_DIR / "donnees" / "propres"

SPECIAL_CODES = {"-1", "0", ".", ""}
REFERENCE_YEAR = 2021


def normalize_vehicle_id(value: object) -> str | None:
    """Normalize BAAC vehicle identifiers by keeping only digits."""
    if pd.isna(value):
        return None
    normalized = re.sub(r"\D+", "", str(value))
    return normalized or None


def to_numeric(series: pd.Series) -> pd.Series:
    """Convert a string series to numeric values, accepting comma decimals."""
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def add_anomaly(
    rows: list[dict[str, object]],
    table: str,
    anomaly_type: str,
    description: str,
    n_rows: int,
    action: str,
) -> None:
    """Append one anomaly record."""
    rows.append(
        {
            "table": table,
            "anomaly_type": anomaly_type,
            "description": description,
            "n_rows": int(n_rows),
            "action": action,
        }
    )


def read_raw_data() -> dict[str, pd.DataFrame]:
    """Load the four BAAC source files."""
    return {
        "caracteristiques": pd.read_csv(
            DONNEES_BRUTES / "caracteristiques-2021.txt",
            sep="\t",
            dtype=str,
            encoding="utf-8",
        ),
        "lieux": pd.read_excel(DONNEES_BRUTES / "lieux-2021.xls", dtype=str),
        "vehicules": pd.read_csv(
            DONNEES_BRUTES / "vehicules-2021.csv",
            sep=";",
            dtype=str,
            encoding="cp1252",
        ),
        "usagers": pd.read_csv(
            DONNEES_BRUTES / "usagers-2021.csv",
            sep=",",
            dtype=str,
            encoding="utf-8",
        ),
    }


def audit_raw_data(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create a compact quality audit for the raw files."""
    anomalies: list[dict[str, object]] = []

    for name, df in tables.items():
        add_anomaly(
            anomalies,
            name,
            "dimensions",
            f"{df.shape[0]} lignes et {df.shape[1]} colonnes",
            df.shape[0],
            "Information de contrôle.",
        )

        if "Num_Acc" in df.columns:
            missing_key = df["Num_Acc"].isna().sum()
            duplicated_key = df.duplicated("Num_Acc").sum()
            add_anomaly(
                anomalies,
                name,
                "missing_Num_Acc",
                "Nombre de lignes sans Num_Acc.",
                missing_key,
                "À contrôler avant jointure.",
            )
            add_anomaly(
                anomalies,
                name,
                "duplicated_Num_Acc",
                "Nombre de lignes dont le Num_Acc est déjà présent plus haut.",
                duplicated_key,
                "Les tables au niveau accident sont dédupliquées en gardant la première occurrence.",
            )
        else:
            add_anomaly(
                anomalies,
                name,
                "missing_column",
                "La colonne Num_Acc est absente.",
                len(df),
                "La table sera rattachée au niveau accident via id_vehicule si possible.",
            )

        missing_cells = int(df.isna().sum().sum())
        add_anomaly(
            anomalies,
            name,
            "missing_values",
            "Nombre total de cellules vides détectées.",
            missing_cells,
            "Documenté ; traitement variable par variable dans les étapes suivantes.",
        )

        special_cells = int(df.fillna("").astype(str).isin(SPECIAL_CODES).sum().sum())
        add_anomaly(
            anomalies,
            name,
            "special_codes",
            "Nombre de cellules contenant -1, 0, point ou chaîne vide.",
            special_cells,
            "Codes spéciaux documentés sans suppression automatique.",
        )

    return pd.DataFrame(anomalies)


def prepare_characteristics(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare accident-level characteristics."""
    cols = ["Num_Acc", "jour", "mois", "an", "hrmn", "lum", "agg", "int", "atm", "col", "lat", "long"]
    out = df[cols].drop_duplicates("Num_Acc").copy()

    for col in ["jour", "mois", "an", "lum", "agg", "int", "atm", "col"]:
        out[col] = to_numeric(out[col]).astype("Int64")

    out["heure"] = to_numeric(out["hrmn"].str.slice(0, 2)).astype("Int64")
    out["lat"] = to_numeric(out["lat"])
    out["long"] = to_numeric(out["long"])
    out["tranche_horaire"] = pd.cut(
        out["heure"].astype("float"),
        bins=[-0.1, 5, 11, 17, 23],
        labels=["nuit", "matin", "apres_midi", "soir"],
    ).astype("string")
    out["accident_nuit"] = out["heure"].isin([0, 1, 2, 3, 4, 5, 22, 23]).astype("int64")
    out["saison"] = out["mois"].map(
        {
            12: "hiver",
            1: "hiver",
            2: "hiver",
            3: "printemps",
            4: "printemps",
            5: "printemps",
            6: "ete",
            7: "ete",
            8: "ete",
            9: "automne",
            10: "automne",
            11: "automne",
        }
    )

    return out.drop(columns=["hrmn"])


def prepare_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare accident-level location variables."""
    cols = ["Num_Acc", "catr", "circ", "nbv", "prof", "plan", "surf", "infra", "situ", "vma"]
    out = df[cols].drop_duplicates("Num_Acc").copy()
    for col in cols:
        if col != "Num_Acc":
            out[col] = to_numeric(out[col]).astype("Int64")
    return out


def build_target(grav: pd.Series) -> float:
    """Build accident severity from individual user severity."""
    values = set(pd.to_numeric(grav, errors="coerce").dropna().astype(int))
    if 2 in values:
        return 2
    if 3 in values:
        return 1
    if 4 in values:
        return 0
    return np.nan


def aggregate_users(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate users at accident level."""
    users = df.copy()
    users["grav_num"] = to_numeric(users["grav"])
    users["sexe_num"] = to_numeric(users["sexe"])
    users["catu_num"] = to_numeric(users["catu"])
    users["an_nais_num"] = to_numeric(users["an_nais"])
    users["age"] = REFERENCE_YEAR - users["an_nais_num"]
    users.loc[(users["age"] < 0) | (users["age"] > 110), "age"] = np.nan
    users["id_vehicule_norm"] = users["id_vehicule"].map(normalize_vehicle_id)

    grouped = users.groupby("Num_Acc", dropna=False)
    out = grouped.agg(
        nb_usagers=("Num_Acc", "size"),
        age_moyen=("age", "mean"),
        age_min=("age", "min"),
        age_max=("age", "max"),
        part_hommes=("sexe_num", lambda s: (s == 1).mean()),
        presence_pieton=("catu_num", lambda s: int((s == 3).any())),
        presence_conducteur=("catu_num", lambda s: int((s == 1).any())),
        presence_passager=("catu_num", lambda s: int((s == 2).any())),
        presence_jeune=("age", lambda s: int((s < 25).any())),
        presence_senior=("age", lambda s: int((s >= 65).any())),
        gravite_accident=("grav_num", build_target),
    ).reset_index()

    return out


def aggregate_vehicles(vehicles: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Attach vehicles to accidents through normalized id_vehicule and aggregate."""
    veh = vehicles.copy()
    veh["id_vehicule_norm"] = veh["id_vehicule"].map(normalize_vehicle_id)
    veh["catv_num"] = to_numeric(veh["catv"])

    vehicle_to_accident = (
        users[["Num_Acc", "id_vehicule"]]
        .assign(id_vehicule_norm=lambda d: d["id_vehicule"].map(normalize_vehicle_id))
        .dropna(subset=["Num_Acc", "id_vehicule_norm"])
        .drop_duplicates(["Num_Acc", "id_vehicule_norm"])
    )

    veh = veh.merge(vehicle_to_accident, on="id_vehicule_norm", how="left")
    veh = veh.dropna(subset=["Num_Acc"]).drop_duplicates(["Num_Acc", "id_vehicule_norm"])

    moto_codes = {2, 30, 31, 32, 33, 34}
    car_codes = {7, 10}
    heavy_codes = {13, 14, 15, 16}
    public_transport_codes = {37, 38, 39, 40}

    grouped = veh.groupby("Num_Acc", dropna=False)
    out = grouped.agg(
        nb_vehicules=("id_vehicule_norm", "nunique"),
        presence_moto=("catv_num", lambda s: int(s.isin(moto_codes).any())),
        presence_voiture=("catv_num", lambda s: int(s.isin(car_codes).any())),
        presence_poids_lourd=("catv_num", lambda s: int(s.isin(heavy_codes).any())),
        presence_transport_commun=("catv_num", lambda s: int(s.isin(public_transport_codes).any())),
    ).reset_index()

    return out


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a simple dictionary for the final clean dataset."""
    descriptions = {
        "Num_Acc": "Identifiant unique de l'accident, non utilisé comme variable explicative.",
        "gravite_accident": "Cible reconstruite au niveau accident : 0 léger, 1 grave non mortel, 2 mortel.",
        "heure": "Heure extraite de la variable horaire BAAC.",
        "tranche_horaire": "Tranche de la journée construite à partir de l'heure.",
        "accident_nuit": "Indicateur valant 1 pour les accidents de nuit.",
        "saison": "Saison construite à partir du mois.",
        "nb_usagers": "Nombre d'usagers impliqués dans l'accident.",
        "nb_vehicules": "Nombre de véhicules rattachés à l'accident.",
    }
    return pd.DataFrame(
        {
            "variable": df.columns,
            "dtype": [str(df[col].dtype) for col in df.columns],
            "missing_rate": [df[col].isna().mean() for col in df.columns],
            "description": [descriptions.get(col, "Variable issue des fichiers BAAC ou d'une agrégation documentée.") for col in df.columns],
        }
    )


def build_clean_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the clean accident-level dataset and companion tables."""
    tables = read_raw_data()
    anomalies = audit_raw_data(tables)

    caracteristiques = prepare_characteristics(tables["caracteristiques"])
    lieux = prepare_locations(tables["lieux"])
    usagers = aggregate_users(tables["usagers"])
    vehicules = aggregate_vehicles(tables["vehicules"], tables["usagers"])

    final = (
        caracteristiques.merge(lieux, on="Num_Acc", how="left", validate="one_to_one")
        .merge(usagers, on="Num_Acc", how="left", validate="one_to_one")
        .merge(vehicules, on="Num_Acc", how="left", validate="one_to_one")
    )

    for col in [
        "presence_pieton",
        "presence_conducteur",
        "presence_passager",
        "presence_jeune",
        "presence_senior",
        "presence_moto",
        "presence_voiture",
        "presence_poids_lourd",
        "presence_transport_commun",
    ]:
        final[col] = final[col].fillna(0).astype("int64")

    no_target = final["gravite_accident"].isna().sum()
    anomalies = pd.concat(
        [
            anomalies,
            pd.DataFrame(
                [
                    {
                        "table": "accidents_clean",
                        "anomaly_type": "missing_target",
                        "description": "Accidents sans gravité exploitable après agrégation des usagers.",
                        "n_rows": int(no_target),
                        "action": "Exclus de accidents_clean.csv et documentés ici.",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    final = final.dropna(subset=["gravite_accident"]).copy()
    final["gravite_accident"] = final["gravite_accident"].astype("int64")

    ordered_columns = [
        "Num_Acc",
        "jour",
        "mois",
        "an",
        "heure",
        "tranche_horaire",
        "accident_nuit",
        "saison",
        "lum",
        "agg",
        "int",
        "atm",
        "col",
        "lat",
        "long",
        "catr",
        "circ",
        "nbv",
        "prof",
        "plan",
        "surf",
        "infra",
        "situ",
        "vma",
        "nb_usagers",
        "age_moyen",
        "age_min",
        "age_max",
        "part_hommes",
        "presence_pieton",
        "presence_conducteur",
        "presence_passager",
        "presence_jeune",
        "presence_senior",
        "nb_vehicules",
        "presence_moto",
        "presence_voiture",
        "presence_poids_lourd",
        "presence_transport_commun",
        "gravite_accident",
    ]
    final = final[ordered_columns]
    dictionary = build_data_dictionary(final)
    return final, anomalies, dictionary


def main() -> None:
    """Run the full preparation pipeline."""
    DONNEES_PROPRES.mkdir(parents=True, exist_ok=True)
    final, anomalies, dictionary = build_clean_dataset()
    final.to_csv(DONNEES_PROPRES / "accidents_propres.csv", index=False, encoding="utf-8")
    anomalies.to_csv(DONNEES_PROPRES / "table_anomalies.csv", index=False, encoding="utf-8")
    dictionary.to_csv(DONNEES_PROPRES / "dictionnaire_donnees.csv", index=False, encoding="utf-8")

    print(f"accidents_propres.csv : {final.shape[0]} lignes, {final.shape[1]} colonnes")
    print(f"Doublons Num_Acc : {final.duplicated('Num_Acc').sum()}")
    print("Distribution de gravite_accident :")
    print(final["gravite_accident"].value_counts(dropna=False).sort_index())


if __name__ == "__main__":
    main()
