"""Pipeline de machine learning pour prédire la gravité des accidents."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.append(str(RACINE))

from scripts.evaluation import calculer_metriques, tableau_metriques

CHEMIN_BASE = RACINE / "donnees" / "propres" / "accidents_propres.csv"
DOSSIER_TABLEAUX = RACINE / "sorties" / "tableaux"
DOSSIER_MODELES = RACINE / "sorties" / "modeles"

VARIABLE_CIBLE = "gravite_accident"
VARIABLES_INTERDITES = {"Num_Acc", "grav", VARIABLE_CIBLE}

VARIABLES_CATEGORIELLES = [
    "tranche_horaire",
    "saison",
    "lum",
    "agg",
    "int",
    "atm",
    "col",
    "catr",
    "circ",
    "nbv",
    "prof",
    "plan",
    "surf",
    "infra",
    "situ",
    "accident_nuit",
    "presence_pieton",
    "presence_conducteur",
    "presence_passager",
    "presence_jeune",
    "presence_senior",
    "presence_moto",
    "presence_voiture",
    "presence_poids_lourd",
    "presence_transport_commun",
]


def charger_base() -> pd.DataFrame:
    """Charge la base finale produite par le traitement des données."""
    return pd.read_csv(CHEMIN_BASE)


def preparer_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prépare X, y et les listes de variables pour le preprocessing."""
    colonnes_explicatives = [col for col in df.columns if col not in VARIABLES_INTERDITES]
    X = df[colonnes_explicatives].copy()
    y = df[VARIABLE_CIBLE].copy()

    variables_categorielles = [col for col in VARIABLES_CATEGORIELLES if col in X.columns]
    for col in variables_categorielles:
        X[col] = X[col].astype("string")

    variables_numeriques = [col for col in X.columns if col not in variables_categorielles]
    return X, y, variables_numeriques, variables_categorielles


def creer_preprocessing(variables_numeriques: list[str], variables_categorielles: list[str]) -> ColumnTransformer:
    """Crée le prétraitement commun à tous les modèles."""
    numerique = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler()),
        ]
    )
    categoriel = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="most_frequent")),
            ("encodage", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerique", numerique, variables_numeriques),
            ("categoriel", categoriel, variables_categorielles),
        ]
    )


def creer_modeles() -> dict[str, object]:
    """Définit les modèles comparés dans le projet."""
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None),
        "DecisionTreeClassifier": DecisionTreeClassifier(max_depth=12, min_samples_leaf=50, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(random_state=42),
    }


def entrainer_et_evaluer() -> dict[str, object]:
    """Entraîne les modèles, sauvegarde les résultats et retourne le meilleur pipeline."""
    DOSSIER_TABLEAUX.mkdir(parents=True, exist_ok=True)
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)

    df = charger_base()
    X, y, variables_numeriques, variables_categorielles = preparer_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessing = creer_preprocessing(variables_numeriques, variables_categorielles)
    resultats = []
    pipelines = {}

    for nom, modele in creer_modeles().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessing", preprocessing),
                ("modele", modele),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metriques = calculer_metriques(y_test, predictions)
        resultats.append({"modele": nom, **metriques})
        pipelines[nom] = pipeline

        rapport = pd.DataFrame(classification_report(y_test, predictions, output_dict=True, zero_division=0)).T
        rapport.to_csv(DOSSIER_TABLEAUX / f"rapport_classification_{nom}.csv", encoding="utf-8")

    comparaison = tableau_metriques(resultats)
    comparaison.to_csv(DOSSIER_TABLEAUX / "comparaison_modeles_ml.csv", index=False, encoding="utf-8")

    meilleur_nom = comparaison.iloc[0]["modele"]
    meilleur_pipeline = pipelines[meilleur_nom]
    meilleures_predictions = meilleur_pipeline.predict(X_test)
    matrice = pd.DataFrame(
        confusion_matrix(y_test, meilleures_predictions, labels=[0, 1, 2]),
        index=["vrai_0_leger", "vrai_1_grave", "vrai_2_mortel"],
        columns=["pred_0_leger", "pred_1_grave", "pred_2_mortel"],
    )
    matrice.to_csv(DOSSIER_TABLEAUX / "matrice_confusion_meilleur_modele.csv", encoding="utf-8")

    joblib.dump(meilleur_pipeline, DOSSIER_MODELES / "meilleur_modele.pkl")

    valeurs_par_defaut = {}
    for col in X.columns:
        if col in variables_numeriques:
            valeurs_par_defaut[col] = float(X[col].median())
        else:
            mode = X[col].mode(dropna=True)
            valeurs_par_defaut[col] = str(mode.iloc[0]) if not mode.empty else ""

    metadonnees = {
        "meilleur_modele": str(meilleur_nom),
        "variable_cible": VARIABLE_CIBLE,
        "variables_interdites": sorted(VARIABLES_INTERDITES),
        "variables_numeriques": variables_numeriques,
        "variables_categorielles": variables_categorielles,
        "colonnes_modele": list(X.columns),
        "valeurs_par_defaut": valeurs_par_defaut,
        "classes": {"0": "Accident léger", "1": "Accident grave non mortel", "2": "Accident mortel"},
        "metriques_meilleur_modele": comparaison.iloc[0].to_dict(),
    }
    (DOSSIER_MODELES / "metadonnees_modele.json").write_text(
        json.dumps(metadonnees, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "comparaison": comparaison,
        "matrice_confusion": matrice,
        "meilleur_modele": meilleur_nom,
        "pipeline": meilleur_pipeline,
        "X_test": X_test,
        "y_test": y_test,
    }


def main() -> None:
    """Point d'entrée du script."""
    resultats = entrainer_et_evaluer()
    print("Comparaison des modèles :")
    print(resultats["comparaison"].to_string(index=False))
    print(f"Meilleur modèle : {resultats['meilleur_modele']}")


if __name__ == "__main__":
    main()
