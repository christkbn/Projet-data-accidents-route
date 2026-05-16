"""Application Streamlit de présentation du projet BAAC 2021."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


RACINE = Path(__file__).resolve().parents[1]
CHEMIN_BASE = RACINE / "donnees" / "propres" / "accidents_propres.csv"
DOSSIER_FIGURES = RACINE / "sorties" / "figures"
DOSSIER_TABLEAUX = RACINE / "sorties" / "tableaux"
DOSSIER_MODELES = RACINE / "sorties" / "modeles"
CHEMIN_MODELE = DOSSIER_MODELES / "meilleur_modele.pkl"
CHEMIN_METADONNEES = DOSSIER_MODELES / "metadonnees_modele.json"


@st.cache_data
def charger_donnees() -> pd.DataFrame:
    """Charge la base finale."""
    return pd.read_csv(CHEMIN_BASE)


@st.cache_data
def charger_tableau(nom: str) -> pd.DataFrame:
    """Charge un tableau de résultats."""
    return pd.read_csv(DOSSIER_TABLEAUX / nom)


@st.cache_resource
def charger_modele():
    """Charge le modèle sauvegardé."""
    return joblib.load(CHEMIN_MODELE)


def charger_metadonnees() -> dict:
    """Charge les métadonnées du modèle."""
    return json.loads(CHEMIN_METADONNEES.read_text(encoding="utf-8"))


def afficher_image(nom: str, titre: str) -> None:
    """Affiche une figure si elle existe."""
    chemin = DOSSIER_FIGURES / nom
    if chemin.exists():
        st.subheader(titre)
        st.image(str(chemin), use_container_width=True)


def page_accueil() -> None:
    st.title("Gravité des accidents corporels")
    st.write(
        "Projet data Python portant sur les accidents corporels de la circulation routière "
        "à partir des données BAAC 2021."
    )
    st.write(
        "L'objectif est d'expliquer et de prédire le niveau de gravité d'un accident : "
        "léger, grave non mortel ou mortel."
    )
    st.markdown(
        """
        **Répartition du groupe**

        - Esther Koffi : traitement des données et construction de la base finale.
        - Lotori Tankoano : analyse descriptive et économétrie.
        - Christian Kobon : machine learning et mise en production Streamlit.
        """
    )


def page_donnees(df: pd.DataFrame) -> None:
    st.title("Données")
    st.write("Base finale utilisée dans l'application : `donnees/propres/accidents_propres.csv`.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accidents", f"{len(df):,}".replace(",", " "))
    col2.metric("Colonnes", df.shape[1])
    col3.metric("Doublons Num_Acc", int(df.duplicated("Num_Acc").sum()))

    st.subheader("Distribution de la cible")
    cible = df["gravite_accident"].value_counts().sort_index().rename_axis("gravite").reset_index(name="effectif")
    cible["libelle"] = cible["gravite"].map({0: "Léger", 1: "Grave", 2: "Mortel"})
    st.dataframe(cible, use_container_width=True)

    st.subheader("Aperçu de la base")
    st.dataframe(df.head(20), use_container_width=True)


def page_visualisations() -> None:
    st.title("Visualisations")
    afficher_image("distribution_gravite.png", "Distribution de la gravité")
    afficher_image("gravite_luminosite.png", "Gravité selon la luminosité")
    afficher_image("gravite_meteo.png", "Gravité selon la météo")
    afficher_image("gravite_agglomeration.png", "Gravité selon l'agglomération")
    afficher_image("gravite_route.png", "Gravité selon la catégorie de route")
    afficher_image("gravite_surface.png", "Gravité selon l'état de surface")
    afficher_image("gravite_vitesse.png", "Gravité selon la vitesse maximale autorisée")
    afficher_image("gravite_moto_pieton.png", "Gravité selon la présence de moto ou de piéton")


def page_econometrie() -> None:
    st.title("Économétrie")
    chemin = DOSSIER_TABLEAUX / "logit_grave_ou_mortel_metrics.csv"
    if not chemin.exists():
        st.info("Les résultats économétriques ne sont pas encore disponibles.")
        return

    st.write("Modèle logit binaire : accident grave ou mortel contre accident léger.")
    st.subheader("Métriques du modèle logit")
    st.dataframe(charger_tableau("logit_grave_ou_mortel_metrics.csv"), use_container_width=True)

    st.subheader("Coefficients et odds ratios")
    coef = charger_tableau("logit_grave_ou_mortel_coefficients.csv")
    st.dataframe(coef, use_container_width=True)


def page_machine_learning() -> None:
    st.title("Machine Learning")
    comparaison = charger_tableau("comparaison_modeles_ml.csv")
    st.subheader("Comparaison des modèles")
    st.dataframe(comparaison, use_container_width=True)
    afficher_image("comparaison_modeles_ml.png", "Scores des modèles")
    afficher_image("matrice_confusion_meilleur_modele.png", "Matrice de confusion du meilleur modèle")

    meilleur = comparaison.iloc[0]
    st.success(
        f"Meilleur modèle selon le F1-score macro : {meilleur['modele']} "
        f"(F1 macro = {meilleur['f1_macro']:.3f})."
    )


def page_prediction(df: pd.DataFrame) -> None:
    st.title("Prédiction")
    if not CHEMIN_MODELE.exists() or not CHEMIN_METADONNEES.exists():
        st.info("Le modèle sauvegardé n'est pas encore disponible.")
        return

    modele = charger_modele()
    meta = charger_metadonnees()
    valeurs = dict(meta["valeurs_par_defaut"])

    st.write("Le formulaire utilise les variables principales. Les autres variables sont complétées avec des valeurs médianes ou modales calculées sur la base d'entraînement.")

    with st.form("formulaire_prediction"):
        col1, col2, col3 = st.columns(3)
        valeurs["heure"] = col1.slider("Heure", 0, 23, int(float(valeurs.get("heure", 12))))
        valeurs["tranche_horaire"] = col2.selectbox("Tranche horaire", ["nuit", "matin", "apres_midi", "soir"], index=1)
        valeurs["saison"] = col3.selectbox("Saison", ["hiver", "printemps", "ete", "automne"], index=1)

        col4, col5, col6 = st.columns(3)
        valeurs["vma"] = col4.number_input("Vitesse maximale autorisée", min_value=0, max_value=150, value=int(float(valeurs.get("vma", 50))))
        valeurs["nb_usagers"] = col5.number_input("Nombre d'usagers", min_value=1, max_value=20, value=int(float(valeurs.get("nb_usagers", 2))))
        valeurs["nb_vehicules"] = col6.number_input("Nombre de véhicules", min_value=1, max_value=20, value=int(float(valeurs.get("nb_vehicules", 1))))

        col7, col8, col9 = st.columns(3)
        valeurs["age_moyen"] = col7.number_input("Âge moyen", min_value=0, max_value=110, value=int(float(valeurs.get("age_moyen", 40))))
        valeurs["presence_moto"] = int(col8.checkbox("Présence moto"))
        valeurs["presence_pieton"] = int(col9.checkbox("Présence piéton"))

        soumis = st.form_submit_button("Prédire")

    if soumis:
        ligne = pd.DataFrame([{col: valeurs[col] for col in meta["colonnes_modele"]}])
        prediction = int(modele.predict(ligne)[0])
        proba = modele.predict_proba(ligne)[0] if hasattr(modele, "predict_proba") else None
        libelle = meta["classes"][str(prediction)]
        st.subheader("Résultat")
        st.write(f"Classe prédite : **{libelle}**")
        if proba is not None:
            proba_df = pd.DataFrame(
                {
                    "classe": [meta["classes"][str(int(classe))] for classe in modele.classes_],
                    "probabilite": proba,
                }
            )
            st.dataframe(proba_df, use_container_width=True)


def page_conclusion() -> None:
    st.title("Conclusion")
    st.write(
        "La base finale permet de passer des fichiers BAAC bruts à une table exploitable au niveau accident. "
        "Les analyses mettent en évidence un déséquilibre fort des classes, avec peu d'accidents mortels. "
        "Le machine learning doit donc être évalué avec des métriques macro et pas seulement avec l'accuracy."
    )
    st.write(
        "Les résultats doivent être interprétés avec prudence : le modèle prédit une classe de gravité à partir "
        "des variables disponibles, mais il ne prouve pas de relation causale."
    )


def main() -> None:
    st.set_page_config(page_title="Projet BAAC 2021", layout="wide")
    df = charger_donnees()

    pages = {
        "Accueil": page_accueil,
        "Données": lambda: page_donnees(df),
        "Visualisations": page_visualisations,
        "Économétrie": page_econometrie,
        "Machine Learning": page_machine_learning,
        "Prédiction": lambda: page_prediction(df),
        "Conclusion": page_conclusion,
    }

    choix = st.sidebar.radio("Navigation", list(pages))
    pages[choix]()


if __name__ == "__main__":
    main()
