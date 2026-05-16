# Projet BAAC 2021 - Gravité des accidents corporels

Nous avons réalisé ce projet dans le cadre du DU Python 2025-2026. Le sujet porte sur les accidents corporels de la circulation routière à partir des données BAAC 2021.

Notre objectif est de comprendre quels facteurs peuvent expliquer la gravité d'un accident, puis de construire un modèle capable de prédire si un accident est léger, grave ou mortel.

## Problématique

Notre problématique est la suivante :

**Quels facteurs permettent d'expliquer et de prédire le niveau de gravité d'un accident corporel de la circulation routière ?**

Pour répondre à cette question, nous avons d'abord construit une base propre au niveau accident. Ensuite, nous avons réalisé une analyse descriptive, une partie économétrique, une partie machine learning et une application Streamlit.

## Membres du groupe

- Esther Koffi : traitement des données et construction de la base finale.
- Lotori Tankoano : analyse descriptive et économétrie.
- Christian Kobon : machine learning et mise en production Streamlit.

## Rendu du projet

Le projet est rendu sous forme de dépôt GitLab. Il contient les notebooks, les scripts Python, les données utilisées, les résultats produits et l'application Streamlit. Une vidéo de présentation de 5 minutes maximum accompagne aussi le rendu.

Ce projet compte pour les UE suivantes :

- Traitement de données ;
- Économétrie ;
- Machine Learning ;
- Mise en production.

## Données utilisées

Nous avons utilisé les fichiers BAAC 2021 suivants :

- `donnees/brutes/caracteristiques-2021.txt`
- `donnees/brutes/lieux-2021.xls`
- `donnees/brutes/vehicules-2021.csv`
- `donnees/brutes/usagers-2021.csv`

Ces fichiers décrivent les accidents, les lieux, les véhicules impliqués et les usagers. Les tables sont reliées principalement par `Num_Acc`. Pour relier les véhicules aux accidents, nous avons aussi utilisé `id_vehicule` avec la table des usagers.

## Organisation du dépôt

```text
.
├── README.md
├── requirements.txt
├── donnees/
│   ├── brutes/
│   └── propres/
├── traitement_donnees/
├── econometrie/
├── apprentissage_automatique/
├── mise_en_production/
├── scripts/
├── sorties/
│   ├── figures/
│   ├── tableaux/
│   └── modeles/
├── documents/
└── presentation/
```

## Explication des dossiers

`donnees/brutes/` contient les fichiers d'origine. Nous ne les modifions pas pour garder une trace des données initiales.

`donnees/propres/` contient les fichiers créés après traitement. La base principale est `accidents_propres.csv`.

`traitement_donnees/` contient le notebook de préparation des données.

`econometrie/` contient le notebook d'analyse descriptive et d'économétrie.

`apprentissage_automatique/` contient le notebook de machine learning.

`mise_en_production/` contient l'application Streamlit.

`scripts/` contient les scripts Python réutilisables.

`sorties/figures/` contient les graphiques.

`sorties/tableaux/` contient les tableaux de résultats.

`sorties/modeles/` contient le modèle sauvegardé.

`documents/` contient les consignes, glossaires et documents utiles.

`presentation/` contient les éléments pour la vidéo finale.

## Méthode générale

Nous avons suivi les étapes suivantes :

1. Charger les quatre fichiers BAAC.
2. Vérifier les dimensions, les types, les clés, les doublons et les valeurs manquantes.
3. Identifier les anomalies et les codes spéciaux.
4. Construire une variable cible au niveau accident.
5. Agréger les usagers et les véhicules au niveau accident.
6. Produire une base finale avec une seule ligne par accident.
7. Utiliser cette base pour l'analyse, l'économétrie, le machine learning et Streamlit.

## Choix de la variable cible

La variable cible de notre projet est `gravite_accident`.

Cette variable n'existe pas directement dans les fichiers BAAC. Dans la table `usagers`, il existe une variable `grav`, mais elle décrit la gravité au niveau d'un usager. Or notre sujet porte sur la gravité globale d'un accident.

Comme un accident peut impliquer plusieurs usagers, nous avons donc reconstruit une variable au niveau `Num_Acc` :

- `2` : accident mortel si au moins un usager est tué ;
- `1` : accident grave non mortel si aucun usager n'est tué mais au moins un usager est blessé hospitalisé ;
- `0` : accident léger si aucun usager n'est tué, aucun usager n'est blessé hospitalisé, mais au moins un usager est blessé léger.

Cette variable est ensuite utilisée comme cible pour la classification supervisée.

## Variables créées

Pour obtenir une base exploitable, nous avons créé plusieurs variables.

À partir de la date et de l'heure :

- `heure`
- `tranche_horaire`
- `accident_nuit`
- `saison`

À partir des usagers :

- `nb_usagers`
- `age_moyen`
- `age_min`
- `age_max`
- `part_hommes`
- `presence_pieton`
- `presence_conducteur`
- `presence_passager`
- `presence_jeune`
- `presence_senior`

À partir des véhicules :

- `nb_vehicules`
- `presence_moto`
- `presence_voiture`
- `presence_poids_lourd`
- `presence_transport_commun`

Ces variables permettent de résumer les informations disponibles tout en gardant une seule ligne par accident.

## Partie traitement des données - Esther Koffi

Dans ma partie, j'ai commencé par charger les quatre fichiers BAAC 2021. J'ai constaté qu'ils n'avaient pas tous le même format :

- `caracteristiques-2021.txt` est un fichier texte tabulé ;
- `lieux-2021.xls` est un fichier Excel ;
- `vehicules-2021.csv` utilise le séparateur `;` ;
- `usagers-2021.csv` utilise le séparateur `,`.

Les dimensions initiales sont :

```text
caracteristiques : 56 530 lignes, 14 colonnes
lieux             : 56 525 lignes, 19 colonnes
vehicules         : 97 365 lignes, 10 colonnes
usagers           : 129 189 lignes, 15 colonnes
```

J'ai ensuite vérifié les clés, les doublons, les valeurs manquantes et les codes spéciaux. Un point important est que le fichier `vehicules-2021.csv` ne contient pas `Num_Acc`. Pour rattacher les véhicules aux accidents, je suis donc passée par `id_vehicule` avec la table `usagers`.

J'ai aussi identifié plusieurs points de vigilance :

- des valeurs manquantes ;
- des codes spéciaux comme `-1`, `0`, `.`, ou des cellules vides ;
- 11 doublons de `Num_Acc` dans `caracteristiques` ;
- 7 doublons de `Num_Acc` dans `lieux` ;
- la nécessité de normaliser `id_vehicule` ;
- la nécessité de reconstruire la gravité au niveau accident.

La base finale produite contient :

```text
accidents_propres.csv : 56 518 lignes, 40 colonnes
Num_Acc distincts     : 56 518
doublons Num_Acc      : 0
```

La distribution de la cible est :

```text
0 = accident léger  : 36 965
1 = accident grave  : 16 521
2 = accident mortel : 3 032
```

Cette première étape montre que les données sont exploitables, mais qu'elles demandent un vrai travail de préparation avant l'analyse et la modélisation.

## Partie analyse descriptive et économétrie - Lotori Tankoano

Dans ma partie, j'ai utilisé la base finale `donnees/propres/accidents_propres.csv` pour étudier les facteurs associés à la gravité des accidents.

J'ai produit des analyses descriptives sur plusieurs variables :

- luminosité ;
- météo ;
- agglomération ;
- intersection ;
- type de collision ;
- catégorie de route ;
- état de surface ;
- vitesse maximale autorisée ;
- tranche horaire ;
- présence de moto ou de piéton ;
- âge moyen des usagers.

Les graphiques sont enregistrés dans `sorties/figures/` et les tableaux dans `sorties/tableaux/`.

Pour la partie économétrie, j'ai créé une variable binaire :

```text
grave_ou_mortel = 1 si l'accident est grave ou mortel
grave_ou_mortel = 0 si l'accident est léger
```

J'ai ensuite estimé un modèle logit binaire avec `statsmodels`.

Résultat synthétique :

```text
Observations : 56 518
Pseudo R²    : 0.1543
```

Les résultats montrent que certaines variables sont associées à une probabilité plus forte d'accident grave ou mortel, notamment :

- la présence d'une moto ;
- l'âge moyen des usagers ;
- le nombre d'usagers ;
- la vitesse maximale autorisée ;
- certaines catégories de route ;
- la localisation en agglomération ou hors agglomération.

Ces résultats sont des associations statistiques. Nous ne les interprétons pas comme des causalités directes.

## Partie machine learning et mise en production - Christian Kobon

Dans ma partie, j'ai utilisé la base finale pour tester plusieurs modèles de classification supervisée. L'objectif est de prédire `gravite_accident`.

J'ai exclu les variables interdites :

- `Num_Acc`, car c'est un identifiant ;
- `grav`, car elle correspond à la gravité individuelle des usagers ;
- `gravite_accident`, car c'est la cible.

J'ai construit un pipeline avec :

- imputation des valeurs manquantes ;
- standardisation des variables numériques ;
- encodage One-Hot des variables catégorielles ;
- split train/test stratifié ;
- comparaison de plusieurs modèles.

Les modèles testés sont :

- `DummyClassifier`
- `LogisticRegression`
- `DecisionTreeClassifier`
- `RandomForestClassifier`
- `GradientBoostingClassifier`

Comme les classes sont déséquilibrées, j'ai comparé les modèles avec plusieurs métriques, notamment le F1-score macro et le recall macro.

Résultat principal :

```text
RandomForestClassifier     F1 macro = 0.5167
GradientBoostingClassifier F1 macro = 0.4877
LogisticRegression         F1 macro = 0.4694
DecisionTreeClassifier     F1 macro = 0.4604
DummyClassifier            F1 macro = 0.2636
```

Le modèle retenu est donc `RandomForestClassifier`, car il obtient le meilleur F1-score macro.

Le modèle est sauvegardé ici :

```text
sorties/modeles/meilleur_modele.pkl
```

J'ai aussi créé une application Streamlit dans `mise_en_production/app.py`. Elle permet de présenter le projet, les données, les graphiques, les résultats des modèles et une interface de prédiction.

Pour lancer l'application :

```bash
streamlit run mise_en_production/app.py
```

## Installation

Pour installer les bibliothèques nécessaires :

```bash
pip install -r requirements.txt
```

## Limites du projet

La principale limite est le déséquilibre des classes : les accidents mortels sont beaucoup moins nombreux que les accidents légers. Cela rend leur prédiction plus difficile.

Une autre limite est que les résultats statistiques et les prédictions ne doivent pas être interprétés comme des causalités. Ils permettent d'identifier des associations dans les données, mais pas de prouver qu'une variable cause directement la gravité d'un accident.
