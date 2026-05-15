# Modélisation du niveau de gravité des accidents corporels

Projet data Python du DU Python 2025-2026 consacré à la modélisation du niveau de gravité des accidents corporels de la circulation routière avec les données BAAC 2021.

## Problématique

Quels facteurs permettent d'expliquer et de prédire le niveau de gravité d'un accident corporel de la circulation routière ?

La cible du projet est `gravite_accident` :

- `0` : accident léger ;
- `1` : accident grave non mortel ;
- `2` : accident mortel.

## Membres du groupe

- Esther Koffi - Traitement des données et construction de la base finale
- Lotoli Tankoano - Analyse descriptive et économétrie
- Christian Kobon - Machine Learning et mise en production Streamlit

## Modalités de rendu

Le projet est à rendre via un dépôt GitLab clonable par l'équipe pédagogique. Le dépôt sera cloné le 01/06. Le rendu comprend les notebooks des différentes UE, l'application Streamlit et une vidéo de présentation de 5 minutes maximum.

Le projet permet l'évaluation des UE suivantes :

- Traitement de données ;
- Économétrie ;
- Machine Learning ;
- Mise en production.

## Données utilisées

Les données principales sont les fichiers BAAC 2021 :

- `data/raw/caracteristiques-2021.txt`
- `data/raw/lieux-2021.xls`
- `data/raw/vehicules-2021.csv`
- `data/raw/usagers-2021.csv`

Les fichiers sont reliés principalement par `Num_Acc`. Les tables véhicules et usagers peuvent aussi être rapprochées avec `id_vehicule`.

## Structure du dépôt

```text
.
├── README.md
├── CAHIER_DES_CHARGES_CODEX.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── clean/
├── traitement_donnees/
├── econometrie/
├── machine_learning/
├── mise_en_production/
├── src/
├── outputs/
└── presentation/
```

## Méthodologie

1. Charger et auditer les quatre fichiers BAAC.
2. Construire la cible `gravite_accident` au niveau `Num_Acc`.
3. Agréger les usagers et véhicules au niveau accident.
4. Produire `data/clean/accidents_clean.csv`.
5. Réaliser les analyses descriptives et économétriques.
6. Tester plusieurs modèles de classification supervisée.
7. Présenter les résultats dans une application Streamlit.

## Choix de la variable cible

La variable cible utilisée dans ce projet est `gravite_accident`. Elle n'est pas directement présente dans les fichiers bruts BAAC sous cette forme. Elle a été créée à partir de la variable `grav` disponible dans la table `usagers`.

Ce choix est nécessaire car `grav` décrit la gravité au niveau d'un usager, alors que la problématique du projet porte sur la gravité globale d'un accident. Un même accident peut impliquer plusieurs usagers avec des niveaux de gravité différents. Il n'est donc pas correct de modéliser directement `grav` sans passer au niveau accident.

La variable `gravite_accident` a été construite au niveau `Num_Acc` selon la gravité maximale observée parmi les usagers impliqués :

- `2` : accident mortel si au moins un usager est tué ;
- `1` : accident grave non mortel si aucun usager n'est tué mais au moins un usager est blessé hospitalisé ;
- `0` : accident léger si aucun usager n'est tué, aucun usager n'est blessé hospitalisé, mais au moins un usager est blessé léger.

Cette variable devient donc la cible de classification supervisée, car elle correspond exactement à l'objectif du projet : expliquer et prédire le niveau de gravité d'un accident corporel.

## Variables créées pour l'analyse

Plusieurs variables ont été créées afin de transformer les données brutes en une base exploitable au niveau accident. Ces variables ne remplacent pas les données d'origine : elles les résument ou les enrichissent pour répondre à la problématique.

Les variables temporelles ont été créées à partir de la date et de l'heure de l'accident :

- `heure` : heure extraite de la variable horaire ;
- `tranche_horaire` : moment de la journée, par exemple nuit, matin, après-midi ou soir ;
- `accident_nuit` : indicateur permettant d'identifier les accidents de nuit ;
- `saison` : saison de l'accident, construite à partir du mois.

Ces variables permettent d'étudier si la gravité varie selon le moment de la journée ou la période de l'année.

Les variables liées aux usagers ont été créées par agrégation de la table `usagers`, car cette table contient plusieurs lignes par accident :

- `nb_usagers` : nombre de personnes impliquées ;
- `age_moyen`, `age_min`, `age_max` : résumé de l'âge des usagers ;
- `part_hommes` : part d'hommes parmi les usagers ;
- `presence_pieton` : présence d'au moins un piéton ;
- `presence_conducteur` : présence d'au moins un conducteur ;
- `presence_passager` : présence d'au moins un passager ;
- `presence_jeune` : présence d'au moins un usager jeune ;
- `presence_senior` : présence d'au moins un usager senior.

Ces variables permettent de représenter la composition humaine de l'accident sans créer plusieurs lignes pour un même `Num_Acc`.

Les variables liées aux véhicules ont été créées par agrégation de la table `vehicules` :

- `nb_vehicules` : nombre de véhicules impliqués ;
- `presence_moto` : présence d'au moins une moto ;
- `presence_voiture` : présence d'au moins une voiture ;
- `presence_poids_lourd` : présence d'au moins un poids lourd ;
- `presence_transport_commun` : présence d'au moins un véhicule de transport en commun.

Ces variables permettent de tenir compte du type de véhicules impliqués, tout en conservant une seule ligne par accident. Elles sont utiles pour l'analyse descriptive, l'économétrie et les modèles de machine learning.

## Constats sur les données - Esther Koffi

Dans le cadre de la partie traitement des données, Esther Koffi a réalisé un premier audit des fichiers BAAC 2021. Plusieurs constats importants ont été faits avant la construction de la base finale.

Les quatre fichiers fournis n'ont pas le même format :

- `caracteristiques-2021.txt` est un fichier texte tabulé ;
- `lieux-2021.xls` est un fichier Excel ;
- `vehicules-2021.csv` utilise le séparateur `;` ;
- `usagers-2021.csv` utilise le séparateur `,`.

Les dimensions initiales observées sont les suivantes :

```text
caracteristiques : 56 530 lignes, 14 colonnes
lieux             : 56 525 lignes, 19 colonnes
vehicules         : 97 365 lignes, 10 colonnes
usagers           : 129 189 lignes, 15 colonnes
```

Un point important concerne les clés de jointure. Les tables `caracteristiques`, `lieux` et `usagers` contiennent `Num_Acc`, mais le fichier `vehicules-2021.csv` fourni ne contient pas cette colonne. Les véhicules ont donc été rattachés aux accidents à partir de `id_vehicule`, en passant par la table `usagers`, puis agrégés au niveau accident.

Des anomalies et points de vigilance ont été identifiés :

- présence de valeurs manquantes ;
- présence de codes spéciaux comme `-1`, `0`, `.`, ou cellules vides ;
- 11 doublons de `Num_Acc` dans `caracteristiques` ;
- 7 doublons de `Num_Acc` dans `lieux` ;
- nécessité de normaliser `id_vehicule` pour relier correctement usagers et véhicules ;
- nécessité de reconstruire la gravité au niveau accident, car `grav` est une variable au niveau usager.

La variable cible `gravite_accident` a été reconstruite au niveau `Num_Acc` selon la règle suivante :

- `0` : accident léger ;
- `1` : accident grave non mortel ;
- `2` : accident mortel.

La base finale obtenue contient :

```text
accidents_clean.csv : 56 518 lignes, 40 colonnes
Num_Acc distincts   : 56 518
doublons Num_Acc    : 0
```

La distribution de la variable cible est :

```text
0 = accident léger  : 36 965
1 = accident grave  : 16 521
2 = accident mortel : 3 032
```

Ce résultat montre que les données sont exploitables, mais qu'elles nécessitent un vrai travail de préparation avant l'analyse et la modélisation. On observe également un déséquilibre des classes, notamment parce que les accidents mortels sont beaucoup moins nombreux que les accidents légers. Pour la partie machine learning, il faudra donc éviter de juger les modèles uniquement avec l'accuracy et privilégier aussi le F1-score macro et le recall macro.

## Installation

```bash
pip install -r requirements.txt
```

## Lancement des notebooks

```bash
jupyter notebook
```

## Lancement de Streamlit

```bash
streamlit run mise_en_production/app.py
```

## Résultats principaux

Cette section sera complétée après le traitement des données, l'analyse descriptive, l'économétrie et le machine learning.

## Limites

Cette section sera complétée après l'analyse des anomalies, des variables disponibles et des performances des modèles.
