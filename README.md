# Annotation d'images

**Service local d'annotation d'images multi-labels (Streamlit) qui produit directement des datasets prêts pour l'entraînement — exports COCO, YOLO, Pascal VOC et CSV.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.60-FF4B4B?logo=streamlit&logoColor=white)

Construit avec [Streamlit](https://streamlit.io) et
[streamlit-drawable-canvas-fix](https://pypi.org/project/streamlit-drawable-canvas-fix/).
Pensé pour produire directement des datasets exploitables par un entraînement de
deep learning (détection d'objets, segmentation).

## Fonctionnalités

- **4 outils de dessin** : rectangle, polygone, cercle, dessin libre — plus un mode
  *déplacer / modifier* (déplacement, redimensionnement, rotation des formes existantes)
- **Multi-labels** : labels illimités, chacun avec une couleur unique ; le label actif
  s'applique aux nouvelles formes
- **Chevauchement libre** des annotations, autant de formes que nécessaire par image
- **Tableau récapitulatif** sous l'image : réassigner le label d'une forme ou la supprimer
- **Sauvegarde automatique** : chaque modification du canvas est persistée sur disque,
  la navigation entre images ne perd rien
- **Exports prêts pour l'entraînement** (ZIP téléchargeable) :
  - **COCO** (`annotations.json`) — bbox + segmentation polygonale + aire
  - **YOLO détection** (`labels/*.txt`, `classes.txt`, `data.yaml`) — coordonnées normalisées
  - **YOLO segmentation** (`labels/*.txt` au format polygone normalisé)
  - **Pascal VOC** (un XML par image)
  - **CSV** (une ligne par annotation, points en JSON)

Toutes les coordonnées exportées sont exprimées **en pixels de l'image d'origine**
(le canvas d'affichage est redimensionné, la conversion est faite automatiquement),
bornées aux dimensions de l'image.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv sync
```

## Lancement

```bash
uv run streamlit run app.py
```

Puis ouvrir http://localhost:8501.

## Utilisation

1. **Ajouter des images** via l'uploader de la barre latérale (elles sont copiées dans
   `data/images/`) — ou déposer directement des fichiers dans ce dossier.
2. **Créer vos labels** (ex. `chat`, `chien`, `voiture`) ; chacun reçoit une couleur unique.
3. **Sélectionner le label actif** puis dessiner sur l'image :
   - *Rectangle / Cercle* : cliquer-glisser
   - *Polygone* : clic gauche pour chaque point, **clic droit pour fermer**
   - *Dessin libre* : contour à main levée
   - *Déplacer / modifier* : sélectionner une forme pour l'ajuster
   - La barre d'outils sous le canvas permet d'annuler / rétablir / tout effacer
4. **Naviguer** entre les images (boutons *Précédente* / *Suivante* ou liste) — la
   sauvegarde est automatique, les images déjà annotées sont signalées dans la liste.
5. **Exporter** : choisir les formats, générer, télécharger le ZIP.

## Structure des données

```
data/
├── images/            images du dataset
├── annotations/       un JSON par image : état du canvas + annotations en px d'origine
└── labels.json        labels et couleurs
```

Le lien forme ↔ label repose sur la couleur du trait : **chaque label garde une couleur
unique** (gérée automatiquement). Si un label est supprimé alors que des formes l'utilisent
encore, elles apparaissent comme `inconnu` (et restent réassignables via le tableau).

## Notes pour l'entraînement

- **YOLO** : pointer `data.yaml` vers vos dossiers d'images ; les `labels/*.txt` portent
  le même nom (stem) que l'image correspondante.
- **COCO** : `annotations.json` est directement consommable par pycocotools / mmdetection /
  detectron2. Les formes non rectangulaires y figurent aussi en `segmentation`.
- Les cercles et dessins libres sont convertis en polygones (24 segments pour les cercles) ;
  leur bbox englobante alimente les formats « détection ».

## Tests

```bash
uv run pytest
```

## Documentation

Architecture, schémas (Mermaid), choix de conception et axes d'amélioration :
[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md)

| Document | Contenu |
|---|---|
| [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) | Architecture, flux, choix de conception, stack, limites, axes d'amélioration |

## Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| [Streamlit](https://streamlit.io) | Interface web (session state, reruns) | Apache-2.0 |
| [streamlit-drawable-canvas-fix](https://pypi.org/project/streamlit-drawable-canvas-fix/) | Composant canvas d'annotation (fork de `streamlit-drawable-canvas`) | MIT `<à confirmer pour le fork>` |
| fabric.js | Moteur de dessin embarqué dans le composant canvas | MIT |
| Pillow | Ouverture / normalisation des images (EXIF, RGB) | HPND (type MIT) |
| pandas | Tableau d'annotations éditable | BSD-3-Clause |
| pytest | Tests unitaires (dépendance de dev) | MIT |
| uv | Gestion d'environnement et lancement | Apache-2.0 / MIT |
| **Ce projet** | Code applicatif | MIT — Copyright (c) 2026 floSa |

> Le dépôt n'inclut pas encore de fichier `LICENSE`. `<à confirmer>` : ajouter un
> `LICENSE` MIT au nom de floSa pour rendre la licence du code explicite.
