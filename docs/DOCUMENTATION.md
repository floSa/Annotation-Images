# Documentation technique — Annotation d'images

## Vue d'ensemble

Application Streamlit mono-utilisateur, 100 % locale, pour annoter des images
(détection / segmentation) et exporter des datasets prêts pour l'entraînement.

```mermaid
flowchart LR
    subgraph Navigateur
        UI[Interface Streamlit]
        CANVAS[Canvas fabric.js<br/>streamlit-drawable-canvas-fix]
    end

    subgraph "app.py"
        STATE[Session state<br/>labels · image courante · versions]
    end

    subgraph "annotator/"
        GEO[geometry.py<br/>fabric → px d'origine]
        STO[storage.py<br/>persistance disque]
        EXP[exports.py<br/>COCO · YOLO · VOC · CSV]
    end

    subgraph "data/"
        IMG[(images/)]
        ANN[(annotations/*.json)]
        LAB[(labels.json)]
    end

    UI <--> STATE
    CANVAS -- "json_data (objets fabric)" --> STATE
    STATE -- "initial_drawing" --> CANVAS
    STATE --> GEO
    GEO --> STO
    STO <--> ANN
    STO <--> LAB
    STO <--> IMG
    EXP -- "ZIP téléchargeable" --> UI
    ANN --> EXP
```

## Flux d'une annotation

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant C as Canvas (fabric.js)
    participant A as app.py
    participant G as geometry.py
    participant D as data/annotations/

    U->>C: dessine une forme (label actif = couleur du trait)
    C->>A: json_data — liste d'objets fabric (coords canvas)
    A->>A: hash ≠ dernier hash sauvegardé ?
    A->>G: parse_objects(objets, scale, couleur→label)
    G->>G: transformation (scale, rotation, translation)<br/>+ conversion canvas → px image d'origine<br/>+ bornage aux dimensions de l'image
    G-->>A: annotations [{label, type, points, bbox}]
    A->>D: save_annotation(fabric brut + annotations converties)
    Note over D: le fabric brut permet de recharger le canvas,<br/>les annotations converties alimentent les exports
```

## Choix de conception clés

| Choix | Raison |
|---|---|
| **Couleur du trait = identité du label** | Le composant canvas ne persiste pas de métadonnées custom sur les objets fabric ; la couleur (unique par label, palette de 20) est le seul champ qui survit aux allers-retours. |
| **Double stockage par image** (fabric brut + annotations converties) | Le fabric brut recharge le canvas à l'identique (ré-édition sans perte) ; les annotations en px d'origine rendent l'export indépendant de l'affichage. |
| **Conversion systématique en px de l'image d'origine** | Le canvas est redimensionné à l'écran (largeur réglable) ; sans conversion, les exports dépendraient de la taille d'affichage — inutilisables pour l'entraînement. |
| **Sauvegarde auto par hash** | Chaque interaction canvas déclenche un rerun Streamlit ; on n'écrit sur disque que si le contenu a changé (hash MD5 du JSON trié). |
| **Clé de canvas versionnée** `canvas\|image\|version\|largeur` | Force le rechargement de `initial_drawing` après une modification programmatique (réassignation de label, suppression via le tableau). |

## Géométrie : fabric.js → pixels d'origine

Chaque objet fabric porte `left/top` (origine), `scaleX/scaleY`, `angle`.
Le pipeline ([geometry.py](../annotator/geometry.py)) :

1. **Points locaux** selon le type — rect : 4 coins ; cercle : polygone à 24 segments ;
   polygone/dessin libre : points recentrés via `pathOffset`.
2. **Transformation fabric** : mise à l'échelle, rotation autour de `(left, top)`, translation.
3. **Échelle canvas → image** : `× (largeur_origine / largeur_canvas)`.
4. **Bornage** aux dimensions de l'image + rejet des formes dégénérées (< 1 px).

## Formats d'export

| Format | Fichiers | Contenu | Usage type |
|---|---|---|---|
| COCO | `coco/annotations.json` | bbox + segmentation polygonale + aire | pycocotools, mmdetection, detectron2 |
| YOLO détection | `yolo/labels/*.txt`, `classes.txt`, `data.yaml` | `cls cx cy w h` normalisés | ultralytics YOLO |
| YOLO segmentation | `yolo_seg/...` | `cls x1 y1 x2 y2 …` normalisés | YOLO-seg |
| Pascal VOC | `voc/*.xml` | bbox entières par image | pipelines VOC historiques |
| CSV | `annotations.csv` | 1 ligne / annotation, points en JSON | pandas, audits, scripts maison |

## Stack technique

| Composant | Version | Rôle |
|---|---|---|
| Python | ≥ 3.12 | Runtime |
| Streamlit | 1.58.0 (≥ 1.40 requis) | UI web, `session_state`, reruns, `data_editor` |
| streamlit-drawable-canvas-fix | 0.9.8 | Composant canvas (fabric.js) — dessin et `initial_drawing` |
| Pillow | 12.3.0 | Ouverture des images, `exif_transpose`, conversion RGB |
| pandas | 3.0.3 | Tableau d'annotations éditable (réassignation / suppression) |
| pytest | 9.1.1 (dev) | Tests unitaires géométrie & exports |
| uv | — | Environnement virtuel et lancement |

Versions résolues d'après [uv.lock](../uv.lock) ; contraintes minimales déclarées dans
[pyproject.toml](../pyproject.toml). Aucune persistance externe : tout est sur disque
sous `data/` (voir [README](../README.md#structure-des-données)).

## Limites connues

État actuel assumé (les pistes détaillées sont dans les *Axes d'amélioration* ci-dessous).

| Aspect | Limite actuelle | Piste |
|---|---|---|
| Palette de labels | **20 couleurs** (`storage.PALETTE`) ; au-delà de 20 labels, `next_color` recycle une teinte → deux labels peuvent partager la même couleur, donc la même identité de forme. | Élargir la palette, ou dissocier identité et couleur. |
| Cercles & dessins libres | Approximés en polygone à **24 segments** (`geometry.CIRCLE_SEGMENTS`) → légère perte de précision sur les contours courbes ; leur bbox englobante alimente les formats « détection ». | Augmenter `CIRCLE_SEGMENTS` au besoin. |
| Concurrence | Streamlit est **mono-session** : un seul annotateur à la fois, aucun statut de relecture par image. | Voir Axes n°9. |
| Grands datasets | `annotated_names()` et `collect_dataset()` relisent tous les JSON de `data/annotations/` à chaque rerun. | Voir Axes n°10. |
| Collision de noms | `a.jpg` et `a.png` produisent le même `a.txt` à l'export YOLO/VOC (stem partagé). | Voir Axes n°11. |
| Zoom / pan | Absents du canvas : seul le redimensionnement global (largeur réglable) est possible. | Voir Axes n°4. |

## Axes d'amélioration

Par ordre de valeur / effort estimé :

### Court terme (confort)
1. **Raccourcis clavier** — navigation image précédente/suivante, changement de label,
   changement d'outil (via `streamlit-shortcuts` ou un petit composant JS).
2. **Suppression / renommage d'images** depuis l'UI (aujourd'hui : gérer `data/images/` à la main).
3. **Choix de couleur des labels** (color picker) avec garde-fou d'unicité — la couleur
   étant l'identité du label, l'unicité doit rester imposée.
4. **Zoom / pan sur le canvas** pour annoter finement les grandes images — limitation
   actuelle du composant : seul le redimensionnement global est possible.

### Moyen terme (productivité dataset)
5. **Pré-annotation assistée par modèle** — le plus gros gain de productivité :
   un YOLO pré-entraîné ou **SAM/SAM2** propose des masques/boîtes, l'humain ne fait que
   corriger. S'intègre naturellement : générer des objets fabric et les injecter dans
   `initial_drawing`.
6. **Import d'annotations existantes** (COCO/YOLO → fabric) pour reprendre ou corriger
   un dataset déjà annoté — l'inverse du pipeline d'export actuel.
7. **Split train/val/test à l'export** (ratios réglables, seed fixe) + statistiques du
   dataset (répartition des classes, tailles de boîtes) pour repérer les déséquilibres.
8. **Copier les annotations de l'image précédente** — très utile pour les séquences
   vidéo ou les prises de vue similaires.

### Long terme (échelle)
9. **Multi-utilisateur / revue** — Streamlit reste mono-session ; à cette échelle,
   basculer sur un vrai outil (Label Studio, CVAT) ou ajouter une base (SQLite) avec
   statuts par image (à annoter / à relire / validée).
10. **Performance grands datasets** — `annotated_names()` relit tous les JSON à chaque
    rerun ; au-delà de ~1 000 images, mettre en cache ou indexer dans un SQLite.
11. **Collision de noms à l'export YOLO/VOC** — `a.jpg` et `a.png` produisent le même
    `a.txt` ; préfixer ou hasher les stems si le cas se présente.
12. **Tests end-to-end** automatisés (Playwright sur l'app lancée) pour sécuriser les
    montées de version de Streamlit et du composant canvas — le point le plus fragile
    de la stack (le composant d'origine est archivé, le fork peut prendre du retard).
