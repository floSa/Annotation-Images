"""Persistance sur disque : images, labels et annotations.

Arborescence :
    data/images/          images du dataset (uploads copiés ici)
    data/annotations/     un JSON par image (état canvas + annotations en px d'origine)
    data/labels.json      liste des labels avec leur couleur
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
LABELS_FILE = DATA_DIR / "labels.json"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Palette de 20 couleurs bien distinctes ; chaque label reçoit une couleur unique,
# c'est elle qui relie une forme du canvas à son label.
PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]

DEFAULT_LABELS = [{"name": "objet", "color": PALETTE[0]}]


def ensure_dirs() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_labels() -> list[dict]:
    if LABELS_FILE.exists():
        return json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    return [dict(lab) for lab in DEFAULT_LABELS]


def save_labels(labels: list[dict]) -> None:
    ensure_dirs()
    LABELS_FILE.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")


def next_color(labels: list[dict]) -> str:
    used = {lab["color"] for lab in labels}
    for color in PALETTE:
        if color not in used:
            return color
    return PALETTE[len(labels) % len(PALETTE)]


def list_images() -> list[Path]:
    ensure_dirs()
    return sorted(
        (p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def annotation_path(image_name: str) -> Path:
    return ANNOTATIONS_DIR / f"{image_name}.json"


def load_annotation(image_name: str) -> dict | None:
    path = annotation_path(image_name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def save_annotation(image_name: str, payload: dict) -> None:
    ensure_dirs()
    annotation_path(image_name).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def annotated_names() -> set[str]:
    """Noms des images ayant au moins une annotation."""
    ensure_dirs()
    names = set()
    for path in ANNOTATIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("annotations"):
            names.add(path.name[: -len(".json")])
    return names


def collect_dataset() -> list[dict]:
    """Toutes les images annotées encore présentes sur disque, avec leurs annotations."""
    existing = {p.name for p in list_images()}
    dataset = []
    for path in sorted(ANNOTATIONS_DIR.glob("*.json"), key=lambda p: p.name.lower()):
        image_name = path.name[: -len(".json")]
        if image_name not in existing:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        info = data.get("image") or {}
        if not data.get("annotations"):
            continue
        dataset.append({
            "file_name": image_name,
            "width": info.get("width"),
            "height": info.get("height"),
            "annotations": data["annotations"],
        })
    return dataset
