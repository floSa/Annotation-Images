"""Conversion des objets fabric.js du canvas vers des annotations en pixels de l'image d'origine.

Le canvas affiche l'image redimensionnée (largeur d'affichage choisie dans l'UI) ;
toutes les coordonnées retournées ici sont exprimées dans le repère de l'image
d'origine, pour que les exports (COCO, YOLO, …) soient directement exploitables
par un entraînement.
"""

import json
import math

# Nombre de segments pour approximer un cercle/ellipse en polygone
CIRCLE_SEGMENTS = 24

# Taille minimale (en px image d'origine) sous laquelle une forme est ignorée
MIN_SIZE_PX = 1.0


def _rotate(x: float, y: float, cx: float, cy: float, angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    dx, dy = x - cx, y - cy
    return (
        cx + dx * math.cos(a) - dy * math.sin(a),
        cy + dx * math.sin(a) + dy * math.cos(a),
    )


def _transform(points_local: list[tuple[float, float]], obj: dict, scale: float) -> list[tuple[float, float]]:
    """Applique la transformation fabric (scale, rotation, translation) puis le
    facteur d'échelle canvas -> image d'origine.

    Les points locaux sont relatifs au coin haut-gauche de l'objet (originX/Y = left/top).
    """
    left = obj.get("left", 0.0)
    top = obj.get("top", 0.0)
    sx = obj.get("scaleX", 1.0)
    sy = obj.get("scaleY", 1.0)
    angle = obj.get("angle", 0.0)
    out = []
    for x, y in points_local:
        px, py = left + x * sx, top + y * sy
        if angle:
            px, py = _rotate(px, py, left, top, angle)
        out.append((px * scale, py * scale))
    return out


def _local_points_from_fabric_points(obj: dict) -> list[tuple[float, float]]:
    """Points d'un fabric.Polygon : stockés autour de pathOffset (centre du bbox)."""
    w = obj.get("width", 0.0)
    h = obj.get("height", 0.0)
    po = obj.get("pathOffset") or {}
    pox = po.get("x", w / 2)
    poy = po.get("y", h / 2)
    return [(p["x"] - pox + w / 2, p["y"] - poy + h / 2) for p in obj.get("points", [])]


def _local_points_from_path(obj: dict) -> list[tuple[float, float]]:
    """Points d'un fabric.Path (dessin libre) : on garde le point d'arrivée de chaque commande."""
    w = obj.get("width", 0.0)
    h = obj.get("height", 0.0)
    po = obj.get("pathOffset") or {}
    pox = po.get("x", w / 2)
    poy = po.get("y", h / 2)
    pts = []
    for cmd in obj.get("path", []):
        coords = [c for c in cmd[1:] if isinstance(c, (int, float))]
        if len(coords) >= 2:
            pts.append((coords[-2] - pox + w / 2, coords[-1] - poy + h / 2))
    return pts


def _object_points(obj: dict, scale: float) -> tuple[str, list[tuple[float, float]]] | None:
    """Retourne (forme, points en px image d'origine) ou None si type non géré."""
    obj_type = obj.get("type")

    if obj_type == "rect":
        w = obj.get("width", 0.0)
        h = obj.get("height", 0.0)
        local = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        return "rectangle", _transform(local, obj, scale)

    if obj_type == "circle":
        r = obj.get("radius", 0.0)
        local = [
            (r + r * math.cos(2 * math.pi * k / CIRCLE_SEGMENTS),
             r + r * math.sin(2 * math.pi * k / CIRCLE_SEGMENTS))
            for k in range(CIRCLE_SEGMENTS)
        ]
        return "cercle", _transform(local, obj, scale)

    if obj_type == "polygon":
        local = _local_points_from_fabric_points(obj)
        if len(local) < 3:
            return None
        return "polygone", _transform(local, obj, scale)

    if obj_type == "path":
        local = _local_points_from_path(obj)
        if len(local) < 3:
            return None
        return "dessin libre", _transform(local, obj, scale)

    return None


def parse_objects(
    objects: list[dict],
    scale: float,
    color_to_label: dict[str, str],
    img_w: int,
    img_h: int,
) -> list[dict]:
    """Convertit les objets fabric du canvas en annotations exploitables.

    Chaque annotation : {fabric_index, label, type, points, bbox} avec points et
    bbox ([x, y, w, h]) en pixels de l'image d'origine, bornés aux dimensions de l'image.
    """
    annotations = []
    for i, obj in enumerate(objects or []):
        parsed = _object_points(obj, scale)
        if parsed is None:
            continue
        shape, points = parsed

        points = [
            (min(max(x, 0.0), float(img_w)), min(max(y, 0.0), float(img_h)))
            for x, y in points
        ]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        if x_max - x_min < MIN_SIZE_PX or y_max - y_min < MIN_SIZE_PX:
            continue

        stroke = (obj.get("stroke") or "").lower()
        label = color_to_label.get(stroke, "inconnu")

        annotations.append({
            "fabric_index": i,
            "label": label,
            "type": shape,
            "points": [[round(x, 2), round(y, 2)] for x, y in points],
            "bbox": [
                round(x_min, 2),
                round(y_min, 2),
                round(x_max - x_min, 2),
                round(y_max - y_min, 2),
            ],
        })
    return annotations


def rescale_fabric_object(obj: dict, ratio: float) -> dict:
    """Adapte un objet fabric sauvegardé à une nouvelle largeur d'affichage du canvas."""
    out = json.loads(json.dumps(obj))
    out["left"] = out.get("left", 0.0) * ratio
    out["top"] = out.get("top", 0.0) * ratio
    out["scaleX"] = out.get("scaleX", 1.0) * ratio
    out["scaleY"] = out.get("scaleY", 1.0) * ratio
    return out


def polygon_area(points: list[list[float]]) -> float:
    """Aire d'un polygone (formule du lacet)."""
    if len(points) < 3:
        return 0.0
    s = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2
