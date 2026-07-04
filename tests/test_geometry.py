import math

import pytest

from annotator import geometry

COLOR_MAP = {"#e6194b": "chat", "#3cb44b": "chien"}
IMG_W, IMG_H = 2000, 1500


def make_rect(**overrides):
    obj = {
        "type": "rect",
        "left": 10.0, "top": 20.0,
        "width": 100.0, "height": 50.0,
        "scaleX": 1.0, "scaleY": 1.0, "angle": 0.0,
        "stroke": "#e6194b",
    }
    obj.update(overrides)
    return obj


def test_rect_simple_avec_echelle_canvas():
    # canvas affiché à moitié de la taille d'origine -> scale = 2
    anns = geometry.parse_objects([make_rect()], 2.0, COLOR_MAP, IMG_W, IMG_H)
    assert len(anns) == 1
    ann = anns[0]
    assert ann["label"] == "chat"
    assert ann["type"] == "rectangle"
    assert ann["bbox"] == [20.0, 40.0, 200.0, 100.0]


def test_rect_redimensionne_via_transform():
    anns = geometry.parse_objects([make_rect(scaleX=2.0, scaleY=3.0)], 1.0, COLOR_MAP, IMG_W, IMG_H)
    assert anns[0]["bbox"] == [10.0, 20.0, 200.0, 150.0]


def test_rect_pivote_90_degres():
    # rotation de 90° autour de (left, top) : le rect part vers la gauche
    anns = geometry.parse_objects(
        [make_rect(left=500.0, top=100.0, angle=90.0)], 1.0, COLOR_MAP, IMG_W, IMG_H
    )
    x, y, w, h = anns[0]["bbox"]
    assert (x, y) == pytest.approx((450.0, 100.0), abs=0.01)
    assert (w, h) == pytest.approx((50.0, 100.0), abs=0.01)


def test_cercle_bbox():
    obj = {
        "type": "circle",
        "left": 100.0, "top": 200.0, "radius": 50.0,
        "scaleX": 1.0, "scaleY": 1.0, "angle": 0.0,
        "stroke": "#3cb44b",
    }
    anns = geometry.parse_objects([obj], 1.0, COLOR_MAP, IMG_W, IMG_H)
    ann = anns[0]
    assert ann["label"] == "chien"
    assert ann["bbox"] == pytest.approx([100.0, 200.0, 100.0, 100.0], abs=0.01)
    assert len(ann["points"]) == geometry.CIRCLE_SEGMENTS


def test_polygone_points_absolus():
    # polygone dessiné sans transformation : les points doivent ressortir tels quels
    pts = [{"x": 200.0, "y": 100.0}, {"x": 300.0, "y": 100.0}, {"x": 250.0, "y": 180.0}]
    obj = {
        "type": "polygon",
        "points": pts,
        "left": 200.0, "top": 100.0,
        "width": 100.0, "height": 80.0,
        "pathOffset": {"x": 250.0, "y": 140.0},
        "scaleX": 1.0, "scaleY": 1.0, "angle": 0.0,
        "stroke": "#e6194b",
    }
    anns = geometry.parse_objects([obj], 1.0, COLOR_MAP, IMG_W, IMG_H)
    assert anns[0]["points"] == [[200.0, 100.0], [300.0, 100.0], [250.0, 180.0]]


def test_dessin_libre_path():
    obj = {
        "type": "path",
        "path": [["M", 10.0, 10.0], ["Q", 15.0, 15.0, 20.0, 20.0], ["L", 30.0, 10.0]],
        "left": 10.0, "top": 10.0,
        "width": 20.0, "height": 10.0,
        "pathOffset": {"x": 20.0, "y": 15.0},
        "scaleX": 1.0, "scaleY": 1.0, "angle": 0.0,
        "stroke": "#e6194b",
        "fill": None,
    }
    anns = geometry.parse_objects([obj], 1.0, COLOR_MAP, IMG_W, IMG_H)
    assert anns[0]["type"] == "dessin libre"
    assert anns[0]["points"] == [[10.0, 10.0], [20.0, 20.0], [30.0, 10.0]]


def test_coordonnees_bornees_a_l_image():
    anns = geometry.parse_objects(
        [make_rect(left=-50.0, top=-30.0)], 1.0, COLOR_MAP, IMG_W, IMG_H
    )
    x, y, w, h = anns[0]["bbox"]
    assert x == 0.0 and y == 0.0
    assert w == 50.0 and h == 20.0


def test_forme_degenere_ignoree():
    anns = geometry.parse_objects(
        [make_rect(width=0.5, height=0.5)], 1.0, COLOR_MAP, IMG_W, IMG_H
    )
    assert anns == []


def test_couleur_inconnue_donne_label_inconnu():
    anns = geometry.parse_objects(
        [make_rect(stroke="#123456")], 1.0, COLOR_MAP, IMG_W, IMG_H
    )
    assert anns[0]["label"] == "inconnu"


def test_rescale_objet_fabric():
    obj = make_rect()
    out = geometry.rescale_fabric_object(obj, 2.0)
    assert out["left"] == 20.0 and out["top"] == 40.0
    assert out["scaleX"] == 2.0 and out["scaleY"] == 2.0
    assert out["width"] == 100.0  # inchangé, le scale s'en charge
    # l'objet d'origine n'est pas modifié
    assert obj["left"] == 10.0


def test_aire_polygone():
    carre = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert geometry.polygon_area(carre) == 100.0
