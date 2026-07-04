import io
import json
import zipfile
import xml.etree.ElementTree as ET

from annotator import exports

LABELS = [{"name": "chat", "color": "#e6194b"}, {"name": "chien", "color": "#3cb44b"}]

DATASET = [
    {
        "file_name": "photo1.jpg",
        "width": 1000,
        "height": 800,
        "annotations": [
            {
                "fabric_index": 0,
                "label": "chat",
                "type": "rectangle",
                "points": [[100, 100], [300, 100], [300, 200], [100, 200]],
                "bbox": [100, 100, 200, 100],
            },
            {
                "fabric_index": 1,
                "label": "chien",
                "type": "polygone",
                "points": [[10, 10], [110, 10], [60, 90]],
                "bbox": [10, 10, 100, 80],
            },
        ],
    },
]


def test_coco_structure():
    coco = exports.build_coco(DATASET, exports.category_names(DATASET, LABELS))
    assert [c["name"] for c in coco["categories"]] == ["chat", "chien"]
    assert len(coco["images"]) == 1
    assert len(coco["annotations"]) == 2
    ann = coco["annotations"][0]
    assert ann["bbox"] == [100, 100, 200, 100]
    assert ann["category_id"] == 1
    assert ann["area"] == 20000.0
    assert ann["segmentation"] == [[100, 100, 300, 100, 300, 200, 100, 200]]


def test_yolo_detection_normalise():
    lines = exports.yolo_detection_lines(DATASET[0], {"chat": 0, "chien": 1})
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0"
    assert float(cx) == 0.2      # (100 + 200/2) / 1000
    assert float(cy) == 0.1875   # (100 + 100/2) / 800
    assert float(w) == 0.2
    assert float(h) == 0.125


def test_yolo_segmentation_normalise():
    lines = exports.yolo_segmentation_lines(DATASET[0], {"chat": 0, "chien": 1})
    parts = lines[1].split()
    assert parts[0] == "1"
    assert len(parts) == 1 + 3 * 2  # classe + 3 points (x, y)
    assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])


def test_voc_xml():
    xml_bytes = exports.build_voc_xml(DATASET[0])
    root = ET.fromstring(xml_bytes)
    assert root.findtext("filename") == "photo1.jpg"
    objets = root.findall("object")
    assert len(objets) == 2
    bndbox = objets[0].find("bndbox")
    assert bndbox.findtext("xmin") == "100"
    assert bndbox.findtext("xmax") == "300"


def test_label_supprime_present_dans_categories():
    dataset = [dict(DATASET[0])]
    dataset[0] = json.loads(json.dumps(DATASET[0]))
    dataset[0]["annotations"][0]["label"] = "disparu"
    cats = exports.category_names(dataset, LABELS)
    assert cats == ["chat", "chien", "disparu"]


def test_zip_complet():
    data = exports.build_zip(DATASET, LABELS, exports.ALL_FORMATS)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(zf.namelist())
        assert "coco/annotations.json" in names
        assert "yolo/labels/photo1.txt" in names
        assert "yolo/classes.txt" in names
        assert "yolo/data.yaml" in names
        assert "yolo_seg/labels/photo1.txt" in names
        assert "voc/photo1.xml" in names
        assert "annotations.csv" in names
        csv_content = zf.read("annotations.csv").decode()
        assert "photo1.jpg" in csv_content and "chat" in csv_content
