"""Génération des exports d'annotations : COCO, YOLO (détection et segmentation),
Pascal VOC et CSV, empaquetés dans un ZIP téléchargeable.

Toutes les coordonnées d'entrée sont en pixels de l'image d'origine
(voir annotator.geometry) ; YOLO est normalisé en [0, 1].
"""

import csv
import io
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from annotator.geometry import polygon_area

FORMAT_COCO = "COCO"
FORMAT_YOLO_DET = "YOLO (détection)"
FORMAT_YOLO_SEG = "YOLO (segmentation)"
FORMAT_VOC = "Pascal VOC"
FORMAT_CSV = "CSV"

ALL_FORMATS = [FORMAT_COCO, FORMAT_YOLO_DET, FORMAT_YOLO_SEG, FORMAT_VOC, FORMAT_CSV]


def category_names(dataset: list[dict], labels: list[dict]) -> list[str]:
    """Labels déclarés, complétés par ceux rencontrés dans les annotations (ex. label supprimé)."""
    names = [lab["name"] for lab in labels]
    for item in dataset:
        for ann in item["annotations"]:
            if ann["label"] not in names:
                names.append(ann["label"])
    return names


def build_coco(dataset: list[dict], categories: list[str]) -> dict:
    cat_id = {name: i + 1 for i, name in enumerate(categories)}
    images, annotations = [], []
    ann_id = 1
    for img_id, item in enumerate(dataset, start=1):
        images.append({
            "id": img_id,
            "file_name": item["file_name"],
            "width": item["width"],
            "height": item["height"],
        })
        for ann in item["annotations"]:
            x, y, w, h = ann["bbox"]
            area = polygon_area(ann["points"]) or (w * h)
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id[ann["label"]],
                "bbox": [x, y, w, h],
                "area": round(area, 2),
                "segmentation": [[coord for point in ann["points"] for coord in point]],
                "iscrowd": 0,
            })
            ann_id += 1
    return {
        "info": {"description": "Export généré par Annotation_Images"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cat_id[n], "name": n, "supercategory": "none"} for n in categories],
    }


def _clamp01(v: float) -> float:
    return min(max(v, 0.0), 1.0)


def yolo_detection_lines(item: dict, cat_index: dict[str, int]) -> list[str]:
    w, h = item["width"], item["height"]
    lines = []
    for ann in item["annotations"]:
        x, y, bw, bh = ann["bbox"]
        cx = _clamp01((x + bw / 2) / w)
        cy = _clamp01((y + bh / 2) / h)
        nw = _clamp01(bw / w)
        nh = _clamp01(bh / h)
        lines.append(f"{cat_index[ann['label']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def yolo_segmentation_lines(item: dict, cat_index: dict[str, int]) -> list[str]:
    w, h = item["width"], item["height"]
    lines = []
    for ann in item["annotations"]:
        if len(ann["points"]) < 3:
            continue
        coords = " ".join(
            f"{_clamp01(px / w):.6f} {_clamp01(py / h):.6f}" for px, py in ann["points"]
        )
        lines.append(f"{cat_index[ann['label']]} {coords}")
    return lines


def yolo_data_yaml(categories: list[str]) -> str:
    names = ", ".join(f"'{n}'" for n in categories)
    return (
        "path: .\n"
        "train: images\n"
        "val: images\n"
        f"nc: {len(categories)}\n"
        f"names: [{names}]\n"
    )


def build_voc_xml(item: dict) -> bytes:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "images"
    ET.SubElement(root, "filename").text = item["file_name"]
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(item["width"])
    ET.SubElement(size, "height").text = str(item["height"])
    ET.SubElement(size, "depth").text = "3"
    ET.SubElement(root, "segmented").text = "0"
    for ann in item["annotations"]:
        x, y, w, h = ann["bbox"]
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = ann["label"]
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(int(round(x)))
        ET.SubElement(bndbox, "ymin").text = str(int(round(y)))
        ET.SubElement(bndbox, "xmax").text = str(int(round(x + w)))
        ET.SubElement(bndbox, "ymax").text = str(int(round(y + h)))
    tree = ET.ElementTree(root)
    ET.indent(tree)
    buf = io.BytesIO()
    tree.write(buf, encoding="utf-8", xml_declaration=True)
    return buf.getvalue()


def build_csv(dataset: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "image", "image_width", "image_height", "label", "shape",
        "xmin", "ymin", "xmax", "ymax", "points",
    ])
    for item in dataset:
        for ann in item["annotations"]:
            x, y, w, h = ann["bbox"]
            writer.writerow([
                item["file_name"], item["width"], item["height"],
                ann["label"], ann["type"],
                round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2),
                json.dumps(ann["points"]),
            ])
    return buf.getvalue()


def build_zip(
    dataset: list[dict],
    labels: list[dict],
    formats: list[str],
    images_dir: Path | None = None,
) -> bytes:
    categories = category_names(dataset, labels)
    cat_index = {name: i for i, name in enumerate(categories)}
    classes_txt = "\n".join(categories) + "\n"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if FORMAT_COCO in formats:
            zf.writestr(
                "coco/annotations.json",
                json.dumps(build_coco(dataset, categories), ensure_ascii=False, indent=2),
            )
        if FORMAT_YOLO_DET in formats:
            zf.writestr("yolo/classes.txt", classes_txt)
            zf.writestr("yolo/data.yaml", yolo_data_yaml(categories))
            for item in dataset:
                stem = Path(item["file_name"]).stem
                zf.writestr(
                    f"yolo/labels/{stem}.txt",
                    "\n".join(yolo_detection_lines(item, cat_index)) + "\n",
                )
        if FORMAT_YOLO_SEG in formats:
            zf.writestr("yolo_seg/classes.txt", classes_txt)
            zf.writestr("yolo_seg/data.yaml", yolo_data_yaml(categories))
            for item in dataset:
                stem = Path(item["file_name"]).stem
                zf.writestr(
                    f"yolo_seg/labels/{stem}.txt",
                    "\n".join(yolo_segmentation_lines(item, cat_index)) + "\n",
                )
        if FORMAT_VOC in formats:
            for item in dataset:
                stem = Path(item["file_name"]).stem
                zf.writestr(f"voc/{stem}.xml", build_voc_xml(item))
        if FORMAT_CSV in formats:
            zf.writestr("annotations.csv", build_csv(dataset))
        if images_dir is not None:
            for item in dataset:
                src = images_dir / item["file_name"]
                if src.exists():
                    zf.write(src, f"images/{item['file_name']}")
    return buf.getvalue()
