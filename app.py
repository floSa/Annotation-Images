"""Service d'annotation d'images — Streamlit.

Annotation multi-labels par rectangle, polygone, cercle ou dessin libre,
avec chevauchement libre des formes, sauvegarde automatique par image et
exports COCO / YOLO / Pascal VOC / CSV prêts pour l'entraînement.

Lancement : uv run streamlit run app.py
"""

import hashlib
import json

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

from annotator import exports, geometry, storage

st.set_page_config(page_title="Annotation d'images", page_icon="🖼️", layout="wide")

TOOLS = {
    "▭ Rectangle": "rect",
    "⬠ Polygone": "polygon",
    "◯ Cercle": "circle",
    "✏️ Dessin libre": "freedraw",
    "✥ Déplacer / modifier": "transform",
}

TOOL_HELP = {
    "rect": "Cliquer-glisser pour tracer un rectangle.",
    "polygon": "Clic gauche pour ajouter un point, **clic droit pour fermer** le polygone (double-clic : retirer le dernier point).",
    "circle": "Cliquer-glisser pour tracer un cercle.",
    "freedraw": "Maintenir le clic et dessiner le contour à main levée.",
    "transform": "Cliquer sur une forme pour la déplacer, la redimensionner ou la faire pivoter.",
}


def hex_to_rgba(hex_color: str, alpha: float = 0.25) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def fabric_hash(objects: list) -> str:
    return hashlib.md5(json.dumps(objects, sort_keys=True).encode()).hexdigest()


@st.cache_data(show_spinner=False)
def load_image(path_str: str, mtime: float) -> Image.Image:
    img = Image.open(path_str)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


# ------------------------------------------------------------------ état global
storage.ensure_dirs()

if "labels" not in st.session_state:
    st.session_state.labels = storage.load_labels()
if "img_idx" not in st.session_state:
    st.session_state.img_idx = 0
if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = {}
if "saved_hash" not in st.session_state:
    st.session_state.saved_hash = {}

labels = st.session_state.labels
label_names = [lab["name"] for lab in labels]
label_color = {lab["name"]: lab["color"] for lab in labels}
color_to_label = {lab["color"].lower(): lab["name"] for lab in labels}


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.title("🖼️ Annotation d'images")

    # ---- images
    st.header("Images")
    uploads = st.file_uploader(
        "Ajouter des images",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if uploads:
        added = 0
        for uf in uploads:
            dest = storage.IMAGES_DIR / uf.name
            if not dest.exists():
                dest.write_bytes(uf.getbuffer())
                added += 1
        if added:
            st.toast(f"{added} image(s) ajoutée(s)")

    image_paths = storage.list_images()
    image_names = [p.name for p in image_paths]

    if image_names:
        done = storage.annotated_names()
        st.progress(
            len(done & set(image_names)) / len(image_names),
            text=f"{len(done & set(image_names))}/{len(image_names)} images annotées",
        )

        col_prev, col_next = st.columns(2)
        if col_prev.button("⬅️ Précédente", use_container_width=True):
            st.session_state.img_idx = (st.session_state.img_idx - 1) % len(image_names)
        if col_next.button("Suivante ➡️", use_container_width=True):
            st.session_state.img_idx = (st.session_state.img_idx + 1) % len(image_names)

        st.session_state.img_idx = max(0, min(st.session_state.img_idx, len(image_names) - 1))
        selected = st.selectbox(
            "Image courante",
            range(len(image_names)),
            index=st.session_state.img_idx,
            format_func=lambda i: ("✅ " if image_names[i] in done else "▫️ ") + image_names[i],
            key=f"image_select_{st.session_state.img_idx}",
        )
        if selected != st.session_state.img_idx:
            st.session_state.img_idx = selected
            st.rerun()

    # ---- labels
    st.header("Labels")
    with st.form("add_label", clear_on_submit=True):
        col_input, col_btn = st.columns([3, 1])
        new_label = col_input.text_input("Nouveau label", label_visibility="collapsed",
                                         placeholder="Nouveau label…")
        submitted = col_btn.form_submit_button("➕", use_container_width=True)
    if submitted and new_label.strip():
        name = new_label.strip()
        if name in label_names:
            st.warning(f"Le label « {name} » existe déjà.")
        else:
            labels.append({"name": name, "color": storage.next_color(labels)})
            storage.save_labels(labels)
            st.rerun()

    for i, lab in enumerate(labels):
        col_chip, col_name, col_del = st.columns([1, 4, 1])
        col_chip.markdown(
            f"<div style='width:18px;height:18px;border-radius:4px;margin-top:6px;"
            f"background:{lab['color']}'></div>",
            unsafe_allow_html=True,
        )
        col_name.write(lab["name"])
        if col_del.button("🗑️", key=f"del_label_{lab['name']}", help=f"Supprimer « {lab['name']} »"):
            labels.pop(i)
            storage.save_labels(labels)
            st.rerun()

    active_label = None
    if label_names:
        active_label = st.selectbox("Label actif (formes à venir)", label_names)
        st.markdown(
            f"<span style='color:{label_color[active_label]}'>■</span> "
            f"les nouvelles formes porteront « **{active_label}** »",
            unsafe_allow_html=True,
        )

    # ---- outil
    st.header("Outil")
    tool_label = st.radio("Mode de dessin", list(TOOLS), label_visibility="collapsed")
    drawing_mode = TOOLS[tool_label]
    stroke_width = st.slider("Épaisseur du trait", 1, 8, 2)
    with st.expander("⚙️ Affichage"):
        canvas_width = st.slider("Largeur du canvas (px)", 480, 1400, 960, step=40)

    # ---- export
    st.header("Export")
    chosen_formats = st.multiselect(
        "Formats",
        exports.ALL_FORMATS,
        default=[exports.FORMAT_COCO, exports.FORMAT_YOLO_DET],
    )
    include_images = st.checkbox("Inclure les images dans le ZIP")
    if st.button("📦 Générer l'export", use_container_width=True, disabled=not chosen_formats):
        dataset = storage.collect_dataset()
        if not dataset:
            st.warning("Aucune annotation à exporter pour l'instant.")
        else:
            st.session_state.export_zip = exports.build_zip(
                dataset,
                labels,
                chosen_formats,
                images_dir=storage.IMAGES_DIR if include_images else None,
            )
            st.session_state.export_count = sum(len(d["annotations"]) for d in dataset)
    if st.session_state.get("export_zip"):
        st.download_button(
            f"⬇️ annotations.zip ({st.session_state.get('export_count', 0)} annotations)",
            st.session_state.export_zip,
            file_name="annotations.zip",
            mime="application/zip",
            use_container_width=True,
        )


# ------------------------------------------------------------------ zone principale
if not image_names:
    st.info("👈 Commencez par ajouter des images dans la barre latérale.")
    st.stop()

if not label_names:
    st.warning("👈 Ajoutez au moins un label avant d'annoter.")
    st.stop()

image_path = image_paths[st.session_state.img_idx]
image_name = image_path.name

img = load_image(str(image_path), image_path.stat().st_mtime)
orig_w, orig_h = img.size
disp_w = int(canvas_width)
disp_h = max(1, round(orig_h * disp_w / orig_w))
scale = orig_w / disp_w

saved = storage.load_annotation(image_name)
version = st.session_state.canvas_version.get(image_name, 0)

initial_drawing = None
if saved and saved.get("fabric"):
    fabric_objects = saved["fabric"]
    saved_dw = saved.get("display_width", disp_w)
    if saved_dw and saved_dw != disp_w:
        ratio = disp_w / saved_dw
        fabric_objects = [geometry.rescale_fabric_object(o, ratio) for o in fabric_objects]
    initial_drawing = {"version": "4.4.0", "objects": fabric_objects}
    if image_name not in st.session_state.saved_hash:
        st.session_state.saved_hash[image_name] = fabric_hash(fabric_objects)

st.subheader(image_name)
st.caption(f"{orig_w} × {orig_h} px — {TOOL_HELP[drawing_mode]}")

result = st_canvas(
    fill_color=hex_to_rgba(label_color[active_label]),
    stroke_width=stroke_width,
    stroke_color=label_color[active_label],
    background_image=img,
    update_streamlit=True,
    width=disp_w,
    height=disp_h,
    drawing_mode=drawing_mode,
    initial_drawing=initial_drawing,
    display_toolbar=True,
    key=f"canvas|{image_name}|{version}|{disp_w}",
)

# ---- sauvegarde automatique à chaque modification du canvas
if result is not None and result.json_data is not None:
    current_fabric = result.json_data.get("objects", [])
    current_hash = fabric_hash(current_fabric)
    if st.session_state.saved_hash.get(image_name) != current_hash:
        annotations = geometry.parse_objects(current_fabric, scale, color_to_label, orig_w, orig_h)
        storage.save_annotation(image_name, {
            "image": {"file_name": image_name, "width": orig_w, "height": orig_h},
            "display_width": disp_w,
            "fabric": current_fabric,
            "annotations": annotations,
        })
        st.session_state.saved_hash[image_name] = current_hash
else:
    current_fabric = (saved or {}).get("fabric", [])

annotations = geometry.parse_objects(current_fabric, scale, color_to_label, orig_w, orig_h)

# ---- récapitulatif par label
if annotations:
    counts: dict[str, int] = {}
    for ann in annotations:
        counts[ann["label"]] = counts.get(ann["label"], 0) + 1
    chips = " &nbsp; ".join(
        f"<span style='color:{label_color.get(name, '#999')}'>■</span> {name} × {n}"
        for name, n in sorted(counts.items())
    )
    st.markdown(f"**{len(annotations)} annotation(s)** — {chips}", unsafe_allow_html=True)

# ---- tableau des annotations : réassigner un label / supprimer
st.markdown("#### Annotations de cette image")
if not annotations:
    st.caption("Aucune annotation pour l'instant — dessinez sur l'image ci-dessus.")
else:
    rows = [
        {
            "n°": ann["fabric_index"] + 1,
            "label": ann["label"],
            "forme": ann["type"],
            "bbox (x, y, l, h)": " × ".join(str(int(v)) for v in ann["bbox"][2:])
                                 + f" @ ({int(ann['bbox'][0])}, {int(ann['bbox'][1])})",
            "supprimer": False,
        }
        for ann in annotations
    ]
    edited = st.data_editor(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
        column_config={
            "label": st.column_config.SelectboxColumn("label", options=label_names, required=True),
            "supprimer": st.column_config.CheckboxColumn("supprimer"),
        },
        disabled=["n°", "forme", "bbox (x, y, l, h)"],
        key=f"editor|{image_name}|{version}",
    )
    if st.button("✅ Appliquer les modifications du tableau"):
        new_fabric = json.loads(json.dumps(current_fabric))
        changed = False
        for row, ann in zip(edited.to_dict("records"), annotations):
            i = ann["fabric_index"]
            if row["supprimer"]:
                new_fabric[i] = None
                changed = True
            elif row["label"] != ann["label"] and row["label"] in label_color:
                color = label_color[row["label"]]
                new_fabric[i]["stroke"] = color
                if new_fabric[i].get("fill"):
                    new_fabric[i]["fill"] = hex_to_rgba(color)
                changed = True
        if changed:
            new_fabric = [obj for obj in new_fabric if obj is not None]
            new_annotations = geometry.parse_objects(new_fabric, scale, color_to_label, orig_w, orig_h)
            storage.save_annotation(image_name, {
                "image": {"file_name": image_name, "width": orig_w, "height": orig_h},
                "display_width": disp_w,
                "fabric": new_fabric,
                "annotations": new_annotations,
            })
            st.session_state.canvas_version[image_name] = version + 1
            st.session_state.saved_hash[image_name] = fabric_hash(new_fabric)
            st.rerun()
