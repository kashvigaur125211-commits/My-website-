"""Dataset discovery, validation, BrainWeb MINC slicing, and mask overlay engine.

All original research data on disk is preserved read-only.
Never invents pixel annotations; explicitly flags unlabelled datasets and user uploads.
"""
from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image

import anatomy_knowledge as ak
import config

_LOCK = threading.Lock()
_BRAINWEB_CACHE: dict[str, dict[str, Any]] = {}
_CATALOG_CACHE: dict[str, Any] | None = None


def _normalize_mri_volume(vol: np.ndarray) -> np.ndarray:
    """Normalize a 3D MRI volume into uint8 (0..255) using robust high percentile."""
    hi = float(np.percentile(vol, 99.6))
    lo = float(np.percentile(vol, 0.5))
    if hi <= lo:
        hi = float(vol.max())
        lo = float(vol.min())
    if hi <= lo:
        return np.zeros_like(vol, dtype=np.uint8)
    scaled = np.clip((vol - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def _load_brainweb_pair(case_key: str, mri_filename: str, label_filename: str) -> dict[str, Any]:
    """Load and validate a paired BrainWeb MRI volume + discrete label volume."""
    with _LOCK:
        if case_key in _BRAINWEB_CACHE:
            return _BRAINWEB_CACHE[case_key]

        mri_path = config.BRAINWEB_DIR / mri_filename
        lbl_path = config.BRAINWEB_DIR / label_filename
        if not mri_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(f"BrainWeb file missing: {mri_filename} or {label_filename}")

        mri_img = nib.load(str(mri_path))
        lbl_img = nib.load(str(lbl_path))

        mri_raw = np.asarray(mri_img.dataobj)
        lbl_raw = np.asarray(lbl_img.dataobj)

        if mri_raw.shape != lbl_raw.shape:
            raise ValueError(f"Shape mismatch between {mri_filename} {mri_raw.shape} and {label_filename} {lbl_raw.shape}")

        mri_u8 = _normalize_mri_volume(mri_raw)
        lbl_u8 = np.rint(lbl_raw).astype(np.uint8)
        zooms = tuple(float(z) for z in mri_img.header.get_zooms()[:3])

        unique_vals, counts = np.unique(lbl_u8, return_counts=True)
        voxel_totals = {int(v): int(c) for v, c in zip(unique_vals, counts)}

        # Precompute per-slice label presence & best representative slice for each label
        num_slices = int(mri_u8.shape[0])
        slice_labels: list[dict[int, int]] = []
        best_slice_for_label: dict[int, tuple[int, int]] = {}
        label_slices: dict[int, list[int]] = {}

        for z in range(num_slices):
            vals, cnts = np.unique(lbl_u8[z], return_counts=True)
            sl_dict: dict[int, int] = {}
            for v, c in zip(vals, cnts):
                vi, ci = int(v), int(c)
                if vi == 0:
                    continue
                sl_dict[vi] = ci
                label_slices.setdefault(vi, []).append(z)
                prev = best_slice_for_label.get(vi)
                if prev is None or ci > prev[1]:
                    best_slice_for_label[vi] = (z, ci)
            slice_labels.append(sl_dict)

        default_slice = best_slice_for_label[10][0] if 10 in best_slice_for_label else num_slices // 2

        entry = {
            "mri": mri_u8,
            "labels": lbl_u8,
            "shape": tuple(int(s) for s in mri_u8.shape),  # (z, y, x) = (181, 217, 181)
            "zooms": zooms,
            "num_slices": num_slices,
            "voxel_totals": voxel_totals,
            "slice_labels": slice_labels,
            "best_slice_for_label": {k: v[0] for k, v in best_slice_for_label.items()},
            "label_slices": label_slices,
            "default_slice": int(default_slice),
            "mri_filename": mri_filename,
            "label_filename": label_filename,
        }
        _BRAINWEB_CACHE[case_key] = entry
        return entry


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _detect_mask_bbox(binary_mask: np.ndarray) -> dict[str, int] | None:
    ys, xs = np.where(binary_mask)
    if len(xs) == 0:
        return None
    return {
        "xmin": int(xs.min()),
        "ymin": int(ys.min()),
        "xmax": int(xs.max()),
        "ymax": int(ys.max()),
    }


def _colorize_bus_uclm_mask(mask_arr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert BUS-UCLM RGB mask into RGBA overlay + verified pixel stats."""
    h, w = mask_arr.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if mask_arr.ndim == 2:
        fg = mask_arr > 127
        rgba[fg] = [231, 111, 103, 180]
        return rgba, {"pixel_count": int(fg.sum()), "classes": [{"name": "Lesion Mask", "color": "#E76F67", "pixels": int(fg.sum())}]}

    r = mask_arr[:, :, 0].astype(np.int16)
    g = mask_arr[:, :, 1].astype(np.int16)
    b = mask_arr[:, :, 2].astype(np.int16)

    green = (g > 150) & (r < 100) & (b < 100)
    red = (r > 150) & (g < 100) & (b < 100)
    other = ((r > 80) | (g > 80) | (b > 80)) & (~green) & (~red)

    classes = []
    if green.any():
        rgba[green] = [74, 186, 138, 175]  # Soft green (BUS-UCLM benign convention)
        classes.append({"name": "Green mask region (benign class)", "color": "#4ABA8A", "pixels": int(green.sum())})
    if red.any():
        rgba[red] = [231, 111, 103, 190]  # Coral accent (BUS-UCLM malignant convention)
        classes.append({"name": "Red mask region (malignant class)", "color": "#E76F67", "pixels": int(red.sum())})
    if other.any():
        rgba[other] = [120, 99, 199, 175]
        classes.append({"name": "Additional mask region", "color": "#7863C7", "pixels": int(other.sum())})

    total = int((green | red | other).sum())
    return rgba, {"pixel_count": total, "classes": classes}


def _build_catalog() -> dict[str, Any]:
    """Scan local dataset folders once, validate pairings, and return the case catalog."""
    cases: dict[str, dict[str, Any]] = {}
    dataset_status: list[dict[str, Any]] = []

    # 1. BrainWeb (Priority module — 3 paired volumes)
    bw_specs = [
        {
            "id": "brainweb:t2_msles2",
            "title": "Brain MRI — T2 Moderate MS Phantom",
            "short_title": "T2 MS Lesions",
            "mri_file": "brainweb_t2_msles2_1mm.mnc.gz",
            "label_file": "brainweb_msles2_labels_1mm.mnc.gz",
            "modality": "Brain MRI (T2-weighted)",
            "classification": "Simulated BrainWeb moderate multiple sclerosis (MS) anatomical phantom (label 10 = simulated MS lesions).",
            "limitations": "Published simulated MRI phantom (1 mm, 3% noise, 20% intensity nonuniformity), NOT a clinical patient scan. No tumor, hemorrhage, or clinical report is included.",
            "badge": "MS Phantom · Verified Labels 0–10",
            "priority": 1,
        },
        {
            "id": "brainweb:t1_normal",
            "title": "Brain MRI — T1 Normal Phantom",
            "short_title": "T1 Normal",
            "mri_file": "brainweb_t1_normal_1mm.mnc.gz",
            "label_file": "brainweb_normal_labels_1mm.mnc.gz",
            "modality": "Brain MRI (T1-weighted)",
            "classification": "Simulated BrainWeb normal ICBM brain phantom (tissue classes 0–9).",
            "limitations": "Published simulated MRI phantom, NOT a real patient scan. Discrete tissue labels do not identify every named brain lobe or substructure.",
            "badge": "Normal Phantom · Verified Labels 0–9",
            "priority": 2,
        },
        {
            "id": "brainweb:t2_normal",
            "title": "Brain MRI — T2 Normal Phantom",
            "short_title": "T2 Normal",
            "mri_file": "brainweb_t2_normal_1mm.mnc.gz",
            "label_file": "brainweb_normal_labels_1mm.mnc.gz",
            "modality": "Brain MRI (T2-weighted)",
            "classification": "Simulated BrainWeb normal ICBM brain phantom (tissue classes 0–9).",
            "limitations": "Separate simulated acquisition from the MS phantom — never mix labels between T2 normal and T2 MS cases.",
            "badge": "Normal Phantom · Verified Labels 0–9",
            "priority": 3,
        },
    ]
    bw_found = 0
    for spec in bw_specs:
        if (config.BRAINWEB_DIR / spec["mri_file"]).exists() and (config.BRAINWEB_DIR / spec["label_file"]).exists():
            bw_found += 1
            cases[spec["id"]] = {
                "id": spec["id"],
                "title": spec["title"],
                "short_title": spec["short_title"],
                "organ": "Brain",
                "dataset_key": "brainweb",
                "dataset_name": ak.DATASET_CITATIONS["brainweb"]["name"],
                "dataset_url": ak.DATASET_CITATIONS["brainweb"]["url"],
                "modality": spec["modality"],
                "filename": spec["mri_file"],
                "label_filename": spec["label_file"],
                "dimensions": "181 × 217 × 181 (1 mm isotropic)",
                "width": 181,
                "height": 217,
                "num_slices": 181,
                "default_slice": 90,
                "is_volumetric": True,
                "is_sequence": False,
                "has_mask": True,
                "mask_type": "brainweb_labels",
                "data_type": "synthetic_phantom",
                "external_ai_permitted": True,
                "permission_note": ak.DATASET_CITATIONS["brainweb"]["permission_note"],
                "classification": spec["classification"],
                "segmentation_status": f"Verified discrete voxel tissue-class map ({spec['label_file']}) aligned 1:1 with MRI grid.",
                "limitations": spec["limitations"],
                "badge": spec["badge"],
                "priority": spec["priority"],
            }
    dataset_status.append({
        "key": "brainweb",
        "name": "BrainWeb Normal & MS MRI",
        "available": bw_found > 0,
        "count": bw_found,
        "path": str(config.BRAINWEB_DIR),
        "external_ai_permitted": True,
        "note": f"{bw_found}/3 paired MINC volumes verified." if bw_found else "Folder not found.",
    })

    # 2. Kvasir-SEG (GI Endoscopy with verified polyp masks)
    ks_img_dir = config.KVASIR_SEG_DIR / "images"
    ks_msk_dir = config.KVASIR_SEG_DIR / "masks"
    ks_bbox_path = config.KVASIR_SEG_DIR / "kavsir_bboxes.json"
    ks_bboxes: dict[str, Any] = {}
    if ks_bbox_path.exists():
        try:
            ks_bboxes = json.loads(ks_bbox_path.read_text(encoding="utf-8"))
        except Exception:
            ks_bboxes = {}

    ks_count = 0
    if ks_img_dir.exists() and ks_msk_dir.exists():
        all_imgs = sorted([p for p in ks_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        ks_total = len(all_imgs)
        # Pick evenly spaced samples that have verified matching masks
        paired_imgs = [p for p in all_imgs if (ks_msk_dir / p.name).exists()]
        step = max(1, len(paired_imgs) // max(1, config.KVASIR_SEG_SAMPLE_LIMIT))
        selected = paired_imgs[::step][: config.KVASIR_SEG_SAMPLE_LIMIT]
        for idx, p in enumerate(selected):
            stem = p.stem
            mp = ks_msk_dir / p.name
            meta_bb = ks_bboxes.get(stem, {})
            w = int(meta_bb.get("width", 0))
            h = int(meta_bb.get("height", 0))
            if not (w and h):
                with Image.open(p) as im:
                    w, h = im.size
            cid = f"kvasir_seg:{stem}"
            cases[cid] = {
                "id": cid,
                "title": f"GI Endoscopy Polyp #{idx + 1} ({stem[:8]})",
                "short_title": f"Polyp #{idx + 1}",
                "organ": "GI Tract",
                "dataset_key": "kvasir_seg",
                "dataset_name": ak.DATASET_CITATIONS["kvasir_seg"]["name"],
                "dataset_url": ak.DATASET_CITATIONS["kvasir_seg"]["url"],
                "modality": "GI Endoscopy (RGB)",
                "filename": p.name,
                "image_path": str(p),
                "mask_path": str(mp),
                "bboxes": meta_bb.get("bbox", []),
                "dimensions": f"{w} × {h} px (RGB)",
                "width": w,
                "height": h,
                "num_slices": 1,
                "default_slice": 0,
                "is_volumetric": False,
                "is_sequence": False,
                "has_mask": True,
                "mask_type": "kvasir_seg_polyp",
                "data_type": "research_real_deidentified",
                "external_ai_permitted": False,
                "permission_note": ak.DATASET_CITATIONS["kvasir_seg"]["permission_note"],
                "classification": "Reference class: Colorectal Polyp (Kvasir-SEG).",
                "segmentation_status": f"Verified polyp segmentation mask paired with {p.name}.",
                "limitations": "De-identified real endoscopy research image. Pixel mask highlights polyp boundary only; image bytes stay local by default (metadata context sent to BIT).",
                "badge": "Verified Polyp Mask",
                "reference_card": ak.MODALITY_REFERENCE_CARDS["kvasir_seg"],
                "priority": 10 + idx,
            }
            ks_count += 1
        dataset_status.append({
            "key": "kvasir_seg",
            "name": "Kvasir-SEG (Polyp Masks)",
            "available": True,
            "count": ks_count,
            "total_on_disk": ks_total,
            "path": str(config.KVASIR_SEG_DIR),
            "external_ai_permitted": False,
            "note": f"Showing {ks_count} sampled verified pairs out of {ks_total} matched images.",
        })
    else:
        dataset_status.append({
            "key": "kvasir_seg",
            "name": "Kvasir-SEG (Polyp Masks)",
            "available": False,
            "count": 0,
            "path": str(config.KVASIR_SEG_DIR),
            "external_ai_permitted": False,
            "note": "Dataset folder not found.",
        })

    # 3. Kvasir v2 (Image-level reference classes only — NO pixel masks!)
    kv2_count = 0
    if config.KVASIR_V2_DIR.exists():
        for cls_name, cls_info in ak.KVASIR_V2_CLASSES.items():
            cls_dir = config.KVASIR_V2_DIR / cls_name
            if not cls_dir.exists():
                continue
            files = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            step = max(1, len(files) // max(1, config.KVASIR_V2_SAMPLES_PER_CLASS))
            for idx, p in enumerate(files[::step][: config.KVASIR_V2_SAMPLES_PER_CLASS]):
                cid = f"kvasir_v2:{cls_name}:{p.stem}"
                cases[cid] = {
                    "id": cid,
                    "title": f"Kvasir v2 — {cls_info['title']} #{idx + 1}",
                    "short_title": f"{cls_info['title']} #{idx + 1}",
                    "organ": "GI Tract",
                    "dataset_key": "kvasir_v2",
                    "dataset_name": ak.DATASET_CITATIONS["kvasir_v2"]["name"],
                    "dataset_url": ak.DATASET_CITATIONS["kvasir_v2"]["url"],
                    "modality": "GI Endoscopy (RGB, Class Label)",
                    "filename": p.name,
                    "image_path": str(p),
                    "mask_path": None,
                    "dimensions": "RGB Endoscopy Frame (loaded on demand)",
                    "width": 0,
                    "height": 0,
                    "num_slices": 1,
                    "default_slice": 0,
                    "is_volumetric": False,
                    "is_sequence": False,
                    "has_mask": False,
                    "mask_type": None,
                    "data_type": "research_real_deidentified",
                    "external_ai_permitted": False,
                    "permission_note": ak.DATASET_CITATIONS["kvasir_v2"]["permission_note"],
                    "classification": f"Image-level reference class: {cls_info['title']} ({cls_name}).",
                    "segmentation_status": "Verified pixel labels unavailable in Kvasir v2. Use manual region marking for educational notes.",
                    "limitations": "Provides whole-image class label only — no pixel segmentation mask. Image bytes kept local by default.",
                    "badge": "Class Only · No Mask",
                    "reference_card": {
                        "structure": cls_info["title"],
                        "location": cls_info["organ"],
                        "function": cls_info["function"],
                        "features": cls_info["summary"],
                        "conditions": cls_info["conditions"],
                    },
                    "priority": 40 + kv2_count,
                }
                kv2_count += 1
        dataset_status.append({
            "key": "kvasir_v2",
            "name": "Kvasir v2 (GI Classes)",
            "available": kv2_count > 0,
            "count": kv2_count,
            "path": str(config.KVASIR_V2_DIR),
            "external_ai_permitted": False,
            "note": f"Sampled {kv2_count} reference images across 8 GI classes (no pixel masks).",
        })
    else:
        dataset_status.append({
            "key": "kvasir_v2",
            "name": "Kvasir v2 (GI Classes)",
            "available": False,
            "count": 0,
            "path": str(config.KVASIR_V2_DIR),
            "external_ai_permitted": False,
            "note": "Dataset folder not found.",
        })

    # 4. C3VD trans_t1_a (Colon phantom walkthrough sequence — NOT disease ID)
    c3vd_frames = []
    if config.C3VD_DIR.exists():
        c3vd_frames = sorted([p for p in config.C3VD_DIR.iterdir() if p.name.endswith("_color.png")])
    if c3vd_frames:
        with Image.open(c3vd_frames[0]) as im0:
            cw, ch = im0.size
        cases["c3vd:trans_t1_a"] = {
            "id": "c3vd:trans_t1_a",
            "title": "Colon Phantom Sequence — C3VD (trans_t1_a)",
            "short_title": "C3VD Walkthrough",
            "organ": "GI Tract",
            "dataset_key": "c3vd",
            "dataset_name": ak.DATASET_CITATIONS["c3vd"]["name"],
            "dataset_url": ak.DATASET_CITATIONS["c3vd"]["url"],
            "modality": "Endoscopy Phantom Sequence (RGB)",
            "filename": c3vd_frames[0].name,
            "frame_paths": [str(p) for p in c3vd_frames],
            "dimensions": f"{cw} × {ch} px ({len(c3vd_frames)} frames)",
            "width": cw,
            "height": ch,
            "num_slices": len(c3vd_frames),
            "default_slice": 0,
            "is_volumetric": False,
            "is_sequence": True,
            "has_mask": False,
            "mask_type": None,
            "data_type": "synthetic_phantom",
            "external_ai_permitted": True,
            "permission_note": ak.DATASET_CITATIONS["c3vd"]["permission_note"],
            "classification": "Physical silicone colon model sequence for endoscopic camera walkthrough (NOT a disease dataset).",
            "segmentation_status": "No pathology or disease labels exist in C3VD trans_t1_a. Explore sequential colon folds or add manual notes.",
            "limitations": "Colon model sequence for anatomy walkthrough and navigation practice only — not disease identification.",
            "badge": f"Phantom · {len(c3vd_frames)} Frames",
            "reference_card": ak.MODALITY_REFERENCE_CARDS["c3vd"],
            "priority": 35,
        }
        dataset_status.append({
            "key": "c3vd",
            "name": "C3VD trans_t1_a (Colon Model)",
            "available": True,
            "count": len(c3vd_frames),
            "path": str(config.C3VD_DIR),
            "external_ai_permitted": True,
            "note": f"{len(c3vd_frames)} sequential phantom frames loaded for walkthrough.",
        })
    else:
        dataset_status.append({
            "key": "c3vd",
            "name": "C3VD trans_t1_a (Colon Model)",
            "available": False,
            "count": 0,
            "path": str(config.C3VD_DIR),
            "external_ai_permitted": True,
            "note": "Dataset folder not found.",
        })

    # 5. BUS-UCLM (Breast ultrasound + lesion masks)
    bu_img_dir = config.BUS_UCLM_DIR / "images"
    bu_msk_dir = config.BUS_UCLM_DIR / "masks"
    bu_count = 0
    if bu_img_dir.exists() and bu_msk_dir.exists():
        bu_all = sorted([p for p in bu_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
        bu_paired = [p for p in bu_all if (bu_msk_dir / p.name).exists()]
        # Scan up to 160 files quickly to ensure sampled cases include verified non-empty lesion masks
        non_empty_green: list[Path] = []
        non_empty_red: list[Path] = []
        for p in bu_paired[::2]:
            if len(non_empty_green) >= config.BUS_UCLM_SAMPLE_LIMIT // 2 + 4 and len(non_empty_red) >= config.BUS_UCLM_SAMPLE_LIMIT // 2:
                break
            arr = np.array(Image.open(bu_msk_dir / p.name))
            if arr.ndim == 3:
                has_red = bool(((arr[:, :, 0] > 150) & (arr[:, :, 1] < 100)).any())
                has_green = bool(((arr[:, :, 1] > 150) & (arr[:, :, 0] < 100)).any())
                if has_red and len(non_empty_red) < config.BUS_UCLM_SAMPLE_LIMIT // 2:
                    non_empty_red.append(p)
                elif has_green and len(non_empty_green) < config.BUS_UCLM_SAMPLE_LIMIT // 2 + 4:
                    non_empty_green.append(p)
        selected_bu = (non_empty_green + non_empty_red)[: config.BUS_UCLM_SAMPLE_LIMIT]
        if not selected_bu:
            selected_bu = bu_paired[: config.BUS_UCLM_SAMPLE_LIMIT]
        for idx, p in enumerate(selected_bu):
            mp = bu_msk_dir / p.name
            with Image.open(p) as im:
                bw, bh = im.size
            is_red = p in non_empty_red
            lbl_hint = "Malignant-class mask (red)" if is_red else "Benign-class mask (green)"
            cid = f"bus_uclm:{p.stem}"
            cases[cid] = {
                "id": cid,
                "title": f"Breast Ultrasound — {p.stem} ({'Red' if is_red else 'Green'})",
                "short_title": f"{p.stem} ({'Mal.' if is_red else 'Ben.'})",
                "organ": "Breast",
                "dataset_key": "bus_uclm",
                "dataset_name": ak.DATASET_CITATIONS["bus_uclm"]["name"],
                "dataset_url": ak.DATASET_CITATIONS["bus_uclm"]["url"],
                "modality": "Breast Ultrasound (B-mode)",
                "filename": p.name,
                "image_path": str(p),
                "mask_path": str(mp),
                "dimensions": f"{bw} × {bh} px",
                "width": bw,
                "height": bh,
                "num_slices": 1,
                "default_slice": 0,
                "is_volumetric": False,
                "is_sequence": False,
                "has_mask": True,
                "mask_type": "bus_uclm",
                "data_type": "research_real_deidentified",
                "external_ai_permitted": False,
                "permission_note": ak.DATASET_CITATIONS["bus_uclm"]["permission_note"],
                "classification": f"Breast ultrasound lesion segmentation reference — {lbl_hint} in BUS-UCLM mask.",
                "segmentation_status": f"Verified BUS-UCLM mask paired with {p.name}.",
                "limitations": "De-identified breast ultrasound research image. Image bytes stay local by default (metadata context sent to BIT). Educational only.",
                "badge": "Verified Lesion Mask",
                "reference_card": ak.MODALITY_REFERENCE_CARDS["bus_uclm"],
                "priority": 80 + idx,
            }
            bu_count += 1
        dataset_status.append({
            "key": "bus_uclm",
            "name": "BUS-UCLM (Breast Ultrasound)",
            "available": True,
            "count": bu_count,
            "total_on_disk": len(bu_paired),
            "path": str(config.BUS_UCLM_DIR),
            "external_ai_permitted": False,
            "note": f"Showing {bu_count} verified lesion-mask pairs out of {len(bu_paired)} matched frames.",
        })
    else:
        dataset_status.append({
            "key": "bus_uclm",
            "name": "BUS-UCLM (Breast Ultrasound)",
            "available": False,
            "count": 0,
            "path": str(config.BUS_UCLM_DIR),
            "external_ai_permitted": False,
            "note": "Dataset folder not found.",
        })

    # 6. sample_100 (Synthetic Chest X-ray nodule image + mask)
    s_count = 0
    if config.SAMPLE_100_DIR.exists():
        impl_files = sorted(config.SAMPLE_100_DIR.glob("*implanted.png"))
        paired = []
        for p in impl_files:
            base = p.name.replace("implanted.png", "")
            mp = config.SAMPLE_100_DIR / f"{base}mask.png"
            if mp.exists():
                paired.append((base, p, mp))
        step = max(1, len(paired) // max(1, config.SAMPLE_100_LIMIT))
        for idx, (base, p, mp) in enumerate(paired[::step][: config.SAMPLE_100_LIMIT]):
            with Image.open(p) as im:
                sw, sh = im.size
            cid = f"sample_100:{base}"
            cases[cid] = {
                "id": cid,
                "title": f"Chest X-Ray Synthetic Nodule — {base}",
                "short_title": f"CXR {base[-3:]}",
                "organ": "Chest",
                "dataset_key": "sample_100",
                "dataset_name": ak.DATASET_CITATIONS["sample_100"]["name"],
                "dataset_url": ak.DATASET_CITATIONS["sample_100"]["url"],
                "modality": "Chest X-Ray (Synthetic Nodule)",
                "filename": p.name,
                "image_path": str(p),
                "mask_path": str(mp),
                "dimensions": f"{sw} × {sh} px (Grayscale)",
                "width": sw,
                "height": sh,
                "num_slices": 1,
                "default_slice": 0,
                "is_volumetric": False,
                "is_sequence": False,
                "has_mask": True,
                "mask_type": "chest_nodule",
                "data_type": "synthetic_nodule",
                "external_ai_permitted": True,
                "permission_note": ak.DATASET_CITATIONS["sample_100"]["permission_note"],
                "classification": "Synthetic implanted pulmonary nodule example (sample_100 research sample).",
                "segmentation_status": f"Verified synthetic nodule mask paired with {p.name}.",
                "limitations": "Synthetic implanted lung nodule for educational localization training — not a clinical diagnosis or real patient pathology.",
                "badge": "Synthetic · Nodule Mask",
                "reference_card": ak.MODALITY_REFERENCE_CARDS["sample_100"],
                "priority": 100 + idx,
            }
            s_count += 1
        dataset_status.append({
            "key": "sample_100",
            "name": "sample_100 (Synthetic Chest X-Ray)",
            "available": True,
            "count": s_count,
            "total_on_disk": len(paired),
            "path": str(config.SAMPLE_100_DIR),
            "external_ai_permitted": True,
            "note": f"Showing {s_count} synthetic nodule image/mask pairs out of {len(paired)}.",
        })
    else:
        dataset_status.append({
            "key": "sample_100",
            "name": "sample_100 (Synthetic Chest X-Ray)",
            "available": False,
            "count": 0,
            "path": str(config.SAMPLE_100_DIR),
            "external_ai_permitted": True,
            "note": "Dataset folder not found.",
        })

    return {"cases": cases, "dataset_status": dataset_status}


def get_catalog(force_refresh: bool = False) -> dict[str, Any]:
    global _CATALOG_CACHE
    with _LOCK:
        if _CATALOG_CACHE is None or force_refresh:
            _CATALOG_CACHE = _build_catalog()
        return _CATALOG_CACHE


def public_case_summary(case: dict[str, Any]) -> dict[str, Any]:
    """Strip internal absolute filesystem paths before returning case metadata to the client."""
    hidden = {"image_path", "mask_path", "frame_paths", "stored_filename"}
    return {k: v for k, v in case.items() if k not in hidden}


def get_library_case(case_id: str) -> dict[str, Any] | None:
    return get_catalog()["cases"].get(case_id)


def get_brainweb_data(case_id: str) -> dict[str, Any]:
    case = get_library_case(case_id)
    if not case or case.get("dataset_key") != "brainweb":
        raise ValueError(f"Not a BrainWeb case: {case_id}")
    return _load_brainweb_pair(case_id, case["filename"], case["label_filename"])


def get_case_detail(case: dict[str, Any]) -> dict[str, Any]:
    """Enrich a case with BrainWeb slice stats & walkthrough labels when applicable."""
    out = public_case_summary(case)
    if case.get("dataset_key") == "brainweb":
        bw = get_brainweb_data(case["id"])
        out["default_slice"] = bw["default_slice"]
        out["num_slices"] = bw["num_slices"]
        out["dimensions"] = f"{bw['shape'][2]} × {bw['shape'][1]} × {bw['shape'][0]} ({bw['zooms'][0]:.1f} mm iso)"
        out["width"] = bw["shape"][2]
        out["height"] = bw["shape"][1]
        walkthrough_labels = []
        for lid, total in sorted(bw["voxel_totals"].items()):
            if lid == 0:
                continue
            info = ak.BRAINWEB_LABELS.get(lid)
            if not info:
                continue
            walkthrough_labels.append({
                "id": lid,
                "name": info["name"],
                "short_name": info["short_name"],
                "hex": info["hex"],
                "voxel_count": total,
                "best_slice": bw["best_slice_for_label"].get(lid, bw["default_slice"]),
                "slice_count": len(bw["label_slices"].get(lid, [])),
                "location": info["location"],
                "function": info["function"],
                "features": info["features"],
                "conditions": info["conditions"],
            })
        # Put MS lesion (10) first in walkthrough order so learners notice it immediately!
        walkthrough_labels.sort(key=lambda x: (0 if x["id"] == 10 else 1, x["id"]))
        out["label_catalog"] = walkthrough_labels
        out["ms_lesion_slices"] = bw["label_slices"].get(10, [])
    elif case.get("mask_type"):
        # Compute verified mask pixel stats for 2D cases
        mp = case.get("mask_path")
        if mp and Path(mp).exists():
            arr = np.array(Image.open(mp))
            if case["mask_type"] == "bus_uclm":
                _, stats = _colorize_bus_uclm_mask(arr)
                out["mask_stats"] = stats
            else:
                gray = arr.mean(axis=2) if arr.ndim == 3 else arr
                fg = gray > 127
                out["mask_stats"] = {
                    "pixel_count": int(fg.sum()),
                    "coverage_pct": round(100.0 * float(fg.sum()) / max(1, fg.size), 2),
                    "bbox": _detect_mask_bbox(fg),
                }
    return out


def render_case_image_bytes(case: dict[str, Any], slice_index: int = 0) -> tuple[bytes, str, int, int]:
    """Return (png/jpg_bytes, mimetype, width, height) for the selected case and slice."""
    dk = case.get("dataset_key")

    if dk == "brainweb":
        bw = get_brainweb_data(case["id"])
        z = max(0, min(bw["num_slices"] - 1, int(slice_index)))
        # Flip vertically so anterior faces top in standard axial radiological view
        sl = np.flipud(bw["mri"][z])
        img = Image.fromarray(sl, mode="L")
        return _png_bytes(img), "image/png", img.width, img.height

    if dk == "c3vd":
        frames = case["frame_paths"]
        idx = max(0, min(len(frames) - 1, int(slice_index)))
        with Image.open(frames[idx]) as im:
            rgb = im.convert("RGB")
            return _png_bytes(rgb), "image/png", rgb.width, rgb.height

    img_path = Path(case["image_path"])
    with Image.open(img_path) as im:
        w, h = im.size
        fmt = (im.format or "PNG").upper()
        if fmt in ("JPEG", "JPG"):
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=92)
            return buf.getvalue(), "image/jpeg", w, h
        mode = "L" if im.mode in ("L", "I;16", "I", "F") else "RGB"
        out_im = im.convert(mode)
        if im.mode in ("I;16", "I", "F"):
            arr = np.array(im, dtype=np.float32)
            hi = float(np.percentile(arr, 99.5))
            lo = float(np.percentile(arr, 0.5))
            arr = np.clip((arr - lo) / max(1e-5, hi - lo), 0, 1) * 255.0
            out_im = Image.fromarray(arr.astype(np.uint8), mode="L")
        return _png_bytes(out_im), "image/png", out_im.width, out_im.height


def render_ai_thumbnail_bytes(case: dict[str, Any], slice_index: int = 0, max_dim: int = 768) -> tuple[bytes, str]:
    """Return a compact RGB PNG suitable for sending to Gemma 4 (synthetic cases only)."""
    raw, _, _, _ = render_case_image_bytes(case, slice_index)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        if max(rgb.width, rgb.height) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return _png_bytes(rgb), "image/png"


def render_brainweb_label_index_png(case_id: str, slice_index: int) -> bytes:
    """Return raw 1-channel label IDs (0..10) as PNG for instant client hover/click hit-testing."""
    bw = get_brainweb_data(case_id)
    z = max(0, min(bw["num_slices"] - 1, int(slice_index)))
    lbl_slice = np.flipud(bw["labels"][z])
    img = Image.fromarray(lbl_slice, mode="L")
    return _png_bytes(img)


def render_case_mask_png(
    case: dict[str, Any],
    slice_index: int = 0,
    highlight_label: int | None = None,
) -> tuple[bytes, dict[str, Any]] | None:
    """Render verified RGBA overlay mask aligned pixel-for-pixel with the base image."""
    if not case.get("has_mask"):
        return None

    dk = case.get("dataset_key")
    if dk == "brainweb":
        bw = get_brainweb_data(case["id"])
        z = max(0, min(bw["num_slices"] - 1, int(slice_index)))
        lbl_slice = np.flipud(bw["labels"][z])
        h, w = lbl_slice.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        present = []
        for lid, info in ak.BRAINWEB_LABELS.items():
            if lid == 0:
                continue
            mask = lbl_slice == lid
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            if highlight_label is not None and lid == highlight_label:
                # Distinct coral highlight ring/fill for selected anatomy
                rgba[mask] = [231, 111, 103, 225]
            else:
                r, g, b = info["color"]
                alpha = 205 if lid == 10 else (150 if highlight_label is None else 75)
                rgba[mask] = [r, g, b, alpha]
            present.append({
                "id": lid,
                "name": info["name"],
                "short_name": info["short_name"],
                "hex": info["hex"],
                "pixel_count": cnt,
            })
        return _png_bytes(Image.fromarray(rgba, mode="RGBA")), {"present_labels": present, "slice_index": z}

    mp = case.get("mask_path")
    if not mp or not Path(mp).exists():
        return None

    mask_im = Image.open(mp)
    img_w, img_h = case.get("width", 0), case.get("height", 0)
    if (img_w and img_h) and mask_im.size != (img_w, img_h):
        # Flag misalignment explicitly rather than silently fabricating registration
        raise ValueError(f"Mask dimensions {mask_im.size} do not match image dimensions ({img_w}, {img_h}).")

    arr = np.array(mask_im)
    if case.get("mask_type") == "bus_uclm":
        rgba, stats = _colorize_bus_uclm_mask(arr)
        return _png_bytes(Image.fromarray(rgba, mode="RGBA")), stats

    gray = arr.mean(axis=2) if arr.ndim == 3 else arr
    fg = gray > 127
    h, w = fg.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Coral accent for verified polyp / synthetic chest nodule masks
    rgba[fg] = [231, 111, 103, 185]
    return _png_bytes(Image.fromarray(rgba, mode="RGBA")), {
        "pixel_count": int(fg.sum()),
        "coverage_pct": round(100.0 * float(fg.sum()) / max(1, fg.size), 2),
        "bbox": _detect_mask_bbox(fg),
    }


def get_slice_metadata(case: dict[str, Any], slice_index: int = 0) -> dict[str, Any]:
    """Return verified label presence and reference card metadata for a given slice."""
    dk = case.get("dataset_key")
    if dk == "brainweb":
        bw = get_brainweb_data(case["id"])
        z = max(0, min(bw["num_slices"] - 1, int(slice_index)))
        sl_counts = bw["slice_labels"][z]
        present = []
        for lid in sorted(sl_counts.keys()):
            info = ak.BRAINWEB_LABELS.get(lid)
            if not info:
                continue
            present.append({
                "id": lid,
                "name": info["name"],
                "short_name": info["short_name"],
                "hex": info["hex"],
                "pixel_count": sl_counts[lid],
                "total_voxels": bw["voxel_totals"].get(lid, 0),
                "location": info["location"],
                "function": info["function"],
                "features": info["features"],
                "conditions": info["conditions"],
            })
        present.sort(key=lambda x: (0 if x["id"] == 10 else 1, x["id"]))
        return {
            "slice_index": z,
            "num_slices": bw["num_slices"],
            "slice_label": f"Axial slice {z + 1} / {bw['num_slices']} (z = {z})",
            "present_labels": present,
            "has_ms_lesion": 10 in sl_counts,
        }

    if dk == "c3vd":
        frames = case["frame_paths"]
        idx = max(0, min(len(frames) - 1, int(slice_index)))
        return {
            "slice_index": idx,
            "num_slices": len(frames),
            "slice_label": f"Frame {idx + 1} / {len(frames)} ({Path(frames[idx]).name})",
            "present_labels": [],
            "has_ms_lesion": False,
        }

    return {
        "slice_index": 0,
        "num_slices": 1,
        "slice_label": "Single 2D image",
        "present_labels": [],
        "has_ms_lesion": False,
    }


def hittest_brainweb_pixel(case_id: str, slice_index: int, x: int, y: int) -> dict[str, Any]:
    """Return exact verified label info for pixel (x, y) in the displayed (flipped) axial slice."""
    bw = get_brainweb_data(case_id)
    z = max(0, min(bw["num_slices"] - 1, int(slice_index)))
    sl = np.flipud(bw["labels"][z])
    h, w = sl.shape
    if x < 0 or y < 0 or x >= w or y >= h:
        return {"label_id": 0, "info": ak.BRAINWEB_LABELS[0], "pixel_count": 0}
    lid = int(sl[y, x])
    info = ak.BRAINWEB_LABELS.get(lid, ak.BRAINWEB_LABELS[0])
    cnt = int((sl == lid).sum())
    return {
        "label_id": lid,
        "info": info,
        "pixel_count": cnt,
        "total_voxels": bw["voxel_totals"].get(lid, 0),
        "slice_index": z,
    }
