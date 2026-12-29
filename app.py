"""anotBLiss — Medical Imaging Education & Research Web Application.

Solo HACKCEMBER Hackathon project built from scratch with Flask, SQLite,
Pillow, NumPy, NiBabel, and official Google Gemma 4 multimodal AI.
"""
from __future__ import annotations

import functools
import io
import re
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import anatomy_knowledge as ak
import bit_assistant
import config
import datasets
import db
import summary_export

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["SESSION_COOKIE_HTTPONLY"] = config.SESSION_COOKIE_HTTPONLY
    app.config["SESSION_COOKIE_SAMESITE"] = config.SESSION_COOKIE_SAMESITE
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(seconds=config.PERMANENT_SESSION_LIFETIME_SECONDS)

    db.init_db()

    # ---- Helpers ----

    def current_user() -> dict[str, Any] | None:
        uid = session.get("user_id")
        if not uid:
            return None
        return db.get_user_by_id(int(uid))

    def login_required(view):
        @functools.wraps(view)
        def wrapped(*args, **kwargs):
            user = current_user()
            if not user:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Authentication required.", "error_code": "UNAUTHORIZED"}), 401
                return redirect(url_for("auth_page"))
            return view(*args, **kwargs)

        return wrapped

    def _build_user_upload_case(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "short_title": row["title"][:24],
            "organ": row["organ"],
            "dataset_key": "upload",
            "dataset_name": ak.DATASET_CITATIONS["upload"]["name"],
            "dataset_url": "",
            "modality": row["modality"],
            "filename": row["original_filename"],
            "image_path": str(config.UPLOAD_DIR / row["stored_filename"]),
            "mask_path": None,
            "dimensions": f"{row['width']} × {row['height']} px",
            "width": row["width"],
            "height": row["height"],
            "num_slices": 1,
            "default_slice": 0,
            "is_volumetric": False,
            "is_sequence": False,
            "has_mask": False,
            "mask_type": None,
            "is_user_upload": True,
            "data_type": "user_private_upload",
            "external_ai_permitted": False,
            "permission_note": ak.DATASET_CITATIONS["upload"]["permission_note"],
            "classification": "No verified reference class available (private uploaded image).",
            "segmentation_status": "Verified labels are unavailable for uploaded images. Explore freely or draw manual region notes.",
            "limitations": row.get("notes") or "Private user upload — no ground-truth annotations available. Image bytes are kept local and never sent to external APIs.",
            "badge": "Private Upload · Unlabelled",
            "created_at": row["created_at"],
            "priority": 200,
        }

    def resolve_case_for_user(case_id: str, user_id: int) -> dict[str, Any] | None:
        if case_id.startswith("upload:"):
            row = db.get_user_case(case_id, user_id)
            return _build_user_upload_case(row) if row else None
        return datasets.get_library_case(case_id)

    def safe_int(val: Any, default: int = 0) -> int:
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    # ---- Page Routes ----

    @app.route("/")
    def index():
        if current_user():
            return redirect(url_for("lab_page"))
        return redirect(url_for("auth_page"))

    @app.route("/auth")
    def auth_page():
        if current_user():
            return redirect(url_for("lab_page"))
        return render_template("auth.html")

    @app.route("/lab")
    @login_required
    def lab_page():
        user = current_user()
        return render_template(
            "lab.html",
            user=user,
            ai_configured=bit_assistant.is_api_key_configured(),
            primary_model=config.GEMMA_PRIMARY_MODEL,
            fallback_model=config.GEMMA_FALLBACK_MODEL,
        )

    # ---- Health Check ----

    @app.route("/api/health")
    def api_health():
        cat = datasets.get_catalog()
        return jsonify({
            "status": "ok",
            "app": "anotBLiss",
            "ai_configured": bit_assistant.is_api_key_configured(),
            "primary_model": config.GEMMA_PRIMARY_MODEL,
            "fallback_model": config.GEMMA_FALLBACK_MODEL,
            "datasets_available": sum(1 for d in cat["dataset_status"] if d["available"]),
            "datasets_total": len(cat["dataset_status"]),
        })

    # ---- Authentication API ----

    @app.route("/api/auth/register", methods=["POST"])
    def api_register():
        data = request.get_json(silent=True) or {}
        full_name = str(data.get("full_name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        institute = str(data.get("institute", "")).strip()
        password = str(data.get("password", ""))
        confirm_password = str(data.get("confirm_password", ""))
        disclaimer_accepted = bool(data.get("disclaimer_accepted", False))

        errors: dict[str, str] = {}
        if len(full_name) < 2:
            errors["full_name"] = "Please enter your full name (at least 2 characters)."
        if not EMAIL_RE.match(email):
            errors["email"] = "Please enter a valid email address."
        if len(institute) < 2:
            errors["institute"] = "Please enter your institute or organization name."
        if len(password) < 8:
            errors["password"] = "Password must be at least 8 characters long."
        if password != confirm_password:
            errors["confirm_password"] = "Passwords do not match."
        if not disclaimer_accepted:
            errors["disclaimer_accepted"] = "Please accept the research & education disclaimer to continue."

        if errors:
            return jsonify({"error": "Please review the highlighted fields.", "fields": errors}), 400

        if db.get_user_by_email(email):
            return jsonify({
                "error": "An account with this email already exists. Please sign in instead.",
                "fields": {"email": "This email is already registered."},
            }), 409

        pw_hash = generate_password_hash(password)
        user = db.create_user(full_name, email, institute, pw_hash)

        session.clear()
        session.permanent = True
        session["user_id"] = user["id"]
        return jsonify({"user": user, "redirect": url_for("lab_page")}), 201

    @app.route("/api/auth/login", methods=["POST"])
    def api_login():
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))

        if not EMAIL_RE.match(email) or not password:
            return jsonify({"error": "Enter your valid email address and password."}), 400

        user_row = db.get_user_by_email(email)
        if not user_row or not check_password_hash(user_row["password_hash"], password):
            return jsonify({"error": "Invalid email address or password."}), 401

        session.clear()
        session.permanent = True
        session["user_id"] = user_row["id"]
        safe_user = {
            "id": user_row["id"],
            "full_name": user_row["full_name"],
            "email": user_row["email"],
            "institute": user_row["institute"],
        }
        return jsonify({"user": safe_user, "redirect": url_for("lab_page")})

    @app.route("/api/auth/logout", methods=["POST"])
    def api_logout():
        session.clear()
        return jsonify({"ok": True, "redirect": url_for("auth_page")})

    @app.route("/api/auth/me")
    @login_required
    def api_me():
        return jsonify({"user": current_user()})

    # ---- Cases & Datasets API ----

    @app.route("/api/cases")
    @login_required
    def api_list_cases():
        user = current_user()
        cat = datasets.get_catalog()
        lib_cases = sorted(
            [datasets.public_case_summary(c) for c in cat["cases"].values()],
            key=lambda x: (x.get("priority", 999), x.get("title", "")),
        )
        uploads = [datasets.public_case_summary(_build_user_upload_case(r)) for r in db.list_user_cases(user["id"])]
        organs = ["All", "Brain", "GI Tract", "Breast", "Chest", "My Uploads"]
        return jsonify({
            "cases": lib_cases + uploads,
            "organs": organs,
            "datasets": cat["dataset_status"],
            "ai_status": {
                "configured": bit_assistant.is_api_key_configured(),
                "primary_model": config.GEMMA_PRIMARY_MODEL,
                "fallback_model": config.GEMMA_FALLBACK_MODEL,
            },
        })

    @app.route("/api/cases/<path:case_id>")
    @login_required
    def api_get_case(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case:
            return jsonify({"error": "Case not found or access denied."}), 404
        try:
            detail = datasets.get_case_detail(case)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:
            return jsonify({"error": f"Unable to inspect case data: {exc}"}), 500

        default_sl = detail.get("default_slice", 0)
        slice_meta = datasets.get_slice_metadata(case, default_sl)
        annotations = db.list_manual_annotations(user["id"], case_id)
        history = db.list_chat_messages(user["id"], case_id)

        return jsonify({
            "case": detail,
            "slice": slice_meta,
            "manual_annotations": annotations,
            "chat_history": history,
        })

    @app.route("/api/cases/<path:case_id>/image")
    @login_required
    def api_case_image(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case:
            abort(404)
        slice_idx = safe_int(request.args.get("slice", 0), 0)
        try:
            img_bytes, mimetype, _, _ = datasets.render_case_image_bytes(case, slice_idx)
        except FileNotFoundError:
            abort(404)
        resp = Response(img_bytes, mimetype=mimetype)
        resp.headers["Cache-Control"] = "private, max-age=120"
        return resp

    @app.route("/api/cases/<path:case_id>/mask")
    @login_required
    def api_case_mask(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case or not case.get("has_mask"):
            abort(404)
        slice_idx = safe_int(request.args.get("slice", 0), 0)
        hl_raw = request.args.get("highlight")
        hl = safe_int(hl_raw, -1) if hl_raw not in (None, "") else None
        if hl == -1:
            hl = None
        try:
            rendered = datasets.render_case_mask_png(case, slice_idx, highlight_label=hl)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 422
        if rendered is None:
            abort(404)
        mask_bytes, _ = rendered
        resp = Response(mask_bytes, mimetype="image/png")
        resp.headers["Cache-Control"] = "private, max-age=60"
        return resp

    @app.route("/api/cases/<path:case_id>/labelmap")
    @login_required
    def api_case_labelmap(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case or case.get("dataset_key") != "brainweb":
            abort(404)
        slice_idx = safe_int(request.args.get("slice", 0), 0)
        png_bytes = datasets.render_brainweb_label_index_png(case_id, slice_idx)
        resp = Response(png_bytes, mimetype="image/png")
        resp.headers["Cache-Control"] = "private, max-age=120"
        return resp

    @app.route("/api/cases/<path:case_id>/slice")
    @login_required
    def api_case_slice_meta(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case:
            return jsonify({"error": "Case not found."}), 404
        slice_idx = safe_int(request.args.get("index", 0), 0)
        meta = datasets.get_slice_metadata(case, slice_idx)
        db.save_study_progress(user["id"], case_id, meta["slice_index"])
        return jsonify(meta)

    @app.route("/api/cases/<path:case_id>/hittest")
    @login_required
    def api_case_hittest(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case or case.get("dataset_key") != "brainweb":
            return jsonify({"error": "Pixel hit-testing is only available for verified volumetric label maps."}), 404
        slice_idx = safe_int(request.args.get("slice", 0), 0)
        x = safe_int(request.args.get("x", -1), -1)
        y = safe_int(request.args.get("y", -1), -1)
        hit = datasets.hittest_brainweb_pixel(case_id, slice_idx, x, y)
        return jsonify(hit)

    # ---- Private Upload Management ----

    @app.route("/api/cases/upload", methods=["POST"])
    @login_required
    def api_upload_case():
        user = current_user()
        if "file" not in request.files:
            return jsonify({"error": "No image file provided."}), 400
        f = request.files["file"]
        if not f or not f.filename:
            return jsonify({"error": "Please select an image file."}), 400

        safe_orig = secure_filename(f.filename) or "uploaded_image.png"
        ext = safe_orig.rsplit(".", 1)[-1].lower() if "." in safe_orig else ""
        if ext not in config.ALLOWED_IMAGE_EXTENSIONS:
            return jsonify({
                "error": f"Unsupported file format (.{ext}). Upload PNG, JPG, JPEG, WebP, BMP, or TIFF.",
            }), 400

        raw_bytes = f.read()
        if not raw_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400

        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.load()
                width, height = im.size
                if width < 16 or height < 16 or width > 8000 or height > 8000:
                    return jsonify({"error": "Image dimensions must be between 16×16 and 8000×8000 pixels."}), 400
                # Re-encode cleanly as PNG to strip metadata/EXIF (extra privacy safeguard!)
                case_uid = uuid.uuid4().hex[:12]
                case_id = f"upload:{case_uid}"
                stored_name = f"u{user['id']}_{case_uid}.png"
                dest = config.UPLOAD_DIR / stored_name
                if im.mode in ("I;16", "I", "F"):
                    import numpy as np
                    arr = np.array(im, dtype=np.float32)
                    lo, hi = float(arr.min()), float(arr.max())
                    scaled = ((arr - lo) / max(1e-5, hi - lo) * 255.0).astype(np.uint8)
                    clean_im = Image.fromarray(scaled, mode="L")
                elif im.mode == "L":
                    clean_im = im.copy()
                else:
                    clean_im = im.convert("RGB")
                clean_im.save(dest, format="PNG")
        except (UnidentifiedImageError, OSError):
            return jsonify({"error": "The uploaded file is not a valid readable image."}), 400

        title = str(request.form.get("title", "")).strip() or Path(safe_orig).stem.replace("_", " ").replace("-", " ")[:80]
        organ = str(request.form.get("organ", "Other")).strip()[:40] or "Other"
        modality = str(request.form.get("modality", "Uploaded Image (Unlabelled)")).strip()[:60]
        notes = str(request.form.get("notes", "")).strip()[:500]

        row = db.create_user_case(
            case_id=case_id,
            user_id=user["id"],
            title=title,
            organ=organ,
            modality=modality,
            original_filename=safe_orig,
            stored_filename=stored_name,
            width=width,
            height=height,
            notes=notes,
        )
        return jsonify({
            "case": datasets.public_case_summary(_build_user_upload_case(row)),
            "message": "Image uploaded privately (EXIF metadata stripped). Verified pixel labels are unavailable; you can add manual annotations.",
        }), 201

    @app.route("/api/cases/<path:case_id>", methods=["DELETE"])
    @login_required
    def api_delete_upload(case_id: str):
        user = current_user()
        if not case_id.startswith("upload:"):
            return jsonify({"error": "Only private user uploads can be deleted."}), 403
        removed = db.delete_user_case(case_id, user["id"])
        if not removed:
            return jsonify({"error": "Case not found or access denied."}), 404
        stored = config.UPLOAD_DIR / removed["stored_filename"]
        if stored.exists():
            stored.unlink(missing_ok=True)
        return jsonify({"ok": True})

    # ---- Manual Region Annotations (Per-User) ----

    @app.route("/api/cases/<path:case_id>/annotations", methods=["GET"])
    @login_required
    def api_list_annotations(case_id: str):
        user = current_user()
        if not resolve_case_for_user(case_id, user["id"]):
            return jsonify({"error": "Case not found."}), 404
        return jsonify({"annotations": db.list_manual_annotations(user["id"], case_id)})

    @app.route("/api/cases/<path:case_id>/annotations", methods=["POST"])
    @login_required
    def api_add_annotation(case_id: str):
        user = current_user()
        if not resolve_case_for_user(case_id, user["id"]):
            return jsonify({"error": "Case not found."}), 404
        data = request.get_json(silent=True) or {}
        label = str(data.get("label", "")).strip()[:80]
        note = str(data.get("note", "")).strip()[:400]
        shape_type = str(data.get("shape_type", "pin")).strip()
        if shape_type not in ("pin", "rect"):
            return jsonify({"error": "Invalid annotation shape."}), 400
        if not label:
            return jsonify({"error": "Please enter a short label for your manual mark."}), 400
        coords = data.get("coords") or {}
        slice_idx = safe_int(data.get("slice_index", 0), 0)
        color = str(data.get("color", "#E76F67")).strip()
        if not re.match(r"^#[0-9A-Fa-f]{6}$", color):
            color = "#E76F67"

        ann = db.add_manual_annotation(user["id"], case_id, slice_idx, shape_type, coords, label, note, color)
        return jsonify({"annotation": ann}), 201

    @app.route("/api/annotations/<int:annotation_id>", methods=["DELETE"])
    @login_required
    def api_delete_annotation(annotation_id: int):
        user = current_user()
        ok = db.delete_manual_annotation(user["id"], annotation_id)
        if not ok:
            return jsonify({"error": "Annotation not found."}), 404
        return jsonify({"ok": True})

    # ---- BIT (Google Gemma 4) Assistant API ----

    @app.route("/api/bit/ask", methods=["POST"])
    @login_required
    def api_bit_ask():
        user = current_user()
        data = request.get_json(silent=True) or {}
        case_id = str(data.get("case_id", "")).strip()
        question = str(data.get("question", "")).strip()
        slice_idx = safe_int(data.get("slice_index", 0), 0)
        selected_label_id = data.get("selected_label_id")

        case = resolve_case_for_user(case_id, user["id"])
        if not case:
            return jsonify({"error": "Case not found or access denied.", "error_code": "NOT_FOUND"}), 404

        slice_meta = datasets.get_slice_metadata(case, slice_idx)
        manual = db.list_manual_annotations(user["id"], case_id, slice_idx)
        recent_history = db.list_chat_messages(user["id"], case_id, limit=20)

        selected_structure = None
        if selected_label_id is not None and case.get("dataset_key") == "brainweb":
            selected_structure = ak.BRAINWEB_LABELS.get(safe_int(selected_label_id, -1))
        elif case.get("reference_card"):
            rc = case["reference_card"]
            selected_structure = {
                "name": rc.get("structure"),
                "location": rc.get("location"),
                "features": rc.get("features"),
            }

        case_context = {
            "title": case.get("title"),
            "organ": case.get("organ"),
            "modality": case.get("modality"),
            "dataset_name": case.get("dataset_name"),
            "data_type": case.get("data_type"),
            "dimensions": case.get("dimensions"),
            "slice_label": slice_meta.get("slice_label"),
            "classification_summary": case.get("classification"),
            "segmentation_status": case.get("segmentation_status"),
            "present_labels": slice_meta.get("present_labels", []),
            "selected_structure": selected_structure,
            "manual_annotations": manual,
            "limitations": case.get("limitations"),
        }

        # Strict privacy gate: only send image bytes for approved synthetic/non-identifiable teaching data
        img_bytes = None
        img_mime = "image/png"
        if case.get("external_ai_permitted") is True:
            img_bytes, img_mime = datasets.render_ai_thumbnail_bytes(case, slice_idx, max_dim=768)

        try:
            result = bit_assistant.ask_bit(
                question=question,
                case_context=case_context,
                recent_history=recent_history,
                image_bytes=img_bytes,
                image_mime=img_mime,
            )
        except bit_assistant.BitError as exc:
            return jsonify(exc.to_dict()), exc.http_status

        user_msg = db.add_chat_message(user["id"], case_id, slice_idx, "user", question, image_sent=result["image_sent"])
        asst_msg = db.add_chat_message(
            user["id"],
            case_id,
            slice_idx,
            "assistant",
            result["answer"],
            model_used=result["model_used"],
            image_sent=result["image_sent"],
        )
        return jsonify({
            "user_message": user_msg,
            "assistant_message": asst_msg,
            "model_used": result["model_used"],
            "used_fallback": result["used_fallback"],
            "attempts": result["attempts"],
            "image_sent": result["image_sent"],
        })

    @app.route("/api/bit/history/<path:case_id>", methods=["DELETE"])
    @login_required
    def api_bit_clear_history(case_id: str):
        user = current_user()
        if not resolve_case_for_user(case_id, user["id"]):
            return jsonify({"error": "Case not found."}), 404
        db.clear_chat_messages(user["id"], case_id)
        return jsonify({"ok": True})

    # ---- Summary Export ----

    @app.route("/api/cases/<path:case_id>/summary")
    @login_required
    def api_export_summary(case_id: str):
        user = current_user()
        case = resolve_case_for_user(case_id, user["id"])
        if not case:
            return jsonify({"error": "Case not found or access denied."}), 404
        slice_idx = safe_int(request.args.get("slice", 0), 0)
        fmt = str(request.args.get("format", "html")).lower()
        slice_meta = datasets.get_slice_metadata(case, slice_idx)
        manual = db.list_manual_annotations(user["id"], case_id)
        chat = db.list_chat_messages(user["id"], case_id)
        payload = summary_export.build_summary_payload(user, datasets.public_case_summary(case), slice_meta, manual, chat)

        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", case_id).strip("_")[:48]
        if fmt == "json":
            content = summary_export.render_summary_json(payload)
            return Response(
                content,
                mimetype="application/json",
                headers={"Content-Disposition": f'attachment; filename="anotBLiss_{safe_slug}_summary.json"'},
            )
        content = summary_export.render_summary_html(payload)
        return Response(
            content,
            mimetype="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="anotBLiss_{safe_slug}_summary.html"'},
        )

    @app.errorhandler(413)
    def file_too_large(_err):
        return jsonify({"error": f"Uploaded file exceeds the {config.MAX_UPLOAD_MB} MB limit."}), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
