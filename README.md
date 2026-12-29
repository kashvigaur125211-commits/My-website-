# anotBLiss

**Explore. Annotate. Understand.**

A bright, modern medical imaging education and research web application built from scratch for HACKCEMBER using **Python Flask**, **SQLite**, **Pillow**, **NumPy**, **NiBabel**, and **official Google Gemma 4** (`gemma-4-26b-a4b-it` with fallback `gemma-4-31b-it`).

> **Educational & Research Notice:** anotBLiss is strictly non-clinical. It does not diagnose disease, prescribe treatment, or replace qualified clinical judgment. Never upload patient-identifying details.

## Key Features

- **Access Portal (`/auth`):** Split-screen registration and sign-in with hashed passwords (`werkzeug.security`), protected routes, disclaimer acceptance, password visibility toggles, and per-user case privacy.
- **Interactive Imaging Lab (`/lab`):** Three-area workspace (Organ/Case Library · Central Multi-Slice Viewer · Collapsible BIT Assistant).
- **BrainWeb MRI Module (Priority):** Loads original MINC volumes (`brainweb_t2_msles2_1mm.mnc.gz`, `brainweb_t1_normal_1mm.mnc.gz`, `brainweb_t2_normal_1mm.mnc.gz`) with matched label volumes (`0–9` normal, `0–10` with 3,512 simulated MS lesion voxels), 181-slice axial navigation, pixel-aligned overlays, hover tooltips, clickable structure reference cards, and sequential **Start Organ Walkthrough**.
- **Additional Modalities:** Kvasir-SEG (matched GI polyp masks), Kvasir v2 (8 image-level GI classes, no masks), C3VD `trans_t1_a` (61-frame colon phantom walkthrough), BUS-UCLM (breast ultrasound masks), and `sample_100` (synthetic chest X-ray nodule pairs).
- **Private Drag-and-Drop Uploads:** Validates image type/dimensions, strips EXIF metadata by re-encoding to PNG, keeps uploads strictly private to your account, and explicitly flags verified labels as unavailable while enabling manual learner pins.
- **Explicit Concept Separation:** Visually separates **Classification** (reference class), **Segmentation** (verified mask vs. manual note vs. unavailable), and **AI Explanation** (Gemma 4 educational text).
- **BIT AI Assistant (Gemma 4 Only):** Uses `gemma-4-26b-a4b-it` with bounded retries and one-time fallback to `gemma-4-31b-it` on HTTP 503. Distinguishes 503, missing API key, auth, quota, timeout, and network errors cleanly. Approved synthetic/phantom scans attach image + metadata; real clinical research images and private uploads keep image bytes local by default.
- **Teaching Summary Export:** Downloadable printable **HTML** and structured **JSON** educational summaries.

## Quick Start (Windows PowerShell)

1. Open PowerShell inside the `anotbliss` folder:
   ```powershell
   cd "C:\Users\kashv\OneDrive\Desktop\hackathon 29th\anotbliss"
   ```
2. Install dependencies (if not already installed):
   ```powershell
   python3 -m pip install -r requirements.txt
   ```
3. *(Optional, for live BIT Gemma 4 responses)* Copy `.env.example` to `.env` and set your key locally:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Set `GEMINI_API_KEY=...` (never commit `.env` or share your key).
4. Run the app:
   ```powershell
   python3 app.py
   ```
5. Open in your browser:
   **http://127.0.0.1:5000**

## Dataset Paths

By default, `DATASET_ROOT` points to the parent directory of `anotbliss/` (`C:\Users\kashv\OneDrive\Desktop\hackathon 29th`). Datasets are read read-only and excluded from Git via `.gitignore`. You can override `DATASET_ROOT` or individual folder paths in `.env`.

| Dataset | Role | External AI Image Policy |
| --- | --- | --- |
| BrainWeb Normal & MS | Simulated brain MRI + verified labels `0–10` | Approved (synthetic phantom) |
| `sample_100` | Synthetic chest X-ray nodule + mask | Approved (synthetic) |
| C3VD `trans_t1_a` | 61-frame colon phantom walkthrough | Approved (phantom) |
| Kvasir-SEG | GI endoscopy + verified polyp masks | Kept local (metadata only) |
| Kvasir v2 | 8 GI reference classes (no masks) | Kept local (metadata only) |
| BUS-UCLM | Breast ultrasound + lesion masks | Kept local (metadata only) |
| Private Uploads | User-supplied unlabelled images | Kept local (metadata only) |

## Dataset Citations

- BrainWeb: McGill University Simulated Brain Database — https://brainweb.bic.mni.mcgill.ca/brainweb/#references
- Kvasir v2 / Kvasir-SEG: Simula Research Laboratory — https://datasets.simula.no/kvasir-seg/
- C3VD: Colonoscopy 3D Video Dataset — https://durrlab.github.io/C3VD/
- BUS-UCLM: Breast Ultrasound Lesion Segmentation Dataset
