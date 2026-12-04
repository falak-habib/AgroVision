# AgroVision 🌿

AI-powered crop leaf disease screening using a two-stage deep learning pipeline (**MobileNetV3-Small** leaf-presence gatekeeper + **MobileNetV2** 38-class crop disease classifier), **FastAPI**, and **PostgreSQL**.

---

## Key Features
- **JWT Authentication & User Management:** Registration, login, and protected routes using Argon2id password hashing and Bearer JWT tokens.
- **Pre-Inference Technical Image Validation:** Checks file size, image stream integrity, format (`JPEG`, `PNG`, `WEBP`, `BMP`), minimum dimensions (`64×64`), luminance, and blur.
- **Binary Leaf-Presence Gatekeeper (`MobileNetV3-Small`):** Verifies that an uploaded image contains at least one identifiable leaf (`threshold = 0.25`) before invoking disease classification; rejects non-leaf uploads with HTTP `422` (`NO_LEAF_DETECTED`).
- **Crop Disease Classification (`MobileNetV2`):** Screens `38` classes across `14` crop species (`12` healthy, `26` diseased) with temperature scaling (`T = 0.980577`) and confidence-based abstention (`threshold = 0.30`).

---

## Tech Stack
- **Backend:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, Alembic, PostgreSQL (`psycopg`), PyJWT, `pwdlib[argon2]`
- **ML Inference:** PyTorch, Torchvision, NumPy, Pillow
- **Infrastructure & Testing:** Docker Compose (PostgreSQL 16), Pytest

---

## Quickstart (Backend)

1. **Create & activate virtual environment:**
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```

2. **Configure environment (optional for local dev):**
   ```powershell
   Copy-Item .env.example .env
   ```

3. **Start PostgreSQL & run migrations:**
   ```powershell
   docker compose up -d
   alembic upgrade head
   ```

4. **Start the FastAPI server:**
   ```powershell
   uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
   ```
   Interactive API docs are available at `http://127.0.0.1:8000/docs`.

---

## Available API Endpoints

| Endpoint | Method | Auth | Description |
| :--- | :---: | :---: | :--- |
| `/api/v1/health` | `GET` | No | Liveness probe |
| `/api/v1/health/ready` | `GET` | No | Readiness probe (verifies config + PostgreSQL) |
| `/api/v1/auth/register` | `POST` | No | Register a new user account |
| `/api/v1/auth/login` | `POST` | No | Authenticate and receive Bearer JWT |
| `/api/v1/auth/me` | `GET` | Yes | Return current authenticated user profile |
| `/api/v1/predictions/predict` | `POST` | Yes | Upload leaf image for leaf-presence gating & disease screening |

---

## ML Pipeline Overview

1. `ImageValidator` (`backend/ml/image_validator.py`) checks technical quality.
2. `LeafPresenceDetector` (`backend/leaf_presence/detector.py`, weights at `backend/leaf_presence/models/mobilenetv3_small/model.pt`) checks for identifiable leaves (`>= 0.25`).
3. `CropDiseasePredictor` (`backend/ml/predictor.py`, weights at `ml/artifacts/all_v1/model.pt`) classifies supported crop diseases or flags uncertain predictions (`ABSTAIN`).

For detailed backend setup, configuration, and testing instructions, see [backend/README.md](backend/README.md).

**Note:** AgroVision is intended as a screening aid, not a replacement for professional agricultural diagnosis.
