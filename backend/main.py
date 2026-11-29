
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from PIL import Image
import io, json, uuid

from backend.db import init_db, connect
from backend.config import UPLOAD_DIR, RESULT_DIR, PATCHCORE_MEMORY, YOLO_WEIGHTS
from src.patchcore.model import PatchMemory

import torch
from torchvision import transforms
from ultralytics import YOLO


app = FastAPI(title="VisionGuard AI API", version="1.0")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/files",
    StaticFiles(directory=str(RESULT_DIR.parent)),
    name="files"
)

patch_model = None
yolo_model = None


@app.on_event("startup")
def startup():
    global patch_model, yolo_model

    init_db()

    if PATCHCORE_MEMORY.exists():
        ck = torch.load(
            PATCHCORE_MEMORY,
            map_location="cpu",
            weights_only=False
        )

        patch_model = PatchMemory(
            image_size=int(ck["image_size"])
        )

        patch_model.memory = ck["memory"].to(
            patch_model.device_name
        )

    if YOLO_WEIGHTS.exists():
        yolo_model = YOLO(str(YOLO_WEIGHTS))


@app.get("/")
def home():
    return {
        "service": "VisionGuard AI",
        "docs": "/docs"
    }


@app.post("/inspect")
async def inspect(
    file: UploadFile = File(...),
    model: str = Form(...)
):
    if model not in {"patchcore", "yolo"}:
        raise HTTPException(
            400,
            "model doit être patchcore ou yolo"
        )

    raw = await file.read()

    try:
        img = Image.open(
            io.BytesIO(raw)
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            400,
            "Fichier image invalide"
        )

    uid = uuid.uuid4().hex[:10]

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    image_path = UPLOAD_DIR / f"{uid}_{Path(file.filename or 'image.png').name}"

    img.save(image_path)

    result = {
        "inspection_id": uid,
        "model": model,
        "filename": file.filename
    }

    status = "unknown"
    score = None
    result_img = None

    # ==============================
    # PATCHCORE INSPECTION
    # ==============================

    if model == "patchcore":

        if patch_model is None:
            raise HTTPException(
                503,
                "PatchCore non disponible. Entraînez-le et placez memory.pt dans artifacts/patchcore/"
            )

        tf = transforms.Compose([
            transforms.Resize((
                patch_model.image_size,
                patch_model.image_size
            )),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        x = tf(img).unsqueeze(0)

        sc, heat = patch_model.predict(x)

        score = float(sc[0].cpu())

        import matplotlib.pyplot as plt
        import numpy as np

        h = heat[0, 0].cpu().numpy()

        base = img.resize((
            patch_model.image_size,
            patch_model.image_size
        ))

        result_img = RESULT_DIR / f"{uid}_heatmap.png"

        plt.figure(figsize=(6, 5))
        plt.imshow(base)
        plt.imshow(h, cmap="jet", alpha=.45)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(result_img)
        plt.close()

        # Seuil expérimental PatchCore
        status = "anomalous" if score >= 3.408 else "normal"

        result.update({
            "anomaly_score": score,
            "status": status,
            "anomaly_map": f"/files/api_results/{result_img.name}"
        })

    # ==============================
    # YOLO INSPECTION
    # ==============================

    else:

        if yolo_model is None:
            raise HTTPException(
                503,
                "YOLO non disponible. Placez best.pt dans artifacts/yolo/"
            )

        pred = yolo_model.predict(
            source=str(image_path),
            verbose=False
        )[0]

        defects = []

        if pred.boxes is not None:

            for b in pred.boxes:

                cls = int(b.cls[0])

                defects.append({
                    "type": pred.names[cls],
                    "confidence": float(b.conf[0]),
                    "bbox": [
                        round(float(v), 2)
                        for v in b.xyxy[0].tolist()
                    ]
                })

        status = (
            "defects_detected"
            if defects
            else "no_defect_detected"
        )

        result.update({
            "defects": defects,
            "status": status
        })

    # ==============================
    # IMAGE URL
    # ==============================

    result["image_url"] = f"/files/uploads/{image_path.name}"

    # ==============================
    # SAVE INSPECTION IN DATABASE
    # ==============================

    with connect() as c:

        c.execute(
            """
            INSERT INTO inspections(
                model,
                filename,
                status,
                score,
                result_json,
                image_path,
                result_image_path
            )
            VALUES(?,?,?,?,?,?,?)
            """,
            (
                model,
                file.filename or image_path.name,
                status,
                score,
                json.dumps(result),
                str(image_path),
                str(result_img) if result_img else None
            )
        )

    return result


@app.get("/inspections")
def history():

    with connect() as c:

        rows = c.execute(
            "SELECT * FROM inspections ORDER BY id DESC"
        ).fetchall()

    return [dict(r) for r in rows]


@app.get("/statistics")
def statistics():

    with connect() as c:

        total = c.execute(
            "SELECT COUNT(*) FROM inspections"
        ).fetchone()[0]

        models = c.execute(
            "SELECT model, COUNT(*) n FROM inspections GROUP BY model"
        ).fetchall()

        statuses = c.execute(
            "SELECT status, COUNT(*) n FROM inspections GROUP BY status"
        ).fetchall()

    return {
        "total": total,
        "by_model": [dict(x) for x in models],
        "by_status": [dict(x) for x in statuses]
    }
