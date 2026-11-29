from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=ROOT/"artifacts"
DB_PATH=ARTIFACTS/"visionguard.db"
PATCHCORE_MEMORY=ARTIFACTS/"patchcore"/"memory.pt"
YOLO_WEIGHTS=ARTIFACTS/"yolo"/"best.pt"
UPLOAD_DIR=ARTIFACTS/"uploads"
RESULT_DIR=ARTIFACTS/"api_results"
