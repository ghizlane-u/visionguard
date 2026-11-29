
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent

source = ROOT / "artifacts" / "patchcore" / "memory_bank.pt"
target = ROOT / "artifacts" / "patchcore" / "memory.pt"

if not source.exists():
    raise FileNotFoundError(f"Fichier introuvable : {source}")

checkpoint = torch.load(source, map_location="cpu", weights_only=False)
memory = checkpoint["memory_bank"]

torch.save({
    "image_size": 256,
    "memory": memory
}, target)

print("Conversion terminée !")
print("Taille de la mémoire :", tuple(memory.shape))
print("Fichier créé :", target)
