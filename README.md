# VisionGuard AI — Version notebooks (sans Unity)

Cette version place le développement IA dans des notebooks Jupyter `.ipynb`.

## Arborescence

```text
VisionGuard_AI_Notebooks/
├── notebooks/
│   ├── 00_Verification_Environnement.ipynb
│   ├── 01_MVTec_Metal_Nut_PatchCore.ipynb
│   ├── 02_NEU_DET_YOLO.ipynb
│   └── 03_Integration_API_Dashboard.ipynb
├── datasets/
│   ├── metal_nut/
│   ├── NEU-DET/
│   │   ├── train/
│   │   └── validation/
│   └── README_DATASETS.txt
├── backend/       # FastAPI : .py conservés pour lancer le serveur
├── dashboard/     # Streamlit : .py conservés pour lancer l'application
├── artifacts/
└── requirements.txt
```

## Répartition de l'équipe

- Personne 1 : notebook `01_MVTec_Metal_Nut_PatchCore.ipynb`.
- Personne 2 : notebook `02_NEU_DET_YOLO.ipynb`.
- Ensemble : notebook `03_Integration_API_Dashboard.ipynb`, puis tests API et dashboard.

## Installation Windows / VS Code

Depuis la racine du dossier :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Dans VS Code, installez les extensions Python et Jupyter, ouvrez un notebook, puis sélectionnez le kernel `.venv`.

## Ordre de travail

1. Extraire les datasets séparément (ils ne sont pas inclus).
2. Les placer selon `datasets/README_DATASETS.txt`.
3. Exécuter `00_Verification_Environnement.ipynb`.
4. Personne 1 exécute `01_MVTec_Metal_Nut_PatchCore.ipynb`.
5. Personne 2 exécute `02_NEU_DET_YOLO.ipynb`.
6. Intégrer et tester avec `03_Integration_API_Dashboard.ipynb`.

## Notes techniques

- Le notebook PatchCore est une baseline pédagogique PatchCore-style (ResNet18 + mémoire de patches + distance au plus proche voisin), pas l'implémentation officielle complète.
- Le notebook NEU-DET convertit les annotations XML Pascal VOC en labels YOLO. Il suppose que les six noms de classes sont `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- Les deux datasets sont différents : MVTec `metal_nut` concerne les écrous ; NEU-DET concerne des défauts de surfaces en acier.
- Les seuils de décision et métriques doivent être évalués et documentés. Un score d'anomalie n'est pas une probabilité.
