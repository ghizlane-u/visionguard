DATASETS — STRUCTURE ATTENDUE

1) MVTec AD (catégorie metal_nut)
Placez le contenu de la catégorie metal_nut directement dans :
datasets/metal_nut/

Structure :
metal_nut/
  ground_truth/
    bent/
    color/
    flip/
    scratch/
  test/
    bent/
    color/
    flip/
    good/
    scratch/
  train/
    good/
  license.txt
  readme.txt

Le notebook 01_MVTec_Metal_Nut_PatchCore.ipynb utilise exactement ce chemin.
Les fichiers license.txt et readme.txt doivent être ceux fournis avec le dataset.

2) NEU-DET
Placez les données dans :
datasets/NEU-DET/
  train/
    images/ (ou IMAGES/)
    annotations/ (ou ANNOTATIONS/, XML Pascal VOC)
  validation/
    images/ (ou IMAGES/)
    annotations/ (ou ANNOTATIONS/, XML Pascal VOC)

Les noms des sous-dossiers images/annotations peuvent varier. Le notebook 02_NEU_DET_YOLO.ipynb cherche les fichiers image et XML récursivement dans chaque split.
Le dataset brut n'est pas inclus dans cette archive.

IMPORTANT :
- Ne mélangez pas MVTec metal_nut et NEU-DET : ce sont deux datasets/domaines différents.
- Vérifiez les licences des datasets avant toute redistribution ou usage commercial.
