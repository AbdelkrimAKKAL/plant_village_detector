import random
import shutil
import sys
from pathlib import Path

SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/plantvillage dataset/color")
DESTINATION = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/sample")
POURCENTAGE = 0.20
MINIMUM_PAR_CLASSE = 100
SEED = 42

random.seed(SEED)
total = 0

for dossier in sorted(SOURCE.iterdir()):
    if not dossier.is_dir():
        continue
    images = sorted(f for f in dossier.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        continue
    nb = max(int(len(images) * POURCENTAGE), min(MINIMUM_PAR_CLASSE, len(images)))
    choix = random.sample(images, nb)
    cible = DESTINATION / dossier.name
    cible.mkdir(parents=True, exist_ok=True)
    for image in choix:
        shutil.copy2(image, cible / image.name)
    total += nb
    print(f"{dossier.name} : {nb} / {len(images)}")

print(f"Total : {total} images copiées dans {DESTINATION}")