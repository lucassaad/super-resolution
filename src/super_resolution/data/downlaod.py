# Baixa o DIV2K do Kaggle e organiza em dataset/train/hr e dataset/val/hr
import shutil
from pathlib import Path

import kagglehub

DATASET_DIR = Path(__file__).resolve().parent  # src/super_resolution/dataset
RAW_DIR = DATASET_DIR / "raw"                  # download original do Kaggle


def copia(pngs, destino):
    destino.mkdir(parents=True, exist_ok=True)
    for p in pngs:
        shutil.copy2(p, destino / p.name)
    print(f"{len(pngs)} imagens em {destino}")


if __name__ == "__main__":
    # o kagglehub exige uma pasta de saída vazia; antes era Path.cwd() (a raiz do projeto)
    if not RAW_DIR.exists():
        path = kagglehub.dataset_download("soumikrakshit/div2k-high-resolution-images",
                                          output_dir=str(RAW_DIR))
        print("Path to dataset files:", path)

    pngs = sorted(RAW_DIR.rglob("*.png"))
    rel = lambda p: str(p.relative_to(RAW_DIR)).lower()
    copia([p for p in pngs if "train" in rel(p)], DATASET_DIR / "train" / "hr")
    copia([p for p in pngs if "valid" in rel(p)], DATASET_DIR / "val" / "hr")
