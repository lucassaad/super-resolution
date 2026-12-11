# Baixa o DIV2K do Kaggle e organiza em dataset/train/hr e dataset/val/hr
import shutil
from pathlib import Path

import kagglehub

DATASET_DIR = Path(__file__).resolve().parents[3] / "data" # super-resolution/data
RAW_DIR = DATASET_DIR / "raw"                  # download original do Kaggle


def copia(pngs, destino):
    destino.mkdir(parents=True, exist_ok=True)
    for p in pngs:
        shutil.copy2(p, destino / p.name)
    print(f"{len(pngs)} imagens em {destino}")


if __name__ == "__main__":
    # o kagglehub exige uma pasta de saída vazia; antes era Path.cwd() (a raiz do projeto)
    if not RAW_DIR.exists():
        path = kagglehub.dataset_download(
            "soumikrakshit/div2k-high-resolution-images",
            output_dir=str(DATASET_DIR),
            force_download=True
        )
        print("Path to dataset files:", path)

        train_origin = DATASET_DIR / "DIV2K_train_HR"
        val_origin = DATASET_DIR / "DIV2K_valid_HR"

        train = train_origin.rename(DATASET_DIR / "train")
        val = val_origin.rename(DATASET_DIR / "val")

        (train / "DIV2K_train_HR").rename(train / "hr")
        (val / "DIV2K_valid_HR").rename(val / "hr")

        complete_path = DATASET_DIR / ".complete"
        if complete_path.is_symlink() or not complete_path.is_dir():
            complete_path.unlink(missing_ok=True)
        else:
            shutil.rmtree(complete_path)


