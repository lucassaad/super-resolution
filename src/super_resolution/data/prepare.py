from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

from super_resolution.utils import upsample, downsample, to_gray

DATA_DIR = Path(__file__).resolve().parents[3]
TRAIN = DATA_DIR / "data" / "train" / "hr"
VAL = DATA_DIR / "data" / "val" / "hr"
OUT = DATA_DIR / "data" / "processed"


def train(output_path: Path, patch_size, stride, max_images=None):
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted(path for path in TRAIN.iterdir() if path.is_file())
    image_paths = paths[:max_images]  # None = todas

    with h5py.File(output_path, "w") as f:
        hr_ds = f.create_dataset(
            "hr", 
            shape=(0, patch_size, patch_size), 
            maxshape=(None, patch_size, patch_size),
            dtype=np.float32, 
            chunks=(256, patch_size, patch_size)
        )
        lr_ds = f.create_dataset(
            "lr",
            shape=(0, patch_size, patch_size), 
            maxshape=(None, patch_size, patch_size),
            dtype=np.float32, 
            chunks=(256, patch_size, patch_size)
        )

        total = 0

        for image_path in tqdm(image_paths):
            hr = Image.open(image_path)
            lr = downsample(hr)
            lr = upsample(lr)

            hr = to_gray(hr)
            lr = to_gray(lr)

            hr_patches = []
            lr_patches = []
            for i in range(0, lr.shape[0] - patch_size + 1, stride):
                for j in range(0, lr.shape[1] - patch_size + 1, stride):
                    lr_patches.append(lr[i:i + patch_size, j:j + patch_size])
                    hr_patches.append(hr[i:i + patch_size, j:j + patch_size])

            n = len(hr_patches)
            if n == 0:
                continue

            hr_ds.resize(total + n, axis=0)
            lr_ds.resize(total + n, axis=0)
            hr_ds[total:total + n] = np.stack(hr_patches)
            lr_ds[total:total + n] = np.stack(lr_patches)
            total += n

    print(f"{total} patches salvos em {output_path}")


def val(output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, 'w') as h5_file:
        lr_group = h5_file.create_group('lr')
        hr_group = h5_file.create_group('hr')

        image_paths = sorted(path for path in VAL.iterdir() if path.is_file())

        for i, image_path in enumerate(tqdm(image_paths)):
            hr = Image.open(image_path)
            lr = downsample(hr)
            lr = upsample(lr)

            hr = to_gray(hr)
            lr = to_gray(lr)

            hr_group.create_dataset(str(i), data=hr)
            lr_group.create_dataset(str(i), data=lr)


if __name__ == "__main__":
    package_dir = Path(__file__).resolve().parent

    train_output_path = OUT / "train.h5"
    val_output_path = OUT / "val.h5"

    # stride 14 (artigo) com as 800 imagens do DIV2K dá ~11 milhões de patches (~90 GB).
    # Com 100 imagens e stride 33 ficam ~250 mil patches (~2 GB): suficiente para a SRCNN.
    patch_size = 33
    stride = 33
    max_images = 200

    train(train_output_path, patch_size, stride, max_images)
    val(val_output_path)