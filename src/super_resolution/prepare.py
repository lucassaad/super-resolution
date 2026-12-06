from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm


def rgb2y(i):
    if isinstance(i, np.ndarray):
        # faixa limitada entre 16-235
        return 16. + (65.738 * i[:, :, 0] + 129.057 * i[:, :, 1] + 25.064 * i[:, :, 2]) / 256.
    else:
        raise Exception("Unkown type", type(i))


def to_gray(high_resolution, low_resolution):
    hr = np.array(high_resolution).astype(np.float32)
    lr = np.array(low_resolution).astype(np.float32)

    hr = rgb2y(hr)
    lr = rgb2y(lr)

    return hr, lr

def load_pair(hr_path: Path, lr_path: Path, scale: int):
    """Carrega um par HR/LR alinhado pixel a pixel, no canal Y.

    A LR tem 1/scale do tamanho da HR. Como na SRCNN, ela é ampliada de volta
    com bicúbica até o tamanho da HR; assim o pixel (i, j) da LR ampliada
    corresponde ao pixel (i, j) da HR e a rede aprende a refinar a bicúbica.
    """
    with Image.open(hr_path) as hr_image, Image.open(lr_path) as lr_image:
        hr = hr_image.convert("RGB")
        lr = lr_image.convert("RGB")

    # recorta a HR para múltiplo exato da LR (com largura/altura ímpar,
    # a LR ampliada ficaria 1 pixel menor que a HR)
    hr = hr.crop((0, 0, lr.width * scale, lr.height * scale))
    lr = lr.resize(hr.size, resample=Image.Resampling.BICUBIC)

    hr, lr = to_gray(hr, lr)
    assert hr.shape == lr.shape, (hr_path.name, hr.shape, lr.shape)
    return hr, lr


def train(hr_input_path: Path, lr_input_path: Path, output_path: Path,
          patch_size, stride, scale=2, max_images=None):
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(path for path in hr_input_path.iterdir() if path.is_file())
    image_paths = image_paths[:max_images]  # None = todas

    with h5py.File(output_path, "w") as f:
        hr_ds = f.create_dataset(
            "hr", shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size),
            dtype=np.float32, chunks=(256, patch_size, patch_size))
        lr_ds = f.create_dataset(
            "lr", shape=(0, patch_size, patch_size), maxshape=(None, patch_size, patch_size),
            dtype=np.float32, chunks=(256, patch_size, patch_size))

        total = 0

        for image_path in tqdm(image_paths):
            lr_path = lr_input_path / image_path.name

            hr, lr = load_pair(image_path, lr_path, scale)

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


def val(hr_input_path: Path, lr_input_path: Path, output_path: Path, scale=2):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_path, 'w') as h5_file:
        lr_group = h5_file.create_group('lr')
        hr_group = h5_file.create_group('hr')

        image_paths = sorted(path for path in hr_input_path.iterdir() if path.is_file())

        for i, image_path in enumerate(tqdm(image_paths)):
            lr_path = lr_input_path / image_path.name

            hr, lr = load_pair(image_path, lr_path, scale)

            hr_group.create_dataset(str(i), data=hr)
            lr_group.create_dataset(str(i), data=lr)


if __name__ == "__main__":
    package_dir = Path(__file__).resolve().parent

    train_hr_input_path = package_dir / "dataset" / "train" / "hr"
    train_lr_input_path = package_dir / "dataset" / "train" / "lr"
    train_output_path = package_dir / "hdf5" / "train.h5"
    patch_size = 33
    # stride 14 (artigo) com as 800 imagens do DIV2K dá ~11 milhões de patches (~90 GB).
    # Com 100 imagens e stride 33 ficam ~250 mil patches (~2 GB): suficiente para a SRCNN.
    stride = 33
    max_images = 100
    scale = 2  # mesmo fator usado em downsample/downsampling.py

    val_hr_input_path = package_dir / "dataset" / "val" / "hr"
    val_lr_input_path = package_dir / "dataset" / "val" / "lr"
    val_output_path = package_dir / "hdf5" / "val.h5"

    train(train_hr_input_path, train_lr_input_path, train_output_path, patch_size, stride, scale, max_images)
    val(val_hr_input_path, val_lr_input_path, val_output_path, scale)