from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from PIL import Image

PACKAGE_DIR = Path(__file__).resolve().parents[1]
TRAIN_INPUT_PATH = PACKAGE_DIR / "dataset" / "train" / "hr"
TRAIN_OUTPUT_PATH = PACKAGE_DIR / "dataset" / "train" / "lr"

EVAL_INPUT_PATH = PACKAGE_DIR / "dataset" / "val" / "hr"
EVAL_OUTPUT_PATH = PACKAGE_DIR / "dataset" / "val" / "lr"


def process(path, output_dir):
    with Image.open(path) as img:
        img = img.convert("RGB")
        downsampled = img.resize((img.width // 2, img.height // 2), resample=Image.Resampling.BICUBIC)
        downsampled.save(output_dir / path.name)


if __name__ == "__main__":
    paths = [(TRAIN_INPUT_PATH, TRAIN_OUTPUT_PATH), (EVAL_INPUT_PATH, EVAL_OUTPUT_PATH)]
    with ProcessPoolExecutor() as executor:
        for input_dir, output_dir in paths:
            output_dir.mkdir(parents=True, exist_ok=True)
            image_paths = (path for path in input_dir.iterdir() if path.is_file())
            list(executor.map(process, image_paths, repeat(output_dir)))
