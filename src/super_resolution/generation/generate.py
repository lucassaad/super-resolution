import argparse
from pathlib import Path

import torch
from PIL import Image
import numpy as np

from super_resolution.utils import upsample, downsample, to_gray

from super_resolution.models.srcnn import SRCNN
ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "x2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera uma imagem com a SRCNN.")
    parser.add_argument(
        "--image-number",
        type=int,
        required=True,
        help="Número da imagem de validação DIV2K (ex.: 801).",
    )
    args = parser.parse_args()

    image_path = ROOT / "data" / "val" / "hr" / f"{args.image_number:04d}.png"
    checkpoint_path = RESULTS / "checkpoints" / "best.pth"
    output_dir = RESULTS / "generated"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    hr = Image.open(image_path)
    lr = downsample(hr) 
    lr = upsample(lr) 

    output_dir.mkdir(parents=True, exist_ok=True)
    lr.save(output_dir / "bicubic.png")

    y = to_gray(lr) / 255
    inputs = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(device)

    model = SRCNN().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    weights = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(weights)
    model.eval()

    with torch.inference_mode():
        prediction = model(inputs).clamp(0.0, 1.0)
        prediction = prediction.squeeze(0).squeeze(0).cpu().numpy() * 255

    display_y = ((prediction - 16.0) * (255.0 / 219.0))
    display_y = display_y.clip(0.0, 255.0).round().astype(np.uint8)
    Image.fromarray(display_y).save(output_dir / f"gray.png")

    _, cb, cr = hr.convert("YCbCr").split()
    predicted_y = Image.fromarray(display_y)
    color_result = Image.merge("YCbCr", (predicted_y, cb, cr)).convert("RGB")
    color_result.save(output_dir / f"predicted.png")


if __name__ == "__main__":
    main()
