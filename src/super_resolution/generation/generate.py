from pathlib import Path

import torch
from PIL import Image
import numpy as np

from super_resolution.models.srcnn import SRCNN


def rgb2y(i):
    if isinstance(i, np.ndarray):
        # faixa limitada entre 16-235
        return 16. + (65.738 * i[:, :, 0] + 129.057 * i[:, :, 1] + 25.064 * i[:, :, 2]) / 256.
    else:
        raise Exception("Unkown type", type(i))


def to_gray(img):
    img = np.array(img).astype(np.float32)
    return rgb2y(img)

if __name__ == "__main__":
    image_path = Path("src/super_resolution/dataset/val/lr/0802.png")
    checkpoint_path = Path("outputs/x2/best2.pth")
    output_dir = Path("outputs/x2/generated")
    scale = 2
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with Image.open(image_path) as source:
        source = source.convert("RGB")
        img = source.resize(
            (source.width * scale, source.height * scale),
            resample=Image.Resampling.BICUBIC,
        )
    img.save(output_dir / f"0801_bicubic.png")

    y = to_gray(img) / 255.0
    inputs = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(device)

    model = SRCNN().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    weights = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(weights)
    model.eval()

    with torch.inference_mode():
        prediction = model(inputs).clamp(0.0, 1.0)
        prediction = prediction.squeeze(0).squeeze(0).cpu().numpy() * 255.0

    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = image_path.stem

    display_y = ((prediction - 16.0) * (255.0 / 219.0))
    display_y = display_y.clip(0.0, 255.0).round().astype(np.uint8)
    Image.fromarray(display_y).save(output_dir / f"{output_stem}_gray.png")

    _, cb, cr = img.convert("YCbCr").split()
    predicted_y = Image.fromarray(display_y)
    color_result = Image.merge("YCbCr", (predicted_y, cb, cr)).convert("RGB")
    color_result.save(output_dir / f"{output_stem}_color.png")
