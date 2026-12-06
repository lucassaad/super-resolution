# Download Div2K Dataset from Kaggle
from pathlib import Path

import kagglehub

# Download latest version
output_dir = str(Path.cwd())
path = kagglehub.dataset_download("soumikrakshit/div2k-high-resolution-images", output_dir=output_dir)

print("Path to dataset files:", path)