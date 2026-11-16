"""Export data-backed slide assets from the executed feedback notebooks.

Run after notebooks/execute.py. No model inference or training happens here.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from real_media_embeddings import preprocess


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "presentation/assets/feedback-results"
    out.mkdir(parents=True, exist_ok=True)
    recorded = json.loads((root / "notebooks/results/02_32_filters.json").read_text())
    archive = np.load(root / "presentation/assets/media/run/embeddings.npz")
    tokens = archive["image"]
    np.testing.assert_allclose(tokens[0, recorded["patch_index"]], recorded["selected_outputs"], atol=1e-6)
    (out / "patch-response.json").write_text(json.dumps({
        "source": "presentation/assets/media/run/embeddings.npz:image",
        "filter_index": 0, "response": tokens[0, :, 0].reshape(24, 24).tolist(),
        "selected_row_col": recorded["patch_row_col"],
    }, indent=2) + "\n")
    with Image.open(root / "presentation/assets/photos/rocket.jpg") as image:
        crop, _ = preprocess(image, 336)
    crop.save(out / "rocket-crop.png")
    crop.crop((161, 161, 175, 175)).save(out / "rocket-region-14.png")
    print("Exported patch response and exact crop images from notebook inputs")


if __name__ == "__main__":
    main()
