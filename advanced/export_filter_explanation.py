"""Record the exact pixel/weight operands used by the filter explanation slides.

Run from the repository root: python advanced/export_filter_explanation.py
Uses seed-7 Conv2d and verifies it against saved notebook 02/06 results.
This does not train the RGB filters.
"""
import json
import math
from pathlib import Path

import torch
from PIL import Image
from real_media_embeddings import preprocess

ROOT = Path(__file__).resolve().parents[1]

def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    conv = torch.nn.Conv2d(3, 32, kernel_size=14, stride=14).eval()
    saved = json.loads((ROOT/'notebooks/results/06_training_development.json').read_text())
    torch.testing.assert_close(conv.weight, torch.tensor(saved['rgb_weights']), rtol=0, atol=0)
    torch.testing.assert_close(conv.bias, torch.tensor(saved['rgb_bias']), rtol=0, atol=0)
    with Image.open(ROOT/'presentation/assets/photos/rocket.jpg') as image:
        _, pixels = preprocess(image, 336)
    x = pixels[:,168:182,168:182].flatten()
    with torch.inference_mode():
        weights = conv.weight.flatten(1)
        y = torch.nn.functional.linear(x, weights, conv.bias)
        expected = conv(pixels[None])[0,:,12,12]
        torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-4)
        rows = []
        for f in [0,1]:
            products = x * weights[f]
            rows.append({'filter':f,'weights_first_three':weights[f,:3].tolist(),
                         'products_first_three':products[:3].tolist(),
                         'remaining_585_products_sum':float(products[3:].sum()),
                         'all_products_sum':float(products.sum()),
                         'bias':float(conv.bias[f]),'output':float(y[f])})
    record = {'seed':7,'torch':str(torch.__version__), 'patch_index':300,
              'component_order':'R rows/columns, then G, then B',
              'pixels_first_three':x[:3].tolist(), 'fan_in':588,
              'initialization_uniform_bound':1/math.sqrt(588),'filters':rows,
              'scope':'actual RGB random-weight forward pass; no training update'}
    target = ROOT/'presentation/assets/feedback-results/filter-explanation.json'
    target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__ == '__main__':
    main()
