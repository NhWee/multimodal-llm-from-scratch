# Real input files and computed patch embeddings

`cockatoo.mp4` is the unmodified real-footage sample distributed by imageio:

- [Source video](https://github.com/imageio/imageio-binaries/blob/master/images/cockatoo.mp4)
- [Imageio standard-image provenance](https://imageio.readthedocs.io/en/v2.37.3/user_guide/standardimages.html): imageio describes its standard samples as public domain to the best of its knowledge.
- SHA-256: `5fde35f5a288ca86e216d2dc28188ab64b4560d3021f273faefdf0de80f38aa5`

The still image is the existing `../photos/rocket.jpg`; see the [photo credits](../photos/README.md).

Run from the repository root:

```bash
python -m pip install -r advanced/requirements.txt -r advanced/requirements-media.txt
python advanced/real_media_embeddings.py
node presentation/build_html.mjs --embeddings
```

The `run/` directory contains actual outputs, not hand-written sample values:

- `results.json`: input hashes, dimensions, sampling times, tensor shapes and selected numbers.
- `embeddings.npz`: complete float32 `image [1,576,32]`, `frames [1,4,576,32]`, and `video [1,2304,32]` tensors.
- `image-crop.jpg`, `image-patch.png`: the processed photo and selected patch.
- `frame-0.jpg` through `frame-3.jpg`: decoded source frames at 0, 1, 2 and 3 seconds.
- `frame-*-crop.jpg`: the corresponding 336×336 RGB crops.
- `video-preview.mp4`: a silent, four-second 640×360 H.264/yuv420p derivative for browser playback. It shows the same original time range; embeddings use the original file, not the preview encode.

The source is a constant-frame-rate 20 fps, 14-second clip. Sampling indices are 0, 20, 40 and 60. This simple frame-index sampler assumes constant frame rate; variable-frame-rate input needs timestamp-based decoding. The processor uses bicubic short-side resize, center crop and division by 255. It is not CLIP normalization.

Conv2d uses seed 7, kernel/stride 14 and 32 output channels. Its weights are randomly initialized. The outputs are patch projections of real pixels, not pretrained representations, captions or motion predictions. No vision Transformer or language decoder runs in this example. The script verifies that independent-frame and batched-frame projections agree, and that direct projection of the selected image patch matches Conv2d.

Use your own files without overwriting the slide evidence:

```bash
python advanced/real_media_embeddings.py \
  --image /path/to/photo.jpg --video /path/to/clip.mp4 \
  --seconds 0 1 2 3 --output /tmp/my-media-run
```

Keep sample times inside the video duration. Numeric values can vary slightly with library versions and floating-point kernels. The recorded run uses Python 3.10 and PyTorch 2.14.1+cpu.


The expanded video experiments and pretrained CLIP run are recorded separately in
[`advanced/results/video/README.md`](../../../advanced/results/video/README.md).
That run compares 1/2/4 fps sampling, saves the complete tensors, and measures text
matching and frame-order controls. Its 224×224 pretrained CLIP features differ
from the 336×336 randomly initialized patch-projection tensors in `run/` above.
