"""Export verified, syntax-colored notebook excerpts for the HTML presentation.

Run with the notebook environment (requires Pygments). Whitespace is reformatted
and setup/logging is omitted; every Python token must occur in notebook order.
This exports existing executed evidence and does not rerun training.
"""
import ast
import io
import json
from pathlib import Path
import tokenize

from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, String

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "patch": {
        "notebook": "02_32_filters.ipynb",
        "highlight": [3, 5, 6],
        "code": """torch.manual_seed(7)
conv = torch.nn.Conv2d(3, D, kernel_size=P, stride=P).eval()
with torch.inference_mode():
    maps = conv(pixels[None])

flat = maps.flatten(2)
sequence = flat.transpose(1, 2).contiguous()
""",
    },
    "training": {
        "notebook": "04_training_flow.ipynb",
        "highlight": [2, 3, 8, 9],
        "code": """for step in range(140):
    images, text, targets, _ = build_batch(32)
    logits = model(images, text)
    loss = F.cross_entropy(
        logits.reshape(-1, len(VOCAB)),
        targets.reshape(-1), ignore_index=IGNORE)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
""",
    },
    "data": {
        "notebook": "06_training_development.ipynb",
        "highlight": [1, 2, 7],
        "code": """images, text, targets, answers = build_batch(batch_size)
base = torch.rand(batch_size, 1, 1, 1) * .4
contrast = .1 + torch.rand(batch_size, 1, 1, 1) * .5

mask = torch.zeros_like(images)
mask[:, :, :, :4] = (answers == LEFT)[:, None, None, None]
mask[:, :, :, 4:] = (answers == RIGHT)[:, None, None, None]
images = base + contrast * mask + (images - mask)
""",
    },
    "video": {
        "notebook": "01_real_image_video.ipynb",
        "highlight": [0, 2, 6, 7],
        "code": """meta, frames = decode_video(video_path, [0, 1, 2, 3])
frame_pixels = torch.stack([
    preprocess(f, 336)[1] for f in frames])
torch.manual_seed(7)
conv = torch.nn.Conv2d(3, 32, kernel_size=14, stride=14).eval()
with torch.inference_mode():
    frame_tokens = conv(frame_pixels).flatten(2).transpose(1, 2)
    video_tokens = frame_tokens.reshape(1, 4 * 576, 32)
""",
    },
    "matching": {
        "notebook": "01_real_image_video.ipynb",
        "highlight": [4, 6, 7, 8],
        "code": """inputs = processor(text=prompts, images=[*frames, photo],
                   return_tensors="pt", padding=True)
with torch.inference_mode():
    output = model(**inputs, return_dict=True)
    image_features = output.image_embeds.float()
    text_features = output.text_embeds.float()
    scores = image_features @ text_features.T
    clip_mean = F.normalize(image_features[:4].mean(dim=0), dim=0)
    mean_scores = clip_mean @ text_features.T
""",
    },
}


def tokens(source):
    ignored = {tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
               tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER}
    return [t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type not in ignored]


def color(kind):
    if kind in Comment:
        return "#587183"
    if kind in Keyword:
        return "#7941A0"
    if kind in String:
        return "#287447"
    if kind in Number:
        return "#A45210"
    if kind in Name.Builtin or kind in Name.Function:
        return "#007D82"
    return "#102A43"


for key, example in EXAMPLES.items():
    notebook = json.loads((ROOT / "notebooks" / example["notebook"]).read_text())
    cells = [(i + 1, c) for i, c in enumerate(notebook["cells"])
             if c["cell_type"] == "code"]
    source_tokens = []
    for cell_number, cell in cells:
        source_tokens.extend((token, cell_number, cell["execution_count"])
                             for token in tokens("".join(cell["source"])))
    ast.parse(example["code"])
    # A subsequence allows only omissions, indentation, whitespace and comments.
    cursor, used = 0, set()
    for token in tokens(example["code"]):
        while cursor < len(source_tokens) and source_tokens[cursor][0] != token:
            cursor += 1
        assert cursor < len(source_tokens), (key, "not found in notebook", token)
        _, cell_number, execution = source_tokens[cursor]
        assert execution is not None, (key, "unexecuted source", cell_number)
        used.add(cell_number)
        cursor += 1
    example["source_cells"] = sorted(used)
    example["lines"] = []
    for line in example["code"].splitlines():
        assert len(line) <= 74, (key, line)
        column, fragments = 0, []
        pieces = list(lex(line, PythonLexer()))
        for index, (kind, value) in enumerate(pieces):
            value = value.rstrip("\n")
            if value.strip():
                next_value = next((v for _, v in pieces[index + 1:] if v.strip()), "")
                ink = "#007D82" if kind in Name and next_value == "(" else color(kind)
                fragments.append({"column": column, "text": value, "color": ink})
            column += len(value)
        example["lines"].append(fragments)

output = ROOT / "presentation/code_examples.json"
output.write_text(json.dumps(EXAMPLES, indent=2) + "\n")
print(f"Verified {len(EXAMPLES)} excerpts against executed notebook cells: {output}")
