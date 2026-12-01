import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_block_roundtrip_and_manual_gradients():
    import numpy as np
    import torch
    ns = load_definitions("image_compression.ipynb", {"image_to_blocks", "blocks_to_image", "sigmoid", "CompressionAutoencoder"}, {"np": np, "torch": torch, "DEVICE": torch.device("cpu"), "SEED": 42})
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    blocks = ns["image_to_blocks"](image, 4)
    np.testing.assert_array_equal(ns["blocks_to_image"](blocks, 4, (8, 8)), image)
    model = ns["CompressionAutoencoder"](16, 3)
    x = torch.from_numpy(blocks)
    loss, grads = model.batch_gradients(x)
    params = {k: v.detach().clone().requires_grad_() for k, v in model.params.items()}
    hidden = torch.sigmoid(x @ params["W1"] + params["b1"])
    pred = torch.sigmoid(hidden @ params["W2"] + params["b2"])
    ref = ((pred - x) ** 2).mean()
    ref.backward()
    torch.testing.assert_close(loss, ref.detach())
    for key in params:
        torch.testing.assert_close(grads[key], params[key].grad, atol=1e-6, rtol=1e-4)
