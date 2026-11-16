"""Execute notebooks with the Python environment running this command.

Run from any directory:
    python notebooks/execute.py
    python notebooks/execute.py 02_32_filters.ipynb

Each notebook gets a fresh kernel. Outputs replace the saved notebook only after
successful execution. No global Jupyter kernel registration is changed.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def main() -> None:
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Names inside notebooks/")
    args = parser.parse_args()
    paths = [folder / name for name in args.notebooks] if args.notebooks else sorted(folder.glob("*.ipynb"))
    with tempfile.TemporaryDirectory(prefix="media-notebook-kernel-") as temporary:
        kernel = Path(temporary) / "python3"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3", "language": "python",
        }))
        for path in paths:
            print(f"Executing {path.name} with {sys.executable}", flush=True)
            nb = nbformat.read(path, as_version=4)
            manager = KernelManager(kernel_name="python3",
                                    kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]))
            client = NotebookClient(nb, km=manager, timeout=600, allow_errors=False,
                                    resources={"metadata": {"path": str(folder)}})
            try:
                client.execute(cleanup_kc=True)
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
            nbformat.validate(nb)
            nbformat.write(nb, path)
            cells = [c for c in nb.cells if c.cell_type == "code"]
            images = sum("image/png" in o.get("data", {}) for c in cells for o in c.outputs)
            print(f"Saved: {len(cells)} executed cells, {images} PNG outputs, {path.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
