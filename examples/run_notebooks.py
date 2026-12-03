"""Execute each example with a separate kernel using this Python interpreter."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import AsyncKernelManager
import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Save the executed copies here.")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(directory.glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        with TemporaryDirectory() as runtime:
            kernel = AsyncKernelManager(kernel_name="python3", transport="ipc",
                                        ip=str(Path(runtime) / "kernel"))
            kernel.kernel_spec.argv[0] = sys.executable
            client = NotebookClient(notebook, km=kernel, timeout=180,
                                    resources={"metadata": {"path": str(directory)}})
            client.execute(cleanup_kc=True)
        if args.output_dir:
            nbformat.write(notebook, args.output_dir / path.name)
        print(f"PASS {path.name}", flush=True)


if __name__ == "__main__":
    main()
