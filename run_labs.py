"""Выполнение пяти лабораторных и итогового ноутбука по порядку."""

import sys
from argparse import ArgumentParser
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Сохранить новые выводы в ноутбуках")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    notebooks = sorted(root.glob("0[1-6]_*.ipynb"))
    if len(notebooks) != 6:
        raise FileNotFoundError("Ожидается пять лабораторных ноутбуков и итоговый.")

    for path in notebooks:
        print(f"Запуск {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [
            sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}",
        ]
        NotebookClient(
            notebook, km=manager, timeout=600,
            resources={"metadata": {"path": str(root)}},
        ).execute(cleanup_kc=True)
        if args.write:
            nbformat.write(notebook, path)
        print(f"Готово {path.name}", flush=True)


if __name__ == "__main__":
    main()
