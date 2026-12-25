"""打包 Colab 所需的代码和笔记本，不包含录像、模型或本机环境。"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".yaml", ".yml", ".ipynb", ".js", ".css", ".html", ".svg"}
SKIP = {"__pycache__", "reports", "checkpoints", "node_modules"}


def pack(root=ROOT):
    root = Path(root)
    target = root / "colab_bundle" / "code.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for folder in ("src", "scripts", "configs", "notebooks"):
            for path in sorted((root / folder).rglob("*")):
                rel = path.relative_to(root)
                if any(part.startswith(".") or part in SKIP for part in rel.parts):
                    continue
                if path.is_file() and not path.is_symlink() and path.suffix in SUFFIXES:
                    archive.write(path, rel.as_posix())
    return target


if __name__ == "__main__":
    output = pack()
    print(f"{output} ({output.stat().st_size:,} bytes)")
