"""Restore the original split locally, without running notebook code or extracting other files."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from study_split import MANIFEST_NAME, MANIFEST_SHA256, read_split


def get_manifest(source):
    if source.suffix == ".ipynb":
        notebook = json.loads(source.read_text(encoding="utf-8"))
        strings = [node.value.value for cell in notebook["cells"] if cell["cell_type"] == "code"
                   for node in ast.parse("".join(cell["source"])).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == "encoded" and isinstance(node.value, ast.Constant)]
        if len(strings) != 1:
            raise ValueError("Expected the archived baseline notebook payload")
        source = io.BytesIO(base64.b64decode(strings[0], validate=True))
    with ZipFile(source) as bundle:
        info = bundle.getinfo(MANIFEST_NAME)
        if info.file_size > 1_000_000:
            raise ValueError("Unexpected manifest size")
        data = bundle.read(info)
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The manifest differs from the original AK-inclusive split")
    return data


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here / "notebooks/Matched_Baseline_Kaggle.ipynb",
                        help="Baseline notebook or either original private input ZIP")
    parser.add_argument("--output", type=Path, default=here.parent / "artifacts" / MANIFEST_NAME)
    args = parser.parse_args()
    data = get_manifest(args.source)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise FileExistsError("Refusing to overwrite a different manifest. Choose --output.")
    else:
        with args.output.open("xb") as stream:
            stream.write(data)
    frame = read_split(args.output)
    print(f"Verified {len(frame)} images in {args.output}")
    print(frame.groupby(["split", "target"]).size().unstack())


if __name__ == "__main__":
    main()
