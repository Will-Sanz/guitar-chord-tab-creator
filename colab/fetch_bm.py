"""Fetch one pinned, training-split image per original B-minor photograph."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("scratch/award_train")
REV = "4781653699f22293e7ee6109871565595737b1a5"
REPO = "https://huggingface.co/datasets/dduka/guitar-chords"


def main():
    folder = ROOT / "bm-public"
    folder.mkdir(parents=True, exist_ok=True)
    tree_url = f"https://huggingface.co/api/datasets/dduka/guitar-chords/tree/{REV}/train/Bm?limit=200"
    with urlopen(tree_url, timeout=45) as response:
        entries = json.load(response)
    originals = {}
    for entry in sorted(entries, key=lambda r: r["path"]):
        if entry["type"] == "file" and entry["path"].startswith("train/Bm/Bm_") and ".rf." in entry["path"]:
            originals.setdefault(Path(entry["path"]).name.split(".rf.")[0], entry)

    def fetch(item):
        original, entry = item
        name = entry["lfs"]["oid"]
        local = folder / (name + ".jpg")
        if not local.is_file():
            with urlopen(f"{REPO}/resolve/{REV}/{entry['path']}", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != name:
                raise ValueError(f"Source checksum mismatch {entry['path']}")
            local.write_bytes(data)
        return dict(original=original, remote=entry["path"], sha256=name, local=local.name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, sorted(originals.items())))
    (ROOT / "bm_public.json").write_text(json.dumps(rows, indent=1)+"\n")
    print(len(rows), "original B minor training photographs", flush=True)


if __name__ == "__main__":
    main()
