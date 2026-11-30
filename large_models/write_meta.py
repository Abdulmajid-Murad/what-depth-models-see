"""Writes the meta.json the scorer needs beside a one-sequence prediction (p1.npz) made by pi4_clip.py,
depthcrafter_clip.py, iris_z_clip.py or to_pred_lotus2.py; the facts of the run come from p1.json beside it.
Standard library only.

    python write_meta.py FOLDER KEY FAMILY PRECISION HOW [REPO_DIR]

FOLDER is pred/<set>/<key>/<setting>; REPO_DIR is the model's checkout (its commit goes into meta.json);
DEPTH_MACHINE names the machine (default "rented RTX A6000 48 GB").
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

folder, key, family, precision, how = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
repo = Path(sys.argv[6]) if len(sys.argv) > 6 else None
commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if repo else None
info = json.loads((folder / "p1.json").read_text()) if (folder / "p1.json").exists() else {}
meta = {"key": key, "family": family, "repo": repo.name if repo else None, "repo_commit": commit or None, "weights": how, "precision": precision,
        "options": {"how": how}, "setting": folder.name, "set": folder.parent.parent.name, "folder": folder.name, "known_k": False,
        "machine": os.environ.get("DEPTH_MACHINE", "rented RTX A6000 48 GB"), "sequences": {"p1": info},
        "finished": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
(folder / "meta.json").write_text(json.dumps(meta, indent=1))
print("meta.json written for", folder)
