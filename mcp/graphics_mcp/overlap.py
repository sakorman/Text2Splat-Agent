"""Measure adjacent feature correspondence using the local web-scan environment."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


def read_pairs(db, names):
    images = dict(db.execute("SELECT name, image_id FROM images"))
    counts = dict(db.execute("SELECT image_id, rows FROM keypoints"))
    pairs = []
    for left, right in zip(names, names[1:]):
        a, b = sorted((images[left], images[right]))
        row = db.execute("SELECT rows FROM two_view_geometries WHERE pair_id=?",
                         (a * 2147483647 + b,)).fetchone()
        matched = row[0] if row else 0
        smaller = min(counts[a], counts[b])
        pairs.append({"left": left, "right": right, "inliers": matched,
                      "matched_keypoint_fraction": round(matched / smaller, 4) if smaller else 0.0})
    return pairs


def measure(folder):
    import pycolmap
    from webscan.reconstruction import match_images
    names = [f"{index:02d}.png" for index in range(12)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "features.db"
        pycolmap.extract_features(database_path=path, image_path=folder, image_names=names,
                                  device=pycolmap.Device.cpu, extraction_options={"num_threads": 4})
        match_images(path)
        with sqlite3.connect(path) as db:
            return read_pairs(db, names)


def local_overlap(folder):
    repo = Path(os.getenv("WEBSCAN_REPO", "../web-scan")).resolve()
    python = repo / ".venv/bin/python"
    if not python.is_file():
        return None  # Remote/reused service can still recover poses at reconstruction time.
    try:
        result = subprocess.run([str(python), "-I", str(Path(__file__).resolve()), str(folder.resolve())],
                                cwd=repo, capture_output=True, check=True, timeout=90)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ValueError("本机未完成相邻视图匹配，请检查 web-scan 的 PyCOLMAP 环境") from None


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]))))
