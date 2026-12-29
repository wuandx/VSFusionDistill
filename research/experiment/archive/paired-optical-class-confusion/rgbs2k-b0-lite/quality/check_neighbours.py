"""Describe cross-split visual similarity; filenames and hashes do not establish recording identity."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"


def perceptual_hash(filename):
    with Image.open(filename) as image:
        reduced = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        coefficients = cv2.dct(np.asarray(reduced, dtype=np.float32))[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def main():
    cv2.setNumThreads(1)
    freeze_file = DATA / "freeze.json"
    freeze = json.loads(freeze_file.read_bytes())
    assert not freeze["official_test_accessed"]
    root = Path(freeze["image_root"])
    members = freeze["membership"]
    assert not set(members["train"]) & set(members["val"])
    names = members["train"] + members["val"]

    def encode(sample):
        return tuple(perceptual_hash(root / view / (sample + ".png")) for view in ("camera", "sonar"))

    with ThreadPoolExecutor(max_workers=4) as workers:
        signatures = dict(zip(names, workers.map(encode, names)))
    matches = []
    flagged = []
    for sample in members["val"]:
        camera, sonar = signatures[sample]
        distances = []
        for candidate in members["train"]:
            rgb_other, sonar_other = signatures[candidate]
            rgb_distance = (camera ^ rgb_other).bit_count()
            sonar_distance = (sonar ^ sonar_other).bit_count()
            distances.append((max(rgb_distance, sonar_distance), rgb_distance + sonar_distance,
                              candidate, rgb_distance, sonar_distance))
            if max(rgb_distance, sonar_distance) <= 8:
                flagged.append({"val": sample, "train": candidate,
                                "camera_distance": rgb_distance, "sonar_distance": sonar_distance})
        maximum, _, closest, rgb_distance, sonar_distance = min(distances)
        matches.append({"val": sample, "train": closest, "camera_distance": rgb_distance,
                        "sonar_distance": sonar_distance, "max_distance": maximum})
    result = {
        "freeze_sha256": hashlib.sha256(freeze_file.read_bytes()).hexdigest(),
        "definition": "32x32 grayscale Lanczos, first 8x8 DCT minus DC, 63 median-thresholded bits per view; choose min of maximum two-view Hamming distances, then min sum, then sample ID",
        "interpretation": "Descriptive near-neighbour screen only. Neither the distance nor its threshold identifies a recording. Membership is unchanged.",
        "counts": {f"both_distances_at_most_{cutoff}": sum(m["max_distance"] <= cutoff for m in matches)
                   for cutoff in (0, 2, 4, 8)},
        "matches": matches,
        "all_pairs_with_both_distances_at_most_8": flagged,
    }
    output = HERE / "cross-split-neighbours.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["counts"])


if __name__ == "__main__":
    main()
