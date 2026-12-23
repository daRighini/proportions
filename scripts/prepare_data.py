"""Download the data used to calibrate and evaluate the reference ranges.

Fetches into .cache/ (about 750 MB):
  * COCO 2017 keypoint annotations and the photos of two sets of real people:
      - "upright": fully visible, standing upright (used for calibration),
      - "other_poses": fully visible, any other pose (used only for evaluation),
  * anthropometric survey files (AnthroKids 1977, ANSUR II).

Only derived statistics are shipped with the app; no image leaves .cache/.
"""

import json
import random
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / ".cache"
COCO, ANTHRO = CACHE / "coco", CACHE / "anthro"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS = "annotations/person_keypoints_train2017.json"
SURVEYS = {
    "anthrokids.csv": "https://math.nist.gov/~SRessler/anthrokids/orig77/individuals.csv",
    "ansur_male.csv": "https://tools.openlab.psu.edu/publicData/ANSUR_II_MALE_Public.csv",
    "ansur_female.csv": "https://tools.openlab.psu.edu/publicData/ANSUR_II_FEMALE_Public.csv",
}
OTHER_POSES_SAMPLE = 700


def angle_from_vertical(a: np.ndarray, b: np.ndarray) -> float:
    v = b - a
    return float(np.degrees(np.arctan2(abs(v[0]), v[1])))


def select_people(annotations: dict) -> tuple[list[dict], list[dict]]:
    images = {i["id"]: i for i in annotations["images"]}
    upright, others = [], []
    for a in annotations["annotations"]:
        if a["iscrowd"] or a["num_keypoints"] != 17:
            continue
        k = np.array(a["keypoints"], float).reshape(17, 3)
        if not (k[:, 2] == 2).all():  # every joint labelled and visible
            continue
        im = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        item = dict(image_id=a["image_id"], file=im["file_name"], url=im["coco_url"], W=im["width"], H=im["height"],
                    bbox=a["bbox"], kpts=a["keypoints"])
        p = k[:, :2]
        mid_sh, mid_hip = (p[5] + p[6]) / 2, (p[11] + p[12]) / 2
        ordered = p[0, 1] < mid_sh[1] < mid_hip[1] < p[[13, 14], 1].mean() < p[[15, 16], 1].mean()
        in_frame = y >= 0.02 * im["height"] and y + h <= 0.98 * im["height"]
        legs = max(angle_from_vertical(p[11], p[13]), angle_from_vertical(p[12], p[14]),
                   angle_from_vertical(p[13], p[15]), angle_from_vertical(p[14], p[16]))
        if h >= 240 and in_frame and ordered and angle_from_vertical(mid_sh, mid_hip) <= 12 and legs <= 20:
            upright.append(item)
        elif h >= 200:
            others.append(item)
    random.Random(0).shuffle(others)
    return upright, others[:OTHER_POSES_SAMPLE]


def main():
    ANTHRO.mkdir(parents=True, exist_ok=True)
    (COCO / "images").mkdir(parents=True, exist_ok=True)
    for name, url in SURVEYS.items():
        if not (ANTHRO / name).exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, ANTHRO / name)

    if not (COCO / ANNOTATIONS).exists():
        print("downloading COCO annotations (about 250 MB)")
        archive = COCO / "annotations.zip"
        urllib.request.urlretrieve(ANNOTATIONS_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extract(ANNOTATIONS, COCO)
        archive.unlink()

    upright, others = select_people(json.load(open(COCO / ANNOTATIONS)))
    json.dump(upright, open(COCO / "upright.json", "w"))
    json.dump(others, open(COCO / "other_poses.json", "w"))
    print(f"selected {len(upright)} upright people and {len(others)} in other poses")

    missing = sorted({i["url"] for i in upright + others if not (COCO / "images" / i["file"]).exists()})
    if missing:
        print(f"downloading {len(missing)} photos")
        subprocess.run(["xargs", "-P", "16", "-n", "1", "curl", "-s", "-m", "60", "-O"],
                       input="\n".join(missing), text=True, cwd=COCO / "images", check=True)


if __name__ == "__main__":
    main()
