"""Data utilities for the Fish4Knowledge lab.

Step 1: download the archives, extract them, build an index.
Later steps will add: sampling 300 images/class, train/val/test split, Dataset.
"""
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def download_archives(base_url, class_ids, archive_dir):
    """Download fish_XX.tar for each class, unless it is already there.

    We first write to a temporary '.part' file and rename it at the end.
    So if the download is interrupted, we never keep a broken archive.
    """
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    for class_id in class_ids:
        archive_name = f"fish_{class_id:02d}.tar"
        archive_path = archive_dir / archive_name

        if archive_path.exists():
            print(f"[skip] {archive_name} is already downloaded.")
            continue

        url = f"{base_url}/{archive_name}"
        temporary_path = archive_dir / (archive_name + ".part")
        print(f"[download] {url}")
        urllib.request.urlretrieve(url, temporary_path)
        temporary_path.rename(archive_path)

        size_in_mb = archive_path.stat().st_size / 1e6
        print(f"           done ({size_in_mb:.1f} MB)")


def extract_archives(archive_dir, class_ids, extract_dir):
    """Extract each fish_XX.tar into its own folder: extract_dir/fish_XX/."""
    archive_dir = Path(archive_dir)
    extract_dir = Path(extract_dir)

    for class_id in class_ids:
        class_folder = extract_dir / f"fish_{class_id:02d}"
        if class_folder.exists() and any(class_folder.rglob("*")):
            print(f"[skip] {class_folder} is already extracted.")
            continue

        class_folder.mkdir(parents=True, exist_ok=True)
        archive_path = archive_dir / f"fish_{class_id:02d}.tar"
        print(f"[extract] {archive_path.name} -> {class_folder}")
        with tarfile.open(archive_path) as archive:
            # filter="data" blocks unsafe paths inside the archive (security).
            archive.extractall(class_folder, filter="data")


def parse_file_name(file_path):
    """Read the trajectory id and the fish id from the file name.

    The dataset page says files are named "<tracking id>_<fish id>".
    Images with the same tracking id show the same fish in the same video.
    We take the last two parts of the name split on "_".
    -> Check in the exploration step that this matches the real names!
    """
    name_parts = Path(file_path).stem.split("_")
    if len(name_parts) >= 2:
        trajectory_id = name_parts[-2]
        fish_id = name_parts[-1]
    else:
        # Unknown format: each image is treated as its own trajectory.
        trajectory_id = Path(file_path).stem
        fish_id = Path(file_path).stem
    return trajectory_id, fish_id


def build_image_index(extract_dir, class_ids, class_names):
    """Return a table (DataFrame) with one row per image.

    Columns: path, class_id (1..5), label (0..4), class_name,
             trajectory_id, fish_id.

    The label comes from the archive the image was in:
    every image in fish_01.tar is class 01, and so on.
    This is our ground truth for classification.
    """
    extract_dir = Path(extract_dir)
    rows = []

    # zip pairs each id with its name; enumerate gives the label 0, 1, 2...
    for label, (class_id, class_name) in enumerate(zip(class_ids, class_names)):
        class_folder = extract_dir / f"fish_{class_id:02d}"
        image_paths = sorted(
            path for path in class_folder.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for image_path in image_paths:
            trajectory_id, fish_id = parse_file_name(image_path)
            rows.append({
                "path": str(image_path),
                "class_id": class_id,
                "label": label,
                "class_name": class_name,
                # The class is added to the trajectory id, so two classes
                # can never share the same trajectory by accident.
                "trajectory_id": f"{class_id:02d}_{trajectory_id}",
                "fish_id": fish_id,
            })

    return pd.DataFrame(rows)