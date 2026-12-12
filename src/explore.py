"""Data exploration: counts, image sizes, trajectories, sample images, colours."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def count_per_class(image_index):
    """Number of images and of trajectories for each class."""
    summary = image_index.groupby(["class_id", "class_name"]).agg(
        number_of_images=("path", "count"),
        number_of_trajectories=("trajectory_id", "nunique"),
    )
    summary["images_per_trajectory"] = (
        summary["number_of_images"] / summary["number_of_trajectories"]
    ).round(1)
    return summary.reset_index()


def read_image_info(image_index, max_images_per_class=None, seed=42):
    """Add width, height and colour mode of each image.

    PIL only reads the file header here, so it is fast.
    """
    if max_images_per_class is not None:
        # Every class has more than 2000 images, so this sample size is safe.
        image_index = image_index.groupby("class_id").sample(
            n=max_images_per_class, random_state=seed)
    widths, heights, modes = [], [], []
    for image_path in image_index["path"]:
        with Image.open(image_path) as image:
            widths.append(image.width)
            heights.append(image.height)
            modes.append(image.mode)
    image_info = image_index.copy()
    image_info["width"] = widths
    image_info["height"] = heights
    image_info["mode"] = modes
    return image_info


def plot_size_distribution(image_info, save_path=None):
    """Histograms of image width and height, all classes together."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].hist(image_info["width"], bins=40, color="steelblue")
    axes[0].set_title("Image width (pixels)")
    axes[1].hist(image_info["height"], bins=40, color="seagreen")
    axes[1].set_title("Image height (pixels)")
    for axis in axes:
        axis.axvline(224, color="red", linestyle="--", label="224 (network input)")
        axis.legend()
    figure.tight_layout()
    if save_path:
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_samples(image_index, images_per_class=6, seed=42, save_path=None):
    """Grid of random images: one row per class."""
    class_ids = sorted(image_index["class_id"].unique())
    figure, axes = plt.subplots(
        len(class_ids), images_per_class,
        figsize=(2 * images_per_class, 2.2 * len(class_ids)),
    )
    for row, class_id in enumerate(class_ids):
        class_rows = image_index[image_index["class_id"] == class_id]
        samples = class_rows.sample(images_per_class, random_state=seed)
        for column, (_, sample) in enumerate(samples.iterrows()):
            axis = axes[row, column]
            axis.imshow(Image.open(sample["path"]).convert("RGB"))
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(f"{class_id:02d}\n{sample['class_name']}",
                                fontsize=8)
    figure.tight_layout()
    if save_path:
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_one_trajectory(image_index, max_images=8, seed=42, save_path=None):
    """Show several images of the same trajectory (same fish, same video).

    This shows why a random split can put near-identical images
    in both the training set and the test set.
    """
    trajectory_sizes = image_index["trajectory_id"].value_counts()
    long_trajectories = trajectory_sizes[trajectory_sizes >= max_images].index
    rng = np.random.default_rng(seed)
    chosen_trajectory = rng.choice(long_trajectories)
    trajectory_rows = image_index[image_index["trajectory_id"] == chosen_trajectory]
    trajectory_rows = trajectory_rows.head(max_images)

    figure, axes = plt.subplots(1, len(trajectory_rows),
                                figsize=(2 * len(trajectory_rows), 2.4))
    for axis, (_, row) in zip(axes, trajectory_rows.iterrows()):
        image = Image.open(row["path"]).convert("RGB")
        axis.imshow(image)
        axis.set_title(f"{image.size}", fontsize=8)
        axis.axis("off")
    figure.suptitle(f"Trajectory {chosen_trajectory} "
                    f"({trajectory_rows.iloc[0]['class_name']})")
    figure.tight_layout()
    if save_path:
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def mean_colour_per_class(image_index, max_images_per_class=200, seed=42):
    """Average R, G, B value (in [0, 1]) of each class.

    Useful later: colour attenuation removes red first.
    If a class has more red than the others, it may suffer more.
    """
    results = []
    for class_id, class_rows in image_index.groupby("class_id"):
        samples = class_rows.sample(min(len(class_rows), max_images_per_class),
                                    random_state=seed)
        channel_means = []
        for image_path in samples["path"]:
            image = np.asarray(Image.open(image_path).convert("RGB"),
                               dtype=np.float32) / 255.0
            channel_means.append(image.reshape(-1, 3).mean(axis=0))
        mean_red, mean_green, mean_blue = np.mean(channel_means, axis=0)
        results.append({
            "class_id": class_id,
            "class_name": class_rows.iloc[0]["class_name"],
            "mean_red": round(float(mean_red), 3),
            "mean_green": round(float(mean_green), 3),
            "mean_blue": round(float(mean_blue), 3),
        })
    return pd.DataFrame(results)