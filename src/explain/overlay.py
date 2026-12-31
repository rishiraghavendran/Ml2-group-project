import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data.tags import apply_version
from src.explain.run_explanations import map_folder
from src.train.settings import root_folder


def example_images(per_label=4):
    table = pd.read_csv(root_folder("DATA_ROOT") / "splits" / "cardiomegaly_split.csv")
    table = table[table["in_occlusion_set"]].sort_values(["label", "image_id"], ascending=[False, True])
    return table.groupby("label", sort=False).head(per_label)[["image_id", "label"]]


def tagged_array(image_id):
    path = root_folder("DATA_ROOT") / "images_224" / image_id
    return apply_version(np.asarray(Image.open(path).convert("L"), dtype=np.uint8), "tag")


def blend(image, heat):
    gray = np.repeat(image[:, :, None] / 255, 3, axis=2)
    colors = plt.get_cmap("inferno")(heat)[:, :, :3]
    opacity = 0.6 * np.sqrt(heat)[:, :, None]
    return (1 - opacity) * gray + opacity * colors


def save_overlays(run_name, method="gradcam", per_label=4):
    tag = np.load(root_folder("DATA_ROOT") / "masks" / "tag_mask.npy")
    examples = example_images(per_label)
    figure, axes = plt.subplots(2, len(examples), figsize=(2.2 * len(examples), 4.8), squeeze=False)
    for column, row in enumerate(examples.itertuples()):
        image = tagged_array(row.image_id)
        positive = np.maximum(np.load(map_folder(run_name, method) / f"{row.image_id}.npy"), 0)
        scaled = positive / positive.max() if positive.max() > 0 else positive
        axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[1, column].imshow(blend(image, scaled))
        for axis in axes[:, column]:
            axis.axis("off")
        axes[1, column].contour(tag, levels=[0.5], colors="cyan", linewidths=1)
        axes[0, column].set_title("cardiomegaly" if row.label else "no cardiomegaly", fontsize=9)
    figure.suptitle(f"{run_name}, {method}", fontsize=11)
    figure.tight_layout()
    path = root_folder("OUTPUT_ROOT") / "figures" / "overlays" / f"{run_name}_{method}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--method", default="gradcam")
    arguments = parser.parse_args()
    for run_name in arguments.runs:
        print(save_overlays(run_name, arguments.method))


if __name__ == "__main__":
    main()
