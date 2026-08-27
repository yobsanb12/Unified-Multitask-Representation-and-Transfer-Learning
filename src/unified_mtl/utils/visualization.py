from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no interactive backend required
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_detection(image, pred_box, true_box=None, title: str | None = None, save_path=None):
    """Draw normalized xyxy boxes over an image and optionally save the figure.

    ``image`` may be in [0,1] or [0,255]; boxes are normalized xyxy.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8 and image.max() <= 1.0:
        image = (image * 255.0).clip(0, 255).astype(np.uint8)
    h, w = image.shape[:2]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(image)

    def draw(box, label, color):
        x1, y1, x2, y2 = (float(v) for v in box)
        ax.add_patch(
            plt.Rectangle(
                (x1 * w, y1 * h),
                (x2 - x1) * w,
                (y2 - y1) * h,
                fill=False,
                linewidth=2,
                edgecolor=color,
                label=label,
            )
        )

    draw(pred_box, "prediction", "red")
    if true_box is not None:
        draw(true_box, "ground truth", "lime")
        ax.legend(loc="lower right")
    if title:
        ax.set_title(title)
    ax.axis("off")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return fig
