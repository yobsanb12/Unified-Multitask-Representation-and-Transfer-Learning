from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def standard_callbacks(
    output_dir: str | Path,
    patience: int | None = None,
    monitor: str = "val_loss",
    mode: str = "auto",
):
    """Checkpoint and log a run, with optional early stopping.

    Classification and captioning pass ``patience=None`` and run the full epoch
    count; detection uses early stopping.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(output_dir / "best.weights.h5"),
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "history.csv")),
    ]
    if patience is not None:
        callbacks.insert(
            1,
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=patience,
                restore_best_weights=True,
            ),
        )
    return callbacks


class BestNestedModelWeights(tf.keras.callbacks.Callback):
    """Save the nested inference model, not the outer trainer wrapper.

    Callbacks attach to the trainer, whose object structure differs from the
    standalone model that is later loaded for prediction.
    """

    def __init__(
        self,
        target_model: tf.keras.Model,
        path: str | Path,
        monitor: str = "val_loss",
        mode: str = "min",
    ) -> None:
        super().__init__()
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        self.target_model = target_model
        self.path = str(path)
        self.monitor = monitor
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        value = logs.get(self.monitor)
        if value is None:
            return
        value = float(value)
        improved = value < self.best if self.mode == "min" else value > self.best
        if improved:
            self.best = value
            self.target_model.save_weights(self.path)
