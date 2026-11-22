"""Training-loop callbacks: progress bar without per-step GPU syncs, steady-state step rate."""
import os
import time

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import TQDMProgressBar


class MetricsBar(TQDMProgressBar):
    """TQDM bar whose metrics come from trainer.callback_metrics at refresh time. Lightning converts every
    `prog_bar=True` metric to a Python float after each step (a GPU sync per metric), so the training metrics are
    logged with prog_bar=False and read here every refresh_rate steps instead."""

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)  # v_num and the prog_bar=True (validation) metrics
        for k, v in trainer.callback_metrics.items():
            if k not in items:
                items[k] = v.item() if torch.is_tensor(v) else v
        return items


class StepRateCallback(pl.Callback):
    """Prints the steady-state training step rate of each epoch (steps from `skip` on, excluding the first batches'
    warmup), measured on the host clock; the progress bar's rate is the cumulative average.
    NAVSIM_CPROFILE=<file>: cProfile of rank 0's main thread over the same steps."""

    def __init__(self, skip: int = 100):
        self.skip = skip
        self._t0 = None
        self._n = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == self.skip:
            self._t0, self._n = time.perf_counter(), 0
            if os.getenv("NAVSIM_CPROFILE") and trainer.is_global_zero:
                import cProfile
                self._prof = cProfile.Profile()
                self._prof.enable()
        elif self._t0 is not None:
            self._n += 1

    def on_train_epoch_end(self, trainer, pl_module):
        if self._t0 is not None and self._n > 0 and trainer.is_global_zero:
            dt = time.perf_counter() - self._t0
            print(f"\nepoch {trainer.current_epoch}: steady-state {self._n / dt:.2f} it/s "
                  f"({self._n} steps after step {self.skip} in {dt:.0f} s, {dt / self._n * 1e3:.1f} ms/step)", flush=True)
            if getattr(self, "_prof", None) is not None:
                self._prof.disable()
                self._prof.dump_stats(os.environ["NAVSIM_CPROFILE"])
                print(f"cProfile of the {self._n} steady-state steps: {os.environ['NAVSIM_CPROFILE']}", flush=True)
                self._prof = None
        self._t0 = None
