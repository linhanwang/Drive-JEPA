from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch


class EMACallback(pl.Callback):
    """
    Exponential moving average of the LightningModule weights (parameters and float buffers such as BN stats).
    Validation runs on the EMA weights, and checkpoints store them as "state_dict" (the raw training weights go to
    "state_dict_raw"), so val metrics, best-checkpoint selection and anything loading "state_dict" use the EMA model.
    Resuming (trainer.fit(ckpt_path=...)) restores the raw weights into the module and the EMA weights into the callback.
    """

    def __init__(self, decay: float = 0.9999):
        self.decay = decay
        self.num_updates = 0
        self.ema: Optional[Dict[str, torch.Tensor]] = None  # same keys/order as pl_module.state_dict()
        self._live = None  # the module's own tensors (state_dict() shares their storage; updates are in-place)
        self._raw: Optional[Dict[str, torch.Tensor]] = None  # training weights, while the EMA weights are swapped in

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._live is None:  # first step: module is on its device by now
            state = pl_module.state_dict()
            if self.ema is None:
                self.ema = {k: v.detach().clone() for k, v in state.items()}
            else:  # resumed: EMA weights from the checkpoint (loaded on the CPU)
                assert list(self.ema) == list(state), "EMA keys differ from the module"
                self.ema = {k: e.to(device=v.device, dtype=v.dtype) for (k, e), v in zip(self.ema.items(), state.values())}
            self._live = list(state.values())

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))  # warmup: follow early weights
        ema_f, live_f = [], []
        for e, v in zip(self.ema.values(), self._live):
            if e.is_floating_point():
                ema_f.append(e)
                live_f.append(v)
            else:
                e.copy_(v)
        torch._foreach_mul_(ema_f, decay)
        torch._foreach_add_(ema_f, live_f, alpha=1 - decay)

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.ema is not None:
            self._raw = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}
            pl_module.load_state_dict(self.ema)

    def on_validation_epoch_end(self, trainer, pl_module):
        if self._raw is not None:
            pl_module.load_state_dict(self._raw)
            self._raw = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint: Dict[str, Any]):
        if self.ema is not None:
            checkpoint["state_dict_raw"] = self._raw if self._raw is not None else checkpoint["state_dict"]
            checkpoint["state_dict"] = dict(self.ema)
            checkpoint["ema_num_updates"] = self.num_updates

    def on_load_checkpoint(self, trainer, pl_module, checkpoint: Dict[str, Any]):
        # called after Lightning loaded checkpoint["state_dict"] (= the EMA weights) into the module
        if "state_dict_raw" in checkpoint:
            self.ema = {k: v.detach().clone() for k, v in checkpoint["state_dict"].items()}
            pl_module.load_state_dict(checkpoint["state_dict_raw"])
            self.num_updates = checkpoint.get("ema_num_updates", checkpoint.get("global_step", 0))
            self._live = None

