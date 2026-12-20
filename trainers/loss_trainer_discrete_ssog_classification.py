"""Use the existing SSOG diagnostics on the last discrete block."""

from models.SSOGViT import SSOGAttention
from trainers.loss_trainer_ssog_classification import TrainerSSOGClassification


class TrainerDiscreteSSOGClassification(TrainerSSOGClassification):
    """Classification metrics plus final-block Gaussian statistics and maps.

    SSOG diagnostic keys refer only to the last block, not averages over depth.
    The inherited attention-input hook captures that block's normalized input.
    Models with another token mixer (DiscreteSSOG_ViT ``mixer``) log the
    classification metrics only.
    """

    @property
    def ssog_attention(self):
        return self.model.blocks[-1].attn

    def on_train_epoch_end(self):
        if isinstance(self.ssog_attention, SSOGAttention):
            super().on_train_epoch_end()

    def on_validation_epoch_end(self):
        if isinstance(self.ssog_attention, SSOGAttention):
            super().on_validation_epoch_end()

    def _log_optional_ode_metrics(self, prefix, outputs, on_step):
        self.log(
            f"{prefix}/depth", float(self.model.depth),
            on_step=on_step, on_epoch=True, sync_dist=True,
        )
