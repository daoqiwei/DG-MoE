import torch
import torch.nn as nn
import torch.nn.functional as F


class ConsistencyLoss(nn.Module):
    """
    KL( stopgrad(p_w) || p_s )
    - temperature scaling
    - confidence threshold mask on teacher p_w
    """

    def __init__(self, temperature=1.0, conf_thresh=0.6):
        super().__init__()
        assert temperature > 0
        self.t = float(temperature)
        self.conf_thresh = float(conf_thresh)

    def forward(self, logits_w, logits_s):
        t = self.t

        with torch.no_grad():
            p_w = F.softmax(logits_w / t, dim=1)  # teacher probs
            conf = p_w.max(dim=1).values
            mask = conf >= self.conf_thresh  # [B] bool

        log_p_s = F.log_softmax(logits_s / t, dim=1)

        if mask.any():
            loss_kl = F.kl_div(log_p_s[mask], p_w[mask], reduction="batchmean")
        else:
            loss_kl = logits_w.new_zeros(())

        loss_kl = loss_kl * (t * t)

        stats = {
            "mask_ratio": mask.float().mean().item(),
            "num_kept": int(mask.sum().item()),
            "num_total": int(mask.numel()),
        }
        return loss_kl, stats
