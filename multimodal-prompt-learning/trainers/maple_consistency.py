import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from yacs.config import CfgNode as CN

from dassl.data import DataManager
from dassl.data.transforms.transforms import build_transform
from dassl.engine import TRAINER_REGISTRY
from dassl.metrics import compute_accuracy

from trainers.maple import MaPLe
from modules.mid_transform import build_mid_transform


def extend_cfg(cfg):
    cfg.TRAINER.CONSISTENCY = CN()
    cfg.TRAINER.CONSISTENCY.ENABLED = True
    cfg.TRAINER.CONSISTENCY.LAMBDA = 0.3
    cfg.TRAINER.CONSISTENCY.TAU = 0.7
    cfg.TRAINER.CONSISTENCY.RAMP_EPOCHS = 2
    cfg.TRAINER.CONSISTENCY.USE_KL = True
    cfg.TRAINER.CONSISTENCY.AUG = "weak_mid"
    cfg.TRAINER.CONSISTENCY.EVERY_N_STEPS = 1


@TRAINER_REGISTRY.register()
class MaPLeConsistency(MaPLe):
    """
    MVP:
      loss = CE(logits_w, y) + lambda * KL( stopgrad(p_w) || p_s )

    Design notes:
    - Do NOT modify original CustomCLIP.forward() which returns CE when training.
    - We compute logits by reproducing the logits path (prompt_learner -> text_encoder -> image_encoder).
    - Data: use DataManager(custom_tfm_train=[weak,mid]); default DatasetWrapper will yield img/img2.
    """

    def __init__(self, cfg):
        c = cfg.TRAINER.CONSISTENCY if hasattr(cfg.TRAINER, "CONSISTENCY") else cfg.TRAIN.CONSISTENCY
        self.cons_enabled = bool(c.ENABLED)
        self.lam = float(c.LAMBDA)
        self.tau = float(c.TAU)
        self.use_kl = bool(c.USE_KL)
        self.cons_aug = str(c.AUG).lower()
        self.ramp_epochs = max(1, int(c.RAMP_EPOCHS))
        self.every_n = max(1, int(c.EVERY_N_STEPS)) if hasattr(c, "EVERY_N_STEPS") else 1
        super().__init__(cfg)

    def build_data_loader(self):
        cfg = self.cfg
        if not self.cons_enabled:
            super().build_data_loader()
            return

        weak_tfm = build_transform(cfg, is_train=True)  # uses cfg.INPUT.TRANSFORMS
        if self.cons_aug == "weak_mid":
            student_tfm = build_mid_transform(cfg)
        elif self.cons_aug == "augmix":
            from modules.strong_transform_augmix import build_strong_transform

            student_tfm = build_strong_transform(cfg)
        else:
            raise ValueError(
                f"Unknown TRAINER.CONSISTENCY.AUG={self.cons_aug}. "
                "Use 'weak_mid' (default) or 'augmix'."
            )

        dm = DataManager(
            cfg,
            custom_tfm_train=[weak_tfm, student_tfm],
            dataset_wrapper=None  # keep default DatasetWrapper (it supports list transforms => img/img2)
        )

        self.dm = dm
        self.train_loader_x = dm.train_loader_x
        self.train_loader_u = dm.train_loader_u
        self.val_loader = dm.val_loader
        self.test_loader = dm.test_loader
        self.num_classes = dm.num_classes
        self.num_source_domains = dm.num_source_domains
        self.lab2cname = dm.lab2cname

    def parse_batch_train(self, batch):
        img_w = batch["img"].to(self.device)  # weak view
        # If consistency is disabled, DataManager may provide only one view.
        img_m = batch["img2"].to(self.device) if "img2" in batch else img_w
        y = batch["label"].to(self.device)
        return img_w, img_m, y

    def _unwrap(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _forward_text_side(self):
        m = self._unwrap()
        tokenized_prompts = m.tokenized_prompts

        prompts, shared_ctx, deep_text, deep_vision = m.prompt_learner()
        text_features = m.text_encoder(prompts, tokenized_prompts, deep_text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features, shared_ctx, deep_vision

    def _forward_image_side(self, image, shared_ctx, deep_vision):
        m = self._unwrap()
        image_features = m.image_encoder(image.type(m.dtype), shared_ctx, deep_vision)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features

    def _logits_from_feats(self, image_features, text_features):
        m = self._unwrap()
        logit_scale = m.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        return logits

    def _consistency_loss(self, logits_teacher, logits_student):
        with torch.no_grad():
            p_t = F.softmax(logits_teacher.detach(), dim=1)
            conf = p_t.max(dim=1).values
            mask = conf >= self.tau

        if mask.any():
            if self.use_kl:
                log_p_s = F.log_softmax(logits_student, dim=1)
                loss = F.kl_div(log_p_s[mask], p_t[mask], reduction="batchmean")
            else:
                pseudo = p_t.argmax(dim=1)
                loss = F.cross_entropy(logits_student[mask], pseudo[mask], reduction="mean")
        else:
            loss = logits_teacher.new_zeros(())

        stats = {
            "mask_ratio": mask.float().mean().item(),
            "num_kept": int(mask.sum().item()),
            "num_total": int(mask.numel()),
        }
        return loss, stats

    def _cons_weight(self):
        r = min(1.0, float(self.epoch) / float(self.ramp_epochs))
        return self.lam * r

    def forward_backward(self, batch):
        img_w, img_m, y = self.parse_batch_train(batch)
        cons_w = self._cons_weight()

        do_cons = (
            self.cons_enabled and cons_w > 0
            and ((self.batch_idx + 1) % self.every_n == 0)
        )

        optim = self.optim
        scaler = self.scaler
        prec = self.cfg.TRAINER.MAPLE.PREC

        if prec == "amp":
            with autocast():
                text_features, shared_ctx, deep_vision = self._forward_text_side()

                imgf_w = self._forward_image_side(img_w, shared_ctx, deep_vision)
                logits_w = self._logits_from_feats(imgf_w, text_features)
                loss_ce = F.cross_entropy(logits_w, y)

                if do_cons:
                    imgf_m = self._forward_image_side(img_m, shared_ctx, deep_vision)
                    logits_m = self._logits_from_feats(imgf_m, text_features)
                    # weak -> mid (teacher -> student), teacher stop-grad
                    loss_kl, st = self._consistency_loss(logits_w, logits_m)
                else:
                    loss_kl = logits_w.new_zeros(())
                    st = {"mask_ratio": 0.0, "num_kept": 0, "num_total": int(y.numel())}

                loss = loss_ce + cons_w * loss_kl

            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            text_features, shared_ctx, deep_vision = self._forward_text_side()

            imgf_w = self._forward_image_side(img_w, shared_ctx, deep_vision)
            logits_w = self._logits_from_feats(imgf_w, text_features)
            loss_ce = F.cross_entropy(logits_w, y)

            if do_cons:
                imgf_m = self._forward_image_side(img_m, shared_ctx, deep_vision)
                logits_m = self._logits_from_feats(imgf_m, text_features)
                loss_kl, st = self._consistency_loss(logits_w, logits_m)
            else:
                loss_kl = logits_w.new_zeros(())
                st = {"mask_ratio": 0.0, "num_kept": 0, "num_total": int(y.numel())}

            loss = loss_ce + cons_w * loss_kl

            optim.zero_grad()
            loss.backward()
            optim.step()

        acc = compute_accuracy(logits_w, y)[0].item()
        loss_summary = {
            "loss": loss.item(),
            "loss_ce": loss_ce.item(),
            "loss_cons": loss_kl.item(),
            "acc": acc,
            "cons_mask_ratio": st["mask_ratio"],
            "cons_w": cons_w,
            "cons_kept": st["num_kept"],
            "cons_total": st["num_total"],
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary
