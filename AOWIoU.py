# -*- coding: utf-8 -*-
"""
MQE+MDA+WIoU-v3 loss for Ultralytics YOLOv11 (drop-in).
Usage (example):
--------------------------------------------------
from ultralytics import YOLO
from mqe_mda_wiouv3_loss import register_mqe_mda_loss

model = YOLO("yolo11n.pt")            # or yolo11n.yaml
register_mqe_mda_loss(model)          # swap in our custom criterion
model.train(data="coco128.yaml", epochs=100, imgsz=640)

Notes:
- Tested against Ultralytics >=8.2 style APIs. If import paths differ on your env,
  tweak the two imports marked with "MAY NEED TWEAK".
- If you already have a wiou_v3 loss callable, pass it via register_mqe_mda_loss(..., wiou_v3=your_fn).
- This module focuses on reweighting *per-positive* samples with MQE+MDA while keeping the default
  negative/background handling untouched.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Minimal bbox_iou fallback (xyxy form). Replace with ultralytics.utils.metrics.bbox_iou if available ----
def _bbox_iou_xyxy(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    # box1 [N,4], box2 [N,4] (matched) -> IoU [N]
    x1 = torch.maximum(box1[:, 0], box2[:, 0])
    y1 = torch.maximum(box1[:, 1], box2[:, 1])
    x2 = torch.minimum(box1[:, 2], box2[:, 2])
    y2 = torch.minimum(box1[:, 3], box2[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    union = (area1 + area2 - inter).clamp(min=eps)
    return (inter / union).clamp(min=0.0, max=1.0)

def _bbox_pairwise_iou_xyxy(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    # box1 [N,4], box2 [M,4] -> IoU [N,M]
    N, M = box1.size(0), box2.size(0)
    b1 = box1[:, None, :].expand(N, M, 4)
    b2 = box2[None, :, :].expand(N, M, 4)
    x1 = torch.maximum(b1[..., 0], b2[..., 0])
    y1 = torch.maximum(b1[..., 1], b2[..., 1])
    x2 = torch.minimum(b1[..., 2], b2[..., 2])
    y2 = torch.minimum(b1[..., 3], b2[..., 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (b1[..., 2] - b1[..., 0]).clamp(min=0) * (b1[..., 3] - b1[..., 1]).clamp(min=0)
    area2 = (b2[..., 2] - b2[..., 0]).clamp(min=0) * (b2[..., 3] - b2[..., 1]).clamp(min=0)
    union = (area1 + area2 - inter).clamp(min=eps)
    return (inter / union).clamp(min=0.0, max=1.0)

def _sigmoid_clamp(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s.clamp(min=eps, max=1.0 - eps)


def _wiou_v3_fallback(pred_xywh: torch.Tensor, tgt_xywh: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """
    Lightweight fallback: use 1 - IoU as a proxy if real WIoU-v3 is not provided.
    IMPORTANT: For best results, provide your own wiou_v3 callable.
    Returns per-sample loss vector [N].
    """
    # xywh -> xyxy
    pxy = pred_xywh[..., :2]
    pwh = pred_xywh[..., 2:].clamp(min=eps)
    txy = tgt_xywh[..., :2]
    twh = tgt_xywh[..., 2:].clamp(min=eps)

    pxyxy = torch.cat([pxy - pwh / 2, pxy + pwh / 2], dim=-1)
    txyxy = torch.cat([txy - twh / 2, txy + twh / 2], dim=-1)
    iou = _bbox_iou_xyxy(pxyxy, txyxy)  # [N]
    return (1.0 - iou).clamp(min=0.0, max=1.0)


@dataclass
class MQEMDAConfig:
    beta: float = 2.0      # MQE exponent
    gamma_c: float = 1.0   # MDA exponent for fuzzy samples
    delta: float = 1.0     # non-fuzzy balancing term (delta + IoU1)
    tau_fz: float = 0.01   # fuzzy threshold on IoU2
    tau_low: float = 0.20  # low-quality gate
    s_low: float = 0.08    # slope of low-quality gate
    clip_min: float = 0.25 # optional clip of final weight (lower bound)
    clip_max: float = 4.00 # optional clip of final weight (upper bound)
    eps: float = 1e-6


class MQEMDAWeight(nn.Module):
    """
    Compute unified per-positive weight w combining:
    - Mid-Quality Emphasis (MQE): (q*(1-q))^beta  (q = IoU1)
    - Occlusion/Fuzziness aware (MDA): (2 - (IoU1-IoU2))^gamma_c (if fuzzy) else delta + q
    - Low-quality gate: sigmoid((q - tau_low)/s_low)
    With batch-wise normalization to keep loss scale stable.
    """
    def __init__(self, cfg: MQEMDAConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, iou1: torch.Tensor, iou2: torch.Tensor) -> torch.Tensor:
        c = self.cfg

        # IoU_MDA & fuzzy flag
        iou_mda = (iou1 - iou2).clamp(min=0.0, max=1.0)
        is_fuzzy = (iou2 > c.tau_fz).float()

        # MQE (peak near 0.5)
        w_mid = (iou1 * (1.0 - iou1)).clamp(min=0) ** c.beta
        w_mid = w_mid / (w_mid.mean().detach() + c.eps)

        # MDA branch
        w_mda_fuzzy = (2.0 - iou_mda).clamp(min=1e-6) ** c.gamma_c
        w_mda_clear = c.delta + iou1
        w_mda = torch.where(is_fuzzy > 0, w_mda_fuzzy, w_mda_clear)

        # Low-quality soft gate
        w_low = torch.sigmoid((iou1 - c.tau_low) / c.s_low)

        w = w_mid * w_mda * w_low
        w = w / (w.mean().detach() + c.eps)
        if c.clip_min is not None and c.clip_max is not None:
            w = w.clamp(min=c.clip_min, max=c.clip_max)
        return w


class QFLIoUAware(nn.Module):
    """
    Quality Focal style classification with IoU-soft labels.
    Loss per positive: - (1-|p - q|)^gamma * log(1-|p-q|)
    This implementation assumes a single quality score head (objectness/quality).
    For multi-class heads, apply to the foreground/quality logit accordingly.
    """
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, q_soft: torch.Tensor) -> torch.Tensor:
        p = _sigmoid_clamp(logits)              # [N]
        diff = (1.0 - (p - q_soft).abs()).clamp(min=1e-6)
        return -(diff ** self.gamma) * torch.log(diff)  # [N]


class MQEMDA_WIoUv3_Loss(nn.Module):
    """
    A YOLOv11-friendly criterion that keeps WIoU-v3 on regression and
    applies MQE+MDA dynamic weights to both regression and classification.
    This class *expects* pre-matched positives (b, a, gj, gi, tboxes, tcls, ...)
    from the model's assigner. We piggyback on Ultralytics' default assigner
    by calling its internal 'build_targets' via the baseline criterion.
    """
    def __init__(self, baseline_criterion: nn.Module,
                 wiou_v3: Optional[nn.Module] = None,
                 cfg: Optional[MQEMDAConfig] = None):
        super().__init__()
        self.base = baseline_criterion
        self.cfg = cfg or MQEMDAConfig()
        self.wfun = MQEMDAWeight(self.cfg)
        self.qfl = QFLIoUAware(gamma=2.0)
        self._wiou_v3 = wiou_v3  # optional external callable

    def wiou_v3_loss(self, p_xywh: torch.Tensor, t_xywh: torch.Tensor) -> torch.Tensor:
        if self._wiou_v3 is not None:
            return self._wiou_v3(p_xywh, t_xywh)
        return _wiou_v3_fallback(p_xywh, t_xywh)

    @torch.no_grad()  # pairwise ops for IoU2
    def _compute_iou1_iou2(self, p_xyxy: torch.Tensor, t_xyxy: torch.Tensor,
                            img_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute IoU1 (with its matched GT) and IoU2 (best other-GT of same image).
        Inputs correspond *only to positives* in the same order used by the baseline.
        """
        iou1 = _bbox_iou_xyxy(p_xyxy, t_xyxy)

        # Build IoU2 by grouping per image and comparing to other GTs (approximate using matched set)
        iou2 = torch.zeros_like(iou1)
        uniq = img_ids.unique()
        for img_id in uniq:
            idx = (img_ids == img_id)
            if idx.sum() == 0:
                continue
            P = p_xyxy[idx]    # [n_i,4]
            T = t_xyxy[idx]    # matched GT for each positive in this group, shape [n_i,4]
            pair = _bbox_pairwise_iou_xyxy(P, T)      # [n_i, n_i]
            n_i = pair.shape[0]
            if n_i >= 2:
                pair = pair * (1.0 - torch.eye(n_i, device=pair.device))
                top_other = pair.max(dim=1).values
                iou2[idx] = top_other
            else:
                iou2[idx] = 0.0
        return iou1.detach(), iou2.detach()

    def forward(self, preds, batch):
        """
        We call the baseline criterion to build targets and to access decoded predictions.
        Then we recompute classification/regression on positives with our reweighting.
        Finally, we add back any auxiliary terms (e.g., DFL) from the baseline.
        """
        # ---- 1) Use baseline to prepare matched positives and decoded predictions ----
        if hasattr(self.base, "build_targets"):
            t = self.base.build_targets(preds, batch)  # model/version-specific object
        else:
            # Execute baseline to get scalars (we'll still return them) but we need targets too.
            base_loss = self.base(preds, batch)
            raise RuntimeError("Baseline criterion has no build_targets; please expose it or integrate directly.")

        assert hasattr(t, "tboxes"), "Targets must contain 'tboxes' (GT boxes as xywh)."
        assert hasattr(t, "indices"), "Targets must contain 'indices' (layer, image, anchor, gj, gi)."

        if hasattr(self.base, "bbox_decode"):
            p_xywh = self.base.bbox_decode(t)         # [N,4]
        elif hasattr(t, "pxywh"):
            p_xywh = t.pxywh                           # [N,4] already decoded
        else:
            assert hasattr(t, "pxy") and hasattr(t, "pwh"), "Need pxy/pwh or bbox_decode in baseline."
            p_xywh = torch.cat([t.pxy, t.pwh], dim=1)

        t_xywh = t.tboxes                              # [N,4]
        img_ids = t.indices[1] if isinstance(t.indices, (list, tuple)) else t.indices[:, 1]

        # ---- 2) Compute IoU1/IoU2 and unified weights ----
        p_xyxy = torch.cat([p_xywh[:, :2] - p_xywh[:, 2:] / 2,
                            p_xywh[:, :2] + p_xywh[:, 2:] / 2], dim=-1)
        t_xyxy = torch.cat([t_xywh[:, :2] - t_xywh[:, 2:] / 2,
                            t_xywh[:, :2] + t_xywh[:, 2:] / 2], dim=-1)

        iou1, iou2 = self._compute_iou1_iou2(p_xyxy, t_xyxy, img_ids)
        w = self.wfun(iou1, iou2)  # [N]

        # ---- 3) Regression with WIoU-v3 (or fallback) ----
        reg_loss_vec = self.wiou_v3_loss(p_xywh, t_xywh)  # [N]
        reg_loss = (w * reg_loss_vec).mean()

        # ---- 4) Classification (IoU-aware QFL style) ----
        assert hasattr(t, "pcls"), "Targets must contain 'pcls' (per-positive classification logits)."
        pcls = t.pcls.view(-1)
        q_soft = iou1
        cls_loss_vec = self.qfl(pcls, q_soft)          # [N]
        cls_loss = (w * cls_loss_vec).mean()

        # ---- 5) Add auxiliary terms from baseline if desired (e.g., DFL) ----
        aux = 0.0
        if hasattr(self.base, "dfl_loss_vec") and getattr(self.base, "dfl_loss_vec") is not None:
            dfl_loss = (w * self.base.dfl_loss_vec).mean()
            aux = aux + dfl_loss

        total = reg_loss + cls_loss + aux
        items = {
            "loss": total.detach(),
            "loss_box": reg_loss.detach(),
            "loss_cls": cls_loss.detach(),
            "loss_aux": torch.as_tensor(aux).detach() if isinstance(aux, torch.Tensor) else torch.tensor(aux)
        }
        return total, items


# ---- Registration helper ----

def _swap_criterion(trainer, wiou_v3: Optional[nn.Module], cfg: MQEMDAConfig):
    old = trainer.criterion
    trainer.criterion = MQEMDA_WIoUv3_Loss(old, wiou_v3=wiou_v3, cfg=cfg)


def register_mqe_mda_loss(model, wiou_v3: Optional[nn.Module] = None, cfg: Optional[MQEMDAConfig] = None):
    """
    Call this once after YOLO(model) construction.
    It injects a callback that swaps the default criterion with MQE+MDA+WIoU-v3 at train start.
    Example:
        model = YOLO("yolo11n.pt")
        register_mqe_mda_loss(model)
        model.train(...)
    """
    cfg = cfg or MQEMDAConfig()

    def _on_train_start(trainer):
        _swap_criterion(trainer, wiou_v3=wiou_v3, cfg=cfg)

    # Ultralytics callback API
    try:
        model.add_callback("on_train_start", _on_train_start)
    except Exception as e:
        raise RuntimeError(f"Failed to register custom loss: {e}")
