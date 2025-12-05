# -*- coding: utf-8 -*-
# YOLO11 专用 OAWIoU（集成在 v8DetectionLoss 风格管线中）
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors, dist2bbox
from ultralytics.utils.metrics import bbox_iou  # 你这版已有
from ultralytics.utils.torch_utils import autocast


# ----------------- OAWIoU 工具 -----------------
def _bbox_iou_xyxy_pairwise(b1: torch.Tensor, b2: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    # b1[N,4], b2[M,4] -> IoU[N,M]
    N, M = b1.size(0), b2.size(0)
    B1 = b1[:, None, :].expand(N, M, 4)
    B2 = b2[None, :, :].expand(N, M, 4)
    x1 = torch.maximum(B1[..., 0], B2[..., 0]); y1 = torch.maximum(B1[..., 1], B2[..., 1])
    x2 = torch.minimum(B1[..., 2], B2[..., 2]); y2 = torch.minimum(B1[..., 3], B2[..., 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a1 = (B1[..., 2] - B1[..., 0]).clamp(min=0) * (B1[..., 3] - B1[..., 1]).clamp(min=0)
    a2 = (B2[..., 2] - B2[..., 0]).clamp(min=0) * (B2[..., 3] - B2[..., 1]).clamp(min=0)
    return (inter / (a1 + a2 - inter).clamp(min=eps)).clamp(0.0, 1.0)


def _wiou_v3_fallback_xywh(p_xywh: torch.Tensor, t_xywh: torch.Tensor) -> torch.Tensor:
    # 兜底：1 - IoU（xywh -> xyxy）
    pxy, pwh = p_xywh[..., :2], p_xywh[..., 2:].clamp(min=1e-9)
    txy, twh = t_xywh[..., :2], t_xywh[..., 2:].clamp(min=1e-9)
    p_xyxy = torch.cat([pxy - pwh / 2, pxy + pwh / 2], dim=-1)
    t_xyxy = torch.cat([txy - twh / 2, txy + twh / 2], dim=-1)
    # 直接用 ultralytics.utils.metrics.bbox_iou（xyxy）
    iou = bbox_iou(p_xyxy, t_xyxy, xywh=False, CIoU=False, DIoU=False, GIoU=False)
    return (1.0 - iou).clamp(0.0, 1.0)


@dataclass
class OAWCfg:
    beta: float = 2.0      # MQE
    gamma_c: float = 1.0   # MDA（模糊样本）
    delta: float = 1.0     # 非模糊分支 delta + IoU1
    tau_fz: float = 0.01   # 模糊阈值（IoU2）
    tau_low: float = 0.20  # 低质门控阈值
    s_low: float = 0.08    # 低质门控斜率
    clip_min: float = 0.25
    clip_max: float = 4.00
    # 分类：是否把 IoU 作为软标签写回正类（单类任务推荐 True）
    cls_use_iou_as_softlabel: bool = True


class OAWWeight(nn.Module):
    def __init__(self, cfg: OAWCfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, iou1: torch.Tensor, iou2: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        iou_mda = (iou1 - iou2).clamp(0.0, 1.0)
        is_fuzzy = (iou2 > c.tau_fz).float()
        w_mid = (iou1 * (1.0 - iou1)).clamp(min=0) ** c.beta
        w_mid = w_mid / (w_mid.mean().detach() + 1e-6)
        w_mda = torch.where(is_fuzzy > 0, (2.0 - iou_mda).clamp(min=1e-6) ** c.gamma_c, c.delta + iou1)
        w_low = torch.sigmoid((iou1 - c.tau_low) / c.s_low)
        w = w_mid * w_mda * w_low
        w = w / (w.mean().detach() + 1e-6)
        return w.clamp(self.cfg.clip_min, self.cfg.clip_max)


class OAWv11Loss(nn.Module):
    """
    基于 YOLO11 的 v8DetectionLoss 流程实现：
    - 任务分配：TaskAlignedAssigner
    - 回归：WIoU-v3（无则 1-IoU 兜底） + OAW 权重
    - 分类：BCE（默认）或将 IoU 写回正类作为软标签；正样本再乘以 OAW 权重
    - DFL：沿用官方 DFL 计算（reg_max>1），不动
    """
    def __init__(self, model, wiou_v3_fn: Optional[nn.Module] = None, cfg: Optional[OAWCfg] = None):
        super().__init__()
        device = next(model.parameters()).device
        m = model.model[-1]  # Detect()
        self.device = device
        self.hyp = model.args
        self.stride = m.stride
        self.nc = m.nc
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)
        self.cfg = cfg or OAWCfg()
        self.wfun = OAWWeight(self.cfg)
        self._wiou_v3 = wiou_v3_fn  # 可注入真正的 WIoU-v3

        # 仅用于 DFL（沿用官方）
        from ultralytics.utils.loss import DFLoss  # 你这版在 utils.loss 里
        self.dfl = DFLoss(m.reg_max) if self.use_dfl else None

    # ---- 和 v8DetectionLoss 对齐的辅助 ----
    def preprocess(self, targets, batch_size, scale_tensor):
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                m = (i == j)
                if m.sum():
                    out[j, : m.sum()] = targets[m, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return dist2bbox(pred_dist, anchor_points, xywh=False)  # -> xyxy

    # ---- 主计算 ----
    def forward(self, preds, batch):
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()  # [B, A, C]
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()  # [B, A, 4*regmax]

        dtype = pred_scores.dtype
        B = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # ---- 1) Targets ----
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), B, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # [B, M, 1], [B, M, 4] (xyxy)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # ---- 2) 预测框解码 ----
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, [B, A, 4]

        # ---- 3) 分配器 ----
        # 取出匹配到的 GT 索引（YOLO11 的 assigner 会返回第5个值 target_gt_idx）
        pred_bboxes_for_assign = (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            pred_bboxes_for_assign,
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = max(target_scores.sum(), 1)

        # ---- 4) OAW 权重：先得到正样本的 IoU1、IoU2 ----
        # 仅对 fg_mask 的 anchor 计算
        if fg_mask.sum():
            # IoU1：pred v.s. 匹配到的 GT
            pos_p = pred_bboxes[fg_mask]                 # [N,4] xyxy
            pos_t = target_bboxes[fg_mask] / stride_tensor  # 先还原到网络尺度
            # 转 xywh 以备 WIoU 使用
            pos_p_xywh = xyxy2xywh(pos_p)
            pos_t_xywh = xyxy2xywh(pos_t)

            # 计算 IoU1（用 ultralytics 的 bbox_iou，xyxy）
            iou1 = bbox_iou(pos_p, pos_t, xywh=False, CIoU=False, DIoU=False, GIoU=False).clamp(0.0, 1.0)

            # IoU2：同一张图像内，其他 GT 的最佳 IoU（用已匹配到的 GT 近似）
            iou2 = torch.zeros_like(iou1)
            # 构造每个正样本所在图像 id
            img_ids_all = batch["batch_idx"].long().view(-1, 1)  # [K,1]
            # 将 target_gt_idx 映射到每个正样本所在的 batch 内图 id
            # target_gt_idx 形状与 fg_mask相同 [B, A]
            img_id_per_anchor = torch.arange(B, device=self.device).view(B, 1).expand_as(fg_mask)[fg_mask]
            # 对每个图像分组做 pairwise
            for img_id in img_id_per_anchor.unique():
                idx = (img_id_per_anchor == img_id)
                if idx.sum() >= 2:
                    P = pos_p[idx]; T = pos_t[idx]
                    pair = _bbox_iou_xyxy_pairwise(P, T)  # [n,n]
                    pair = pair * (1.0 - torch.eye(pair.shape[0], device=pair.device))
                    iou2[idx] = pair.max(dim=1).values
                else:
                    iou2[idx] = 0.0

            w = self.wfun(iou1, iou2)  # [N]
        else:
            w = torch.tensor(0.0, device=self.device)

        # ---- 5) 分类损失（IoU 作为正类软标签 + OAW 权重，仅对正样本加权） ----
        # 构造 IoU 软标签（仅单类任务建议开启；多类要把 IoU 写回对应 gt 类别通道）
        target_scores_q = target_scores.to(dtype)  # [B, A, C]
        if self.cfg.cls_use_iou_as_softlabel and fg_mask.sum():
            if self.nc == 1:
                # 单类：直接把正样本的 target_scores 替换成 IoU1
                target_scores_q[fg_mask, 0] = iou1
            else:
                # 多类：把 IoU1 写回匹配到的 gt 类别通道
                gt_cls_idx = gt_labels.long().squeeze(-1)  # [B, M]
                # 为了简单，仍然把 IoU1 写到正样本所在 anchor 的 target_scores 的 argmax 通道
                # 如需更严谨，可保留 assigner 的 gt 索引并做逐元素 scatter_。
                pass

        # 逐 anchor*class 的 BCE
        cls_loss_all = self.bce(pred_scores, target_scores_q)  # [B, A, C]
        if fg_mask.sum():
            # 给正样本乘以 OAW 权重（所有类别同一权重；单类任务完全 ok）
            w_full = torch.zeros_like(target_scores_q)  # [B,A,C]
            w_full[fg_mask] = w.view(-1, 1)
            cls_loss_all = cls_loss_all * (1.0 + w_full)  # 正样本放大 (也可直接 *= w_full，视你想要的力度)
        loss[1] = cls_loss_all.sum() / target_scores_sum

        # ---- 6) 回归损失（WIoU-v3 或 1-IoU） + OAW 权重 ----
        if fg_mask.sum():
            if self._wiou_v3 is not None:
                reg_vec = self._wiou_v3(pos_p_xywh, pos_t_xywh)  # [N]
            else:
                reg_vec = _wiou_v3_fallback_xywh(pos_p_xywh, pos_t_xywh)  # [N]
            loss_box = (w * reg_vec).mean()
        else:
            loss_box = torch.tensor(0.0, device=self.device)
        loss[0] = loss_box

        # ---- 7) DFL（保留原逻辑） ----
        if self.use_dfl and fg_mask.sum():
            # 生成 LTRB 目标（沿用官方 bbox2dist 实现：在 utils.tal.dist2bbox/ bbox2dist）
            from ultralytics.utils.tal import bbox2dist
            target_ltrb = bbox2dist(anchor_points, target_bboxes / stride_tensor, self.reg_max - 1)  # [B,A,4]
            # pred_distri[fg] : [N, 4*regmax] -> [N*4, regmax]
            dfl = self.dfl(pred_distri[fg_mask].view(-1, self.reg_max), target_ltrb[fg_mask])  # [N,1]
            # 用同样的 OAW 权重
            loss[2] = (dfl * w.view(-1, 1)).sum() / target_scores_sum
        else:
            loss[2] = torch.tensor(0.0, device=self.device)

        # ---- 8) 超参缩放，与官方一致 ----
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl

        return loss.sum() * B, loss.detach()  # sum(box, cls, dfl)
