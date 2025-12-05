# -*- coding: utf-8 -*-
# YOLO11 自定义 Trainer：用 OAWv11Loss 替换默认 v8DetectionLoss
from ultralytics.models.yolo.detect.train import DetectionTrainer as _BaseDetectTrainer
from .oawiou_loss_v11 import OAWv11Loss, OAWCfg


class OAWDetectTrainer(_BaseDetectTrainer):
    def build_loss(self):
        """
        YOLO11 的 DetectionTrainer 会在训练前调用本函数创建损失。
        我们直接返回自定义的 OAWv11Loss。
        """
        # 如果你的 YOLO11 基类方法名叫 build_criterion()，把函数名改成 build_criterion 即可。
        return OAWv11Loss(self.model, wiou_v3_fn=None, cfg=OAWCfg())
