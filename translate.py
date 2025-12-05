from ultralytics import YOLO



if __name__ == '__main__':
    # 加载模型 SPDDS
    model = YOLO(r'runs\train\yolov11-ShuffleNetv2\weights\best.pt')  # 不使用预训练权重训练

    path = model.export(format="onnx")