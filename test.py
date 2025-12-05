from ultralytics import YOLO

if __name__ == '__main__':
    # Load a model
    model = YOLO(r'ultralytics/cfg/models/11/yolo11-PPA.yaml')  # build a new model from YAML
    model.info()

#只比较参数量不进行训练