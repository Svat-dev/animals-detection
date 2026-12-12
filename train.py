from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo26s.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=15,
        imgsz=320,
        batch=8,
        device="cpu",
        workers=2,
        project="runs/detect",
        name="fast_test"
    )
