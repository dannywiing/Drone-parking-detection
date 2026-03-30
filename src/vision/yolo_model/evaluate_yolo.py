from ultralytics import YOLO

def evaluate_model(name, model_path):
     # Load the trained model
    model = YOLO(model_path)
    # Validate the model on a dataet to compute mAP
    metrics = model.val(data="src/vision/yolo_model/data.yaml")
    
    return {
        "Modell": name,
        # How good bounding box + class predictions
        "mAP@0.5 (box)": round(metrics.box.map50, 4),
        "mAP@0.5 (seg)": round(metrics.seg.map50, 4),
         # How many of the predicted bounding boxes are correct
        "Precision": round(metrics.box.p.mean(), 4),
        # How many real object are detected
        "Recall": round(metrics.box.r.mean(), 4),
    }

def main():
    results = []
    
    results.append(evaluate_model("YOLOv8n-seg (pretrained)", "yolov8n-seg.pt"))
    results.append(evaluate_model("YOLOv8n-seg (our datasets)", "src/vision/yolo_model/runs/segment/train8/weights/best.pt"))
    
    print(f"\n{'Modell':<30} {'mAP@0.5 box':<15} {'mAP@0.5 seg':<15} {'Precision':<12} {'Recall'}")
    print("-" * 85)
    for r in results:
        print(f"{r['Modell']:<30} {r['mAP@0.5 (box)']:<15} {r['mAP@0.5 (seg)']:<15} {r['Precision']:<12} {r['Recall']}")

if __name__ == "__main__":
    main()