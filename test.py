from roboflow import Roboflow
import supervision as sv
import cv2

# 1. Initialize Roboflow
rf = Roboflow(api_key="qRPhKC7ej81Mb1Noug0d")
project = rf.workspace().project("malaysia-car-plate-number")
model = project.version(3).model

# 2. Run Inference
# Note: .json() is required here
result = model.predict("static/uploads/car1.png", confidence=40, overlap=30).json()

# 3. Fix: Use sv.Detections.from_inference instead of from_roboflow
detections = sv.Detections.from_inference(result)

# 4. Create Annotators
# Note: Recent Supervision versions use specific annotators
label_annotator = sv.LabelAnnotator()
box_annotator = sv.BoxAnnotator()

# 5. Load Image
image = cv2.imread("static/uploads/car1.png")

# 6. Prepare Labels
# This extracts the class name and confidence for the labels
labels = [
    f"{item['class']} {item['confidence']:.2f}" 
    for item in result["predictions"]
]

# 7. Annotate
annotated_image = box_annotator.annotate(
    scene=image, 
    detections=detections
)
annotated_image = label_annotator.annotate(
    scene=annotated_image, 
    detections=detections, 
    labels=labels
)

# 8. Display
sv.plot_image(image=annotated_image, size=(16, 16))