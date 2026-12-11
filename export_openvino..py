from ultralytics import YOLO

# Vehicle model
vehicle_model = YOLO("yolov8m.pt")
vehicle_model.export(format="openvino", project="models_openvino", name="vehicle")

# Plate model
plate_model = YOLO("bestlatest.pt")
plate_model.export(format="openvino", project="models_openvino", name="plate")