from roboflow import Roboflow

rf = Roboflow(api_key="qRPhKC7ej81Mb1Noug0d")
project = rf.workspace("lpr-otj81").project("vehicle-detection-with-yolo-v11-r965s")
version = project.version(1)
dataset = version.download("yolov11")

print("Done! Model downloaded.")