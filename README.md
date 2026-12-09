# YOLO-COCO-Visual-Search

# YOLO OBJECT DETECTION USING DEEP LEARNING

## Name : Vignesh S
## Reg No : 212224110061

## AIM

To develop an object detection system using the YOLO (You Only Look Once) algorithm and deploy it using Streamlit to identify and classify objects in uploaded images.

## SOFTWARE REQUIREMENTS

- Operating System: Windows 10/11
- Programming Language: Python 3.10
- IDE: Visual Studio Code
- Environment: Anaconda / Conda
- Deep Learning Framework: PyTorch
- Object Detection Model: YOLOv8 Nano
- Web Framework: Streamlit
- Libraries: OpenCV, NumPy, Pillow, Ultralytics
- Hardware: NVIDIA GeForce MX550 GPU

## THEORY

YOLO (You Only Look Once) is a deep learning-based object detection algorithm used to identify and locate multiple objects in an image. It processes an image in a single pass through a neural network and produces bounding boxes, class labels and confidence scores.

In this experiment, the pre-trained YOLOv8 Nano model (`yolov8n.pt`) is used. It is trained on the COCO dataset, which contains 80 object categories. The model detects objects such as people, cars, animals, bicycles and other common objects.

Streamlit is used to create an interactive web interface that allows users to upload images and view the detection results.

## PROCEDURE

1. Install Anaconda and Visual Studio Code.
2. Create a Python environment using Conda.
3. Install PyTorch with CUDA support for GPU acceleration.
4. Install the Ultralytics, Streamlit, OpenCV, NumPy and Pillow libraries.
5. Create a Python file named `app.py`.
6. Load the pre-trained YOLOv8 Nano model.
7. Create a Streamlit interface for image uploading.
8. Read the uploaded image and pass it to the YOLO model.
9. Perform object detection and draw bounding boxes around detected objects.
10. Display object names, confidence scores and total object count.
11. Run the application using the Streamlit command.

## PROGRAM

**File Name:** `app.py`

The Python program uses the Ultralytics YOLO model and Streamlit framework to perform object detection on uploaded images.

Refer to the `app.py` file in the project repository for the complete source code.

## EXECUTION COMMAND

```bash
conda activate yolo_env
streamlit run app.py
```

## OUTPUT

The application displays the uploaded image and the processed image with bounding boxes around detected objects. It also displays the object names, confidence scores and total number of detected objects.

**Output Screenshots:**


<img width="1208" height="536" alt="image" src="https://github.com/user-attachments/assets/bb00db11-44b2-4e08-894d-94f78f806ee4" />

<img width="1917" height="1135" alt="image" src="https://github.com/user-attachments/assets/6f27276d-a112-433b-8e1d-d62537c2aa64" />

<img width="1563" height="607" alt="image" src="https://github.com/user-attachments/assets/732edf96-7bd0-435e-9231-71430929ee4c" />

## RESULT

Thus, the YOLO-based object detection system was developed and deployed successfully using Python, PyTorch and Streamlit. The system detects and classifies multiple objects in uploaded images and displays the results with bounding boxes and confidence scores.
