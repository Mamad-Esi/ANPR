This project develops an Automatic Number Plate Recognition (ANPR) system to identify vehicle license plates from images.\
YOLO is used to detect the license plate region.\
OpenCV processes the cropped image by resizing, enhancing contrast, and reducing noise.\
Finally, EasyOCR extracts the characters and numbers to recognize the license plate.


Two steps to run the tool

1: pip install -r requirements.txt

2: python main.py