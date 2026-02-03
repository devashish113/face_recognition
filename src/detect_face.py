"""
Face Detection Module
Uses OpenCV's DNN-based face detector (Caffe model)
Works great on Windows without compilation issues!
"""

import cv2
import numpy as np
import urllib.request
import os

class FaceDetector:
    def __init__(self, confidence_threshold=0.5):
        """
        Initialize the face detector
        
        Args:
            confidence_threshold: Minimum confidence to consider a detection valid (0.0 to 1.0)
        """
        self.confidence_threshold = confidence_threshold
        self.model_file = None
        self.config_file = None
        self.net = None
        
        # Download and load the pre-trained model
        self._load_model()
    
    def _load_model(self):
        """Download and load OpenCV's DNN face detector"""
        
        # Paths for model files
        model_dir = "../models"
        os.makedirs(model_dir, exist_ok=True)
        
        model_file = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        config_file = os.path.join(model_dir, "deploy.prototxt")
        
        # URLs for downloading the model
        model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
        config_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
        
        # Download model file if not exists
        if not os.path.exists(model_file):
            print("📥 Downloading face detection model (10.3 MB)...")
            urllib.request.urlretrieve(model_url, model_file)
            print("✅ Model downloaded!")
        
        # Download config file if not exists
        if not os.path.exists(config_file):
            print("📥 Downloading model config...")
            urllib.request.urlretrieve(config_url, config_file)
            print("✅ Config downloaded!")
        
        # Load the model
        self.net = cv2.dnn.readNetFromCaffe(config_file, model_file)
        print("✅ Face detector loaded successfully!")
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: Input image (BGR format from OpenCV)
        
        Returns:
            List of face bounding boxes [(x, y, w, h), ...]
        """
        h, w = image.shape[:2]
        
        # Prepare the image for the model
        # The model expects 300x300 input
        blob = cv2.dnn.blobFromImage(
            image, 
            scalefactor=1.0, 
            size=(300, 300), 
            mean=(104.0, 177.0, 123.0)
        )
        
        # Run detection
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        
        # Process each detection
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            # Filter out weak detections
            if confidence > self.confidence_threshold:
                # Get bounding box coordinates
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x, y, x2, y2) = box.astype("int")
                
                # Ensure coordinates are within image bounds
                x = max(0, x)
                y = max(0, y)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                # Convert to (x, y, width, height) format
                faces.append((x, y, x2 - x, y2 - y))
        
        return faces
    
    def draw_faces(self, image, faces, labels=None, colors=None):
        """
        Draw bounding boxes around detected faces
        
        Args:
            image: Input image
            faces: List of face bounding boxes
            labels: Optional list of labels for each face
            colors: Optional list of colors for each box (BGR format)
        
        Returns:
            Image with drawn faces
        """
        output = image.copy()
        
        for i, (x, y, w, h) in enumerate(faces):
            # Default color is green
            color = (0, 255, 0)
            if colors and i < len(colors):
                color = colors[i]
            
            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            
            # Draw label if provided
            if labels and i < len(labels):
                label = labels[i]
                # Draw background for text
                cv2.rectangle(output, (x, y - 30), (x + w, y), color, -1)
                # Draw text
                cv2.putText(
                    output, 
                    label, 
                    (x + 5, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, 
                    (255, 255, 255), 
                    2
                )
        
        return output


if __name__ == "__main__":
    # Test the face detector
    print("Testing Face Detector...")
    
    detector = FaceDetector()
    
    # Try to open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        exit()
    
    print("✅ Webcam opened! Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Detect faces
        faces = detector.detect_faces(frame)
        
        # Draw faces
        output = detector.draw_faces(frame, faces, labels=[f"Face {i+1}" for i in range(len(faces))])
        
        # Show result
        cv2.imshow('Face Detection Test', output)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Test complete!")
