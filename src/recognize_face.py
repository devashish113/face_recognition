"""
Real-time Face Recognition System
Recognizes faces from webcam or IP camera feed
Shows name for known faces, "Unknown" for others
"""

import cv2
import numpy as np
import time
import sys
from detect_face import FaceDetector
from encode_faces import FaceEncoder

class FaceRecognitionSystem:
    def __init__(self, encodings_file="../models/known_faces.pkl", recognition_threshold=0.6):
        """
        Initialize the face recognition system
        
        Args:
            encodings_file: Path to the saved encodings
            recognition_threshold: Distance threshold for recognition (lower = stricter)
        """
        print("=" * 60)
        print("🚀 INITIALIZING FACE RECOGNITION SYSTEM")
        print("=" * 60)
        
        self.recognition_threshold = recognition_threshold
        
        # Initialize detector and encoder
        print("\n1️⃣ Loading face detector...")
        self.detector = FaceDetector(confidence_threshold=0.5)
        
        print("\n2️⃣ Loading face encoder...")
        self.encoder = FaceEncoder()
        
        print("\n3️⃣ Loading known face encodings...")
        self.known_encodings = self.encoder.load_encodings(encodings_file)
        
        if len(self.known_encodings) == 0:
            print("\n⚠️  WARNING: No known faces found!")
            print("Please run 'train_faces.py' first to add known faces")
            sys.exit(1)
        
        print(f"\n✅ System ready! Loaded {len(self.known_encodings)} person(s):")
        for name, encodings in self.known_encodings.items():
            print(f"   • {name}: {len(encodings)} encoding(s)")
        
        print("=" * 60)
    
    def recognize_faces(self, frame):
        """
        Detect and recognize faces in a frame
        
        Args:
            frame: Input image frame
        
        Returns:
            (processed_frame, face_info_list)
            face_info_list = [(name, distance, bbox), ...]
        """
        # Detect faces
        faces = self.detector.detect_faces(frame)
        
        face_info = []
        
        # Process each detected face
        for face_bbox in faces:
            x, y, w, h = face_bbox
            
            # Extract face region
            face_img = frame[y:y+h, x:x+w]
            
            try:
                # Encode the face
                face_encoding = self.encoder.encode_face(face_img)
                
                # Find best match
                name, distance = self.encoder.find_best_match(
                    self.known_encodings, 
                    face_encoding, 
                    self.recognition_threshold
                )
                
                # Store info
                face_info.append((name, distance, face_bbox))
            
            except Exception as e:
                print(f"⚠️  Error processing face: {str(e)}")
                face_info.append((None, None, face_bbox))
        
        return face_info
    
    def draw_results(self, frame, face_info):
        """
        Draw recognition results on frame
        
        Args:
            frame: Input frame
            face_info: List of (name, distance, bbox) tuples
        
        Returns:
            Frame with drawn results
        """
        output = frame.copy()
        
        for name, distance, (x, y, w, h) in face_info:
            # Determine label and color
            if name is not None:
                # Known person - GREEN box
                label = f"{name}"
                if distance is not None:
                    label += f" ({distance:.2f})"
                color = (0, 255, 0)  # Green
            else:
                # Unknown person - RED box
                label = "Unknown"
                color = (0, 0, 255)  # Red
            
            # Draw rectangle
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            
            # Draw label background
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                output, 
                (x, y - 30), 
                (x + label_size[0] + 10, y), 
                color, 
                -1
            )
            
            # Draw label text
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
    
    def run(self, camera_source=0, window_name="Face Recognition"):
        """
        Run the face recognition system
        
        Args:
            camera_source: Camera index (0 for webcam) or IP camera URL
            window_name: Name of the display window
        """
        print("\n" + "=" * 60)
        print("🎥 STARTING FACE RECOGNITION")
        print("=" * 60)
        print(f"Camera source: {camera_source}")
        print("Press 'q' to quit")
        print("=" * 60 + "\n")
        
        # Open camera
        cap = cv2.VideoCapture(camera_source)
        
        if not cap.isOpened():
            print(f"❌ Cannot open camera: {camera_source}")
            return
        
        # For FPS calculation
        fps_start_time = time.time()
        fps_frame_count = 0
        fps = 0
        
        print("✅ Camera opened successfully!\n")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            # Recognize faces
            face_info = self.recognize_faces(frame)
            
            # Draw results
            output = self.draw_results(frame, face_info)
            
            # Calculate FPS
            fps_frame_count += 1
            if fps_frame_count >= 10:
                fps_end_time = time.time()
                fps = fps_frame_count / (fps_end_time - fps_start_time)
                fps_start_time = time.time()
                fps_frame_count = 0
            
            # Display FPS
            cv2.putText(
                output,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            
            # Display face count
            cv2.putText(
                output,
                f"Faces: {len(face_info)}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            
            # Show frame
            cv2.imshow(window_name, output)
            
            # Print recognized faces
            for name, distance, _ in face_info:
                if name:
                    print(f"✅ Recognized: {name} (distance: {distance:.3f})")
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Face recognition stopped")


def get_ip_camera_url(ip_address, port=8080):
    """
    Generate IP camera URL for DroidCam or IP Webcam apps
    
    Args:
        ip_address: IP address of the phone (e.g., "192.168.1.100")
        port: Port number (default 8080)
    
    Returns:
        Camera URL string
    """
    # Common formats:
    # DroidCam: http://IP:4747/video
    # IP Webcam: http://IP:8080/video
    
    return f"http://{ip_address}:{port}/video"


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FACE RECOGNITION SYSTEM")
    print("=" * 60)
    print("\nCamera Options:")
    print("1. Webcam (default)")
    print("2. IP Camera (phone)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    camera_source = 0  # Default to webcam
    
    if choice == "2":
        print("\n📱 IP Camera Setup:")
        print("1. Install 'IP Webcam' or 'DroidCam' app on your phone")
        print("2. Start the server in the app")
        print("3. Note the IP address and port shown")
        print("\nExample: 192.168.1.100")
        
        ip_address = input("\nEnter IP address: ").strip()
        port = input("Enter port (press Enter for 8080): ").strip()
        port = int(port) if port else 8080
        
        camera_source = get_ip_camera_url(ip_address, port)
        print(f"\n📹 Using IP camera: {camera_source}")
    
    # Ask for recognition threshold
    print("\n🎯 Recognition Threshold (lower = stricter)")
    print("   Recommended: 0.6 (default)")
    threshold = input("Enter threshold (press Enter for 0.6): ").strip()
    threshold = float(threshold) if threshold else 0.6
    
    # Initialize and run system
    try:
        system = FaceRecognitionSystem(recognition_threshold=threshold)
        system.run(camera_source=camera_source)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
