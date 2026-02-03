"""
Train Face Recognition System
This script processes images of known people and creates their face embeddings
Run this BEFORE using the recognition system
"""

import cv2
import os
import sys
from detect_face import FaceDetector
from encode_faces import FaceEncoder

def train_known_faces(data_dir="../data/known", output_file="../models/known_faces.pkl"):
    """
    Process images of known people and save their encodings
    
    Args:
        data_dir: Directory containing folders for each person
        output_file: Path to save the encodings
    
    Expected structure:
        data/known/
            ├── devashish/
            │   ├── img1.jpg
            │   ├── img2.jpg
            │   └── img3.jpg
            ├── john/
            │   ├── photo1.jpg
            │   └── photo2.jpg
    """
    
    print("=" * 60)
    print("🎓 TRAINING FACE RECOGNITION SYSTEM")
    print("=" * 60)
    
    # Initialize detector and encoder
    detector = FaceDetector(confidence_threshold=0.7)
    encoder = FaceEncoder()
    
    # Dictionary to store encodings: {name: [embedding1, embedding2, ...]}
    known_encodings = {}
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"❌ Error: Directory '{data_dir}' not found!")
        print(f"Please create it and add folders with person names")
        return
    
    # Get list of people (subdirectories)
    people = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    if len(people) == 0:
        print(f"❌ No person folders found in '{data_dir}'")
        print("Please create folders with person names and add their photos")
        return
    
    print(f"\n📁 Found {len(people)} person(s): {', '.join(people)}")
    print("\n" + "=" * 60)
    
    total_faces_processed = 0
    
    # Process each person
    for person_name in people:
        person_dir = os.path.join(data_dir, person_name)
        print(f"\n👤 Processing: {person_name}")
        print("-" * 60)
        
        # Get all image files
        image_files = [f for f in os.listdir(person_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if len(image_files) == 0:
            print(f"   ⚠️  No images found for {person_name}")
            continue
        
        print(f"   Found {len(image_files)} image(s)")
        
        # Initialize encoding list for this person
        known_encodings[person_name] = []
        
        # Process each image
        for img_file in image_files:
            img_path = os.path.join(person_dir, img_file)
            print(f"   📷 Processing: {img_file}...", end=" ")
            
            # Read image
            image = cv2.imread(img_path)
            
            if image is None:
                print("❌ Failed to read")
                continue
            
            # Detect faces
            faces = detector.detect_faces(image)
            
            if len(faces) == 0:
                print("⚠️  No face detected")
                continue
            
            if len(faces) > 1:
                print(f"⚠️  Multiple faces detected ({len(faces)}), using the first one")
            
            # Get the first face
            x, y, w, h = faces[0]
            face_img = image[y:y+h, x:x+w]
            
            # Encode the face
            try:
                encoding = encoder.encode_face(face_img)
                known_encodings[person_name].append(encoding)
                total_faces_processed += 1
                print("✅ Encoded")
            except Exception as e:
                print(f"❌ Error: {str(e)}")
        
        # Summary for this person
        num_encodings = len(known_encodings[person_name])
        print(f"\n   ✅ Total encodings for {person_name}: {num_encodings}")
        
        if num_encodings == 0:
            del known_encodings[person_name]
    
    # Final summary
    print("\n" + "=" * 60)
    print("📊 TRAINING SUMMARY")
    print("=" * 60)
    print(f"Total people: {len(known_encodings)}")
    print(f"Total faces processed: {total_faces_processed}")
    
    for name, encodings in known_encodings.items():
        print(f"  • {name}: {len(encodings)} encoding(s)")
    
    # Save encodings
    if len(known_encodings) > 0:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        encoder.save_encodings(known_encodings, output_file)
        print(f"\n✅ Training complete! Encodings saved to '{output_file}'")
    else:
        print("\n❌ No faces were successfully encoded!")
        print("Please check your images and try again")
    
    print("=" * 60)


def capture_training_images(person_name, num_images=5, output_dir="../data/known"):
    """
    Capture training images from webcam for a person
    
    Args:
        person_name: Name of the person
        num_images: Number of images to capture
        output_dir: Directory to save images
    """
    print(f"\n📸 CAPTURING TRAINING IMAGES FOR: {person_name}")
    print("=" * 60)
    print(f"Will capture {num_images} images")
    print("Instructions:")
    print("  • Look at the camera")
    print("  • Press SPACE to capture an image")
    print("  • Try different angles and expressions")
    print("  • Press 'q' to quit early")
    print("=" * 60)
    
    # Create output directory
    person_dir = os.path.join(output_dir, person_name)
    os.makedirs(person_dir, exist_ok=True)
    
    # Initialize detector
    detector = FaceDetector()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return
    
    captured = 0
    
    print("\n✅ Webcam opened! Press SPACE to capture, 'q' to quit")
    
    while captured < num_images:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Detect faces
        faces = detector.detect_faces(frame)
        
        # Draw faces
        display_frame = detector.draw_faces(
            frame, 
            faces, 
            labels=[f"Press SPACE ({captured}/{num_images})"] * len(faces)
        )
        
        # Show capture count
        cv2.putText(
            display_frame,
            f"Captured: {captured}/{num_images}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        cv2.imshow('Capture Training Images', display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # Press SPACE to capture
        if key == ord(' '):
            if len(faces) == 0:
                print("⚠️  No face detected! Please face the camera")
            elif len(faces) > 1:
                print("⚠️  Multiple faces detected! Only one person should be in frame")
            else:
                # Save image
                img_path = os.path.join(person_dir, f"img_{captured + 1}.jpg")
                cv2.imwrite(img_path, frame)
                captured += 1
                print(f"✅ Captured image {captured}/{num_images}")
        
        # Press 'q' to quit
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n✅ Captured {captured} images for {person_name}")
    print(f"📁 Saved to: {person_dir}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FACE RECOGNITION TRAINING SYSTEM")
    print("=" * 60)
    print("\nOptions:")
    print("1. Capture new training images from webcam")
    print("2. Process existing images in data/known folder")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        person_name = input("Enter person name: ").strip()
        if person_name:
            num_images = input("How many images to capture? (default 5): ").strip()
            num_images = int(num_images) if num_images else 5
            
            capture_training_images(person_name, num_images)
            
            # Ask if user wants to train now
            train_now = input("\nProcess images now? (y/n): ").strip().lower()
            if train_now == 'y':
                train_known_faces()
        else:
            print("❌ Name cannot be empty")
    
    elif choice == "2":
        train_known_faces()
    
    else:
        print("❌ Invalid choice")
