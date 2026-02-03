"""
Face Encoding Module
Uses FaceNet (InceptionResnetV1) to create face embeddings
Each face becomes a 512-dimensional vector (like a unique fingerprint)
"""

import cv2
import torch
import numpy as np
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import pickle
import os

class FaceEncoder:
    def __init__(self):
        """Initialize the face encoder using pre-trained FaceNet"""
        
        print("🧠 Loading FaceNet model...")
        
        # Check if CUDA is available (GPU acceleration)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {self.device}")
        
        # Load pre-trained FaceNet model (trained on VGGFace2)
        # This will download the model on first run (~107 MB)
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        print("✅ FaceNet model loaded!")
    
    def preprocess_face(self, face_img):
        """
        Preprocess a face image for FaceNet
        
        Args:
            face_img: Face image (BGR format from OpenCV)
        
        Returns:
            Preprocessed tensor ready for FaceNet
        """
        # Convert BGR to RGB
        face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        
        # Resize to 160x160 (FaceNet input size)
        face_resized = cv2.resize(face_rgb, (160, 160))
        
        # Convert to PIL Image
        face_pil = Image.fromarray(face_resized)
        
        # Convert to tensor and normalize to [-1, 1]
        face_tensor = torch.tensor(np.array(face_pil)).permute(2, 0, 1).float()
        face_tensor = (face_tensor - 127.5) / 128.0
        
        # Add batch dimension
        face_tensor = face_tensor.unsqueeze(0).to(self.device)
        
        return face_tensor
    
    def encode_face(self, face_img):
        """
        Convert a face image to a 512-dimensional embedding
        
        Args:
            face_img: Face image (BGR format)
        
        Returns:
            512-dimensional numpy array (the face "fingerprint")
        """
        # Preprocess the face
        face_tensor = self.preprocess_face(face_img)
        
        # Get embedding (no gradient computation needed)
        with torch.no_grad():
            embedding = self.model(face_tensor)
        
        # Convert to numpy array
        embedding_np = embedding.cpu().numpy().flatten()
        
        return embedding_np
    
    def save_encodings(self, encodings, file_path):
        """
        Save face encodings to disk
        
        Args:
            encodings: Dictionary of {name: [list of embeddings]}
            file_path: Path to save the pickle file
        """
        with open(file_path, 'wb') as f:
            pickle.dump(encodings, f)
        print(f"💾 Encodings saved to {file_path}")
    
    def load_encodings(self, file_path):
        """
        Load face encodings from disk
        
        Args:
            file_path: Path to the pickle file
        
        Returns:
            Dictionary of {name: [list of embeddings]}
        """
        if not os.path.exists(file_path):
            return {}
        
        with open(file_path, 'rb') as f:
            encodings = pickle.load(f)
        
        print(f"📂 Loaded encodings for {len(encodings)} person(s)")
        return encodings
    
    def compare_faces(self, known_encoding, face_encoding, threshold=0.6):
        """
        Compare two face encodings using Euclidean distance
        
        Args:
            known_encoding: The known face embedding
            face_encoding: The face embedding to compare
            threshold: Distance threshold (lower = more strict)
        
        Returns:
            (is_match, distance)
        """
        # Calculate Euclidean distance
        distance = np.linalg.norm(known_encoding - face_encoding)
        
        # Check if distance is below threshold
        is_match = distance < threshold
        
        return is_match, distance
    
    def find_best_match(self, known_encodings, face_encoding, threshold=0.6):
        """
        Find the best match for a face from known encodings
        
        Args:
            known_encodings: Dictionary of {name: [list of embeddings]}
            face_encoding: The face embedding to identify
            threshold: Distance threshold
        
        Returns:
            (best_name, best_distance) or (None, None) if no match
        """
        best_name = None
        best_distance = float('inf')
        
        # Compare with each known person
        for name, encodings_list in known_encodings.items():
            # Compare with each encoding for this person
            for known_encoding in encodings_list:
                is_match, distance = self.compare_faces(known_encoding, face_encoding, threshold)
                
                # Keep track of the best match
                if is_match and distance < best_distance:
                    best_distance = distance
                    best_name = name
        
        return best_name, best_distance


if __name__ == "__main__":
    # Test the encoder
    print("Testing Face Encoder...")
    
    encoder = FaceEncoder()
    
    # Create a test image (random)
    test_face = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
    
    # Encode it
    embedding = encoder.encode_face(test_face)
    
    print(f"✅ Embedding shape: {embedding.shape}")
    print(f"✅ Embedding sample: {embedding[:5]}")
    print("✅ Encoder test complete!")
