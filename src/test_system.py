"""
System Test Script
Run this to verify your installation is working correctly
"""

import sys

def test_imports():
    """Test if all required libraries are installed"""
    print("=" * 60)
    print("🧪 TESTING IMPORTS")
    print("=" * 60)
    
    libraries = [
        ('cv2', 'OpenCV'),
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('numpy', 'NumPy'),
        ('PIL', 'Pillow'),
        ('facenet_pytorch', 'FaceNet-PyTorch'),
        ('scipy', 'SciPy'),
    ]
    
    failed = []
    
    for module_name, display_name in libraries:
        try:
            __import__(module_name)
            print(f"✅ {display_name:20} - OK")
        except ImportError as e:
            print(f"❌ {display_name:20} - FAILED")
            failed.append((display_name, str(e)))
    
    print("=" * 60)
    
    if failed:
        print("\n❌ Some libraries failed to import:")
        for lib, error in failed:
            print(f"   {lib}: {error}")
        print("\nPlease run: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All libraries imported successfully!")
        return True

def test_opencv():
    """Test OpenCV functionality"""
    print("\n" + "=" * 60)
    print("🧪 TESTING OPENCV")
    print("=" * 60)
    
    import cv2
    import numpy as np
    
    try:
        # Create a test image
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Try basic operations
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        print("✅ OpenCV basic operations: OK")
        print(f"   OpenCV version: {cv2.__version__}")
        return True
    except Exception as e:
        print(f"❌ OpenCV test failed: {str(e)}")
        return False

def test_pytorch():
    """Test PyTorch functionality"""
    print("\n" + "=" * 60)
    print("🧪 TESTING PYTORCH")
    print("=" * 60)
    
    import torch
    
    try:
        # Create a test tensor
        x = torch.randn(3, 3)
        y = torch.randn(3, 3)
        z = x + y
        
        print("✅ PyTorch basic operations: OK")
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
        return True
    except Exception as e:
        print(f"❌ PyTorch test failed: {str(e)}")
        return False

def test_facenet():
    """Test FaceNet model loading"""
    print("\n" + "=" * 60)
    print("🧪 TESTING FACENET MODEL")
    print("=" * 60)
    
    try:
        from facenet_pytorch import InceptionResnetV1
        import torch
        
        print("📥 Loading FaceNet model (this may take a moment)...")
        model = InceptionResnetV1(pretrained='vggface2').eval()
        
        # Test inference
        x = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            embedding = model(x)
        
        print(f"✅ FaceNet model loaded successfully!")
        print(f"   Embedding shape: {embedding.shape}")
        return True
    except Exception as e:
        print(f"❌ FaceNet test failed: {str(e)}")
        return False

def test_webcam():
    """Test webcam access"""
    print("\n" + "=" * 60)
    print("🧪 TESTING WEBCAM ACCESS")
    print("=" * 60)
    
    import cv2
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            print("   This might be normal if:")
            print("   - No webcam is connected")
            print("   - Another app is using the webcam")
            print("   - Webcam permissions not granted")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            h, w = frame.shape[:2]
            print(f"✅ Webcam access: OK")
            print(f"   Resolution: {w}x{h}")
            return True
        else:
            print("❌ Could not read frame from webcam")
            return False
    
    except Exception as e:
        print(f"❌ Webcam test failed: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("FACE RECOGNITION SYSTEM - INSTALLATION TEST")
    print("=" * 60)
    
    results = []
    
    # Run tests
    results.append(("Library Imports", test_imports()))
    results.append(("OpenCV", test_opencv()))
    results.append(("PyTorch", test_pytorch()))
    results.append(("FaceNet Model", test_facenet()))
    results.append(("Webcam", test_webcam()))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} {status}")
    
    print("=" * 60)
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED!")
        print("Your system is ready for face recognition!")
        print("\nNext steps:")
        print("1. Add training images to data/known/yourname/")
        print("2. Run: python train_faces.py")
        print("3. Run: python recognize_face.py")
    else:
        print("\n⚠️  Some tests failed!")
        print("Please fix the issues above before proceeding.")
        
        if not results[0][1]:  # Imports failed
            print("\nRun this command:")
            print("  pip install -r requirements.txt")
    
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
