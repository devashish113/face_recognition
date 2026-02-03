# 🎯 Face Recognition System (Windows-Friendly)

A simple, clean face recognition system using **OpenCV + PyTorch** that works perfectly on Windows!

## ✨ Features

- ✅ **No compilation issues** - Uses pure Python libraries
- ✅ **Real-time recognition** - Works with webcam or IP camera
- ✅ **Easy to train** - Just add photos and run the training script
- ✅ **Accurate** - Uses FaceNet for robust face embeddings
- ✅ **Beginner-friendly** - Clear code with comments

---

## 🏗️ Project Structure

```
face_recognition_project/
├── data/
│   ├── known/                  # Training images of known people
│   │   └── devashish/         # Create folders for each person
│   │       ├── img1.jpg
│   │       ├── img2.jpg
│   │       └── ...
│   └── unknown/               # Optional: test images
├── models/
│   ├── known_faces.pkl        # Saved face encodings (created after training)
│   ├── deploy.prototxt        # Face detector config (auto-downloaded)
│   └── res10_300x300_ssd_iter_140000.caffemodel  # Face detector model (auto-downloaded)
├── src/
│   ├── detect_face.py         # Face detection module
│   ├── encode_faces.py        # Face encoding module
│   ├── train_faces.py         # Training script
│   └── recognize_face.py      # Main recognition script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## 📦 Installation

### Step 1: Install Python

Make sure you have **Python 3.8 - 3.11** installed. Check with:

```bash
python --version
```

### Step 2: Clone or Download This Project

```bash
cd face_recognition_project
```

### Step 3: Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**⏳ This will take a few minutes.** It downloads:
- OpenCV (~50 MB)
- PyTorch (~700 MB for CPU version)
- FaceNet model (~107 MB)

---

## 🎓 How to Use

### **Option 1: Capture Training Images from Webcam**

Navigate to the `src` folder:

```bash
cd src
```

Run the training script:

```bash
python train_faces.py
```

Choose option `1`, then:
1. Enter your name (e.g., "devashish")
2. Press **SPACE** to capture each photo (capture 5-10 images)
3. Try different angles and expressions
4. Press **'q'** when done
5. Choose **'y'** to process images immediately

### **Option 2: Use Existing Photos**

1. Create a folder for each person in `data/known/`:
   ```
   data/known/devashish/
   data/known/john/
   ```

2. Add 5-10 photos of each person (JPG, PNG, etc.)

3. Run training:
   ```bash
   cd src
   python train_faces.py
   ```

4. Choose option `2`

**Expected Output:**
```
✅ Total encodings for devashish: 5
✅ Training complete! Encodings saved to '../models/known_faces.pkl'
```

---

## 🚀 Run Face Recognition

### **Using Webcam**

```bash
cd src
python recognize_face.py
```

Choose option `1` for webcam.

### **Using IP Camera (Phone as Camera)**

1. Install **"IP Webcam"** or **"DroidCam"** app on your phone
2. Start the server in the app
3. Note the IP address (e.g., `192.168.1.100`)
4. Run:
   ```bash
   cd src
   python recognize_face.py
   ```
5. Choose option `2` and enter the IP address

---

## 🎨 What You'll See

- ✅ **Green box + Name** = Known person recognized
- ❌ **Red box + "Unknown"** = Face not recognized

Example:
```
[Green Box] Devashish (0.45)
[Red Box] Unknown
```

The number in parentheses is the "distance" - lower is better!

---

## ⚙️ Customization

### Adjust Recognition Sensitivity

When running `recognize_face.py`, you can set the threshold:

- **Lower threshold (e.g., 0.4)** = More strict, fewer false positives
- **Higher threshold (e.g., 0.8)** = More lenient, may recognize more faces

Default: `0.6` (recommended)

### Change Camera Source

In `recognize_face.py`, you can manually set:

```python
camera_source = 0          # Webcam
camera_source = 1          # External USB camera
camera_source = "http://192.168.1.100:8080/video"  # IP camera
```

---

## 🧠 How It Works (Simple Explanation)

### 1. **Face Detection** 
   - Uses OpenCV's DNN detector
   - Finds faces in the image
   - Returns bounding box coordinates

### 2. **Face Encoding**
   - Uses FaceNet (deep learning model)
   - Converts each face into 512 numbers (embedding)
   - This is like a unique "fingerprint" for the face

### 3. **Face Recognition**
   - Compares new face embedding with known embeddings
   - Calculates distance between embeddings
   - If distance < threshold → Recognized!
   - If distance > threshold → Unknown

**Analogy:**
- Detection = Finding people in a crowd
- Encoding = Taking their unique ID number
- Recognition = Checking if their ID matches someone in our database

---

## 🐛 Troubleshooting

### Problem: "Cannot open webcam"

**Solution:**
- Check if another app is using the webcam
- Try changing camera index to `1` or `2`
- Grant camera permissions

### Problem: "No known faces found"

**Solution:**
- Make sure you ran `train_faces.py` first
- Check that `models/known_faces.pkl` exists
- Verify images are in `data/known/yourname/`

### Problem: "No face detected" during training

**Solution:**
- Ensure good lighting
- Face the camera directly
- Remove sunglasses/masks
- Try taking photos with better resolution

### Problem: All faces show "Unknown"

**Solution:**
- Lower the recognition threshold (try 0.7 or 0.8)
- Add more training images (10-15 photos)
- Use clearer, well-lit photos

### Problem: Slow performance

**Solution:**
- Lower the camera resolution
- Reduce frame rate
- Use GPU if available (PyTorch with CUDA)

---

## 📊 Performance Tips

### For Better Accuracy:
- Use **10-15 training images** per person
- Capture images with **different angles** and **lighting**
- Use **high-quality photos** (not blurry)
- Ensure **good lighting** when recognizing

### For Faster Speed:
- Use GPU (install PyTorch with CUDA)
- Reduce camera resolution
- Process every 2nd or 3rd frame

---

## 🔧 Advanced: Adding More People

Just create a new folder and add photos:

```bash
data/known/sarah/
    img1.jpg
    img2.jpg
    img3.jpg
```

Then run training again:

```bash
python train_faces.py
```

The system will automatically detect the new person!

---

## 📚 Key Libraries Used

- **OpenCV** - Face detection and image processing
- **PyTorch** - Deep learning framework
- **FaceNet (facenet-pytorch)** - Face recognition model
- **NumPy** - Numerical operations

---

## 🎯 Quick Start Summary

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add training images
# Create: data/known/yourname/ and add photos

# 3. Train the system
cd src
python train_faces.py

# 4. Run recognition
python recognize_face.py
```

---

## 🤝 Tips for Best Results

1. **Training Photos:**
   - Use 5-10 clear photos
   - Different angles (front, slight left, slight right)
   - Different expressions
   - Same lighting as where you'll use it

2. **Recognition:**
   - Ensure good lighting
   - Face the camera directly
   - Avoid obstructions (masks, sunglasses)

3. **Threshold Tuning:**
   - Start with 0.6
   - Too many false positives? Lower it (0.5)
   - Too many false negatives? Raise it (0.7)

---

## ❓ FAQ

**Q: Can I use this for multiple people?**  
A: Yes! Just create folders for each person and add their photos.

**Q: Does this work on Mac/Linux?**  
A: Yes! The code is cross-platform.

**Q: Can I use this for attendance systems?**  
A: Yes! You can modify the code to log recognized faces with timestamps.

**Q: How accurate is this?**  
A: With good training images, accuracy is typically 95%+

**Q: Does it work with masks?**  
A: Partially. Face masks reduce accuracy significantly.

---

## 📝 License

Free to use for educational and personal projects!

---

## 🎉 You're All Set!

If you have any questions, check the troubleshooting section or review the comments in the code.

**Happy Face Recognizing! 🚀**
