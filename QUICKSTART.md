# ⚡ QUICK START GUIDE

## 🚀 Get Running in 5 Minutes

### 1️⃣ Install Dependencies (2 minutes)

```bash
pip install -r requirements.txt
```

Wait for download to complete (~800 MB total)

---

### 2️⃣ Add Your Photos (1 minute)

**Option A: Use Existing Photos**

Create folder and add 5-10 photos:
```
data/known/devashish/
    img1.jpg
    img2.jpg
    img3.jpg
    ...
```

**Option B: Capture from Webcam**

```bash
cd src
python train_faces.py
# Choose option 1
# Enter your name
# Press SPACE to capture (5-10 images)
# Press 'q' when done
```

---

### 3️⃣ Train the System (1 minute)

```bash
cd src
python train_faces.py
# Choose option 2 (if using existing photos)
# Or option 'y' (if just captured)
```

Wait for "✅ Training complete!"

---

### 4️⃣ Run Recognition (NOW!)

```bash
python recognize_face.py
# Choose option 1 (webcam)
# Press 'q' to quit
```

---

## ✅ Expected Result

You should see:
- **Green box + YOUR NAME** when you face the camera
- **Red box + "Unknown"** for other faces

---

## 🐛 Quick Fixes

**No webcam?**
- Check permissions
- Try a different camera index

**Says "Unknown" even for you?**
- Add more training photos (10-15)
- Increase threshold to 0.7

**"No known faces found"?**
- Make sure you ran `train_faces.py` first
- Check `models/known_faces.pkl` exists

---

## 📱 Using Phone as Camera

1. Install "IP Webcam" app on phone
2. Start server (note IP address, e.g., 192.168.1.100)
3. Run: `python recognize_face.py`
4. Choose option 2
5. Enter IP address

---

## 🎯 That's It!

For detailed explanations, see `README.md`
