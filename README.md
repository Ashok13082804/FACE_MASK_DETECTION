# Face Mask Detection with Face-Lock Login

An intelligent full-stack application that uses biometric face recognition for authentication and real-time computer vision to detect face mask compliance.

## 🔧 Technology Stack
- **Python**: Core logic
- **Flask**: Web backend
- **OpenCV**: Image & video processing
- **TensorFlow/Keras**: Deep learning (Mask classification)
- **Face-Recognition**: Biometric authentication
- **SQLAlchemy**: User management

## 🚀 Installation & Setup

1. **Clone the project**:
   ```bash
   cd face_mask_detection
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize the AI Model**:
   Run the following script to generate the baseline mask detector model:
   ```bash
   python train_mask_detector.py
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```
   Open `http://localhost:5001` in your browser.

## 🔐 How Face Lock Works
1. **Registration**: The webcam captures your face, and the `face-recognition` library extracts a 128-dimensional encoding (biometric signature). This is stored securely in the SQLite database linked to your username.
2. **Login**: When you attempt to log in, the system captures a live frame, generates an encoding, and compares it against all stored signatures using Euclidean distance. Access is granted only if a match is found.

## 😷 Mask Detection Logic
- **Face Detection**: Uses OpenCV's Haar Cascade (Frontal Face Default) to locate faces in the frame.
- **Classification**: A CNN (Convolutional Neural Network) classifies the face ROI as either `Mask` or `No Mask`.
- **Visualization**: Draws a green bounding box for `Mask` and a red one for `No Mask`, with confidence percentage.

## 📈 Future Enhancements
- **Multi-Face Tracking**: Concurrent detection of multiple people.
- **Email Alerts**: Automatic notification if someone enters without a mask.
- **Admin Panel**: For managing users and viewing detection logs.
- **Mobile Support**: Progressive Web App (PWA) for mobile camera access.

---
*Created by Antigravity AI*
