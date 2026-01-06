import os
import json
import base64
import time
import tensorflow as tf

# Silence TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
tf.get_logger().setLevel('ERROR')

# Fix for macOS OpenCV camera access
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '1'

from biometric_auth.face_auth import compare_faces, get_encoding_from_frame, get_face_encodings
from fpdf import FPDF
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, session, flash, send_file
from flask_sqlalchemy import SQLAlchemy
import cv2
import numpy as np
import threading
import io

app = Flask(__name__)
app.secret_key = "secret_key_for_face_mask_detection"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Database Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    face_encoding = db.Column(db.Text, nullable=False)

with app.app_context():
    db.create_all()

# Global state to track last detection for reporting
last_detection_state = {
    "label": "None",
    "confidence": 0.0,
    "timestamp": ""
}

# --- Face Mask Detection (Model Loading) ---
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load face cascade and mask detector model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
mask_model = None

if os.path.exists('model/mask_detector.h5'):
    mask_model = load_model('model/mask_detector.h5')

def detect_mask(frame):
    if mask_model is None:
        cv2.putText(frame, "AI ERROR: MODEL NOT FOUND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame

    # Faster processing: Resize only once
    small_frame = cv2.resize(frame, (300, 300))
    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        cv2.putText(frame, "AI Status: Scanning...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Scale factor for drawing back on original frame
    scale = frame.shape[1] / 300

    for (x, y, w, h) in faces:
        # Rescale coordinates
        rx, ry, rw, rh = int(x*scale), int(y*scale), int(w*scale), int(h*scale)
        
        face_roi = frame[ry:ry+rh, rx:rx+rw]
        if face_roi.size == 0: continue
        
        face_roi = cv2.resize(face_roi, (150, 150))
        face_roi = face_roi.astype("float") / 255.0
        face_roi = img_to_array(face_roi)
        face_roi = np.expand_dims(face_roi, axis=0)

        (mask, withoutMask) = mask_model.predict(face_roi, verbose=0)[0]

        # Determine class and color
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        
        # Confidence
        confidence = max(mask, withoutMask) * 100
        label_text = f"{label}: {confidence:.2f}%"

        # Update global state for report
        last_detection_state["label"] = label
        last_detection_state["confidence"] = round(confidence, 2)
        last_detection_state["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cv2.putText(frame, label_text, (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)

    return frame

# --- Biometric Face Authentication ---

@app.route('/')
def index():
    return render_template('login.html')

@app.route('/get_encoding', methods=['POST'])
def get_encoding():
    data = request.get_json()
    if not data or 'image' not in data:
        return json.dumps({'success': False, 'message': 'No image data'})
    
    # Decode base64 image
    img_data = data['image'].split(",")[1]
    nparr = np.frombuffer(base64.b64decode(img_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Save temporarily to use face_recognition.load_image_file or process directly
    temp_path = "temp_capture.jpg"
    cv2.imwrite(temp_path, img)
    
    encoding = get_face_encodings(temp_path)
    os.remove(temp_path)
    
    if encoding:
        return json.dumps({'success': True, 'encoding': encoding})
    return json.dumps({'success': False, 'message': 'No face detected'})

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        encoding_data = request.form.get('face_encoding') # Encoded on frontend or captured via separate route
        
        if not username or not encoding_data:
            flash("Username and Face Capture required!")
            return redirect(url_for('register'))
        
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash("Username already exists!")
            return redirect(url_for('register'))
        
        new_user = User(username=username, face_encoding=encoding_data)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful! Please Log In.")
        return redirect(url_for('index'))
        
    return render_template('register.html')

@app.route('/login_face', methods=['POST'])
def login_face():
    # This route handles the face encoding sent from the frontend webcam
    data = request.get_json()
    if not data or 'encoding' not in data:
        return json.dumps({'success': False, 'message': 'No face data received'})
    
    current_encoding = data['encoding']
    users = User.query.all()
    
    for user in users:
        stored_encoding = json.loads(user.face_encoding)
        if compare_faces(stored_encoding, current_encoding):
            session['user_id'] = user.id
            session['username'] = user.username
            return json.dumps({'success': True, 'redirect': url_for('dashboard')})
            
    return json.dumps({'success': False, 'message': 'Face Mismatch or User not found'})

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash("Please log in first.")
        return redirect(url_for('index'))
    return render_template('dashboard.html', username=session['username'])

@app.route('/test_camera')
def test_camera():
    # Diagnostic route to check camera status
    success, _ = camera_manager.get_frame()
    return json.dumps({
        "camera_initialized": camera_manager.stream is not None and camera_manager.stream.isOpened(),
        "frame_capture_success": success,
        "active_clients": camera_manager.active_clients,
        "os_env_auth_skip": os.environ.get('OPENCV_AVFOUNDATION_SKIP_AUTH')
    })

@app.route('/download_report')
def download_report():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    
    username = session.get('username', 'User')
    label = last_detection_state["label"]
    confidence = last_detection_state["confidence"]
    timestamp = last_detection_state["timestamp"]

    if label == "None":
        flash("No detection recorded yet. Please wait for the feed to identify you.")
        return redirect(url_for('dashboard'))

    # Generate PDF
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Helvetica", 'B', 24)
    pdf.set_text_color(79, 70, 229) # Primary Indigo
    pdf.cell(0, 20, "MaskGuard AI - Safety Report", align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    # Body
    pdf.set_font("Helvetica", '', 14)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, "Subject Information:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", 'B', 14)
    pdf.cell(0, 10, f"Name: {username}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("Helvetica", '', 14)
    pdf.cell(0, 10, "Detection Results:", new_x="LMARGIN", new_y="NEXT")
    
    # Result Box
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font("Helvetica", 'B', 16)
    result_text = f"Status: {label}"
    color = (16, 185, 129) if label == "Mask" else (239, 68, 68) # Green vs Red
    pdf.set_text_color(*color)
    pdf.cell(0, 15, result_text, border=1, align='C', fill=True, new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", '', 12)
    pdf.ln(5)
    pdf.cell(0, 10, f"AI Confidence Score: {confidence}%", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, f"Detection Timestamp: {timestamp}", new_x="LMARGIN", new_y="NEXT")
    
    # Footer
    pdf.ln(30)
    pdf.set_font("Helvetica", 'I', 10)
    pdf.cell(0, 10, "This is an automated safety report generated by the MaskGuard AI System.", align='C')

    # Create a buffer and send
    output = pdf.output()
    pdf_buffer = io.BytesIO(output)
    
    return send_file(
        pdf_buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f"Mask_Report_{username}.pdf"
    )

@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully.")
    return redirect(url_for('index'))

# --- Video Feed Logic (Collision-Free Threaded Implementation) ---

class CameraStream:
    def __init__(self):
        self.stream = None
        self.success = False
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.lock = threading.Lock()
        self.stopped = True
        self.active_clients = 0
        self.thread = None

    def start(self):
        with self.lock:
            self.active_clients += 1
            if self.stopped:
                print("[INFO] Opening camera hardware...")
                self.stopped = False
                # Try multiple indices and backends
                for index in [0, 1, 2]:
                    # Try AVFOUNDATION first on Mac
                    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
                    if not cap.isOpened():
                        cap = cv2.VideoCapture(index)
                    
                    if cap.isOpened():
                        self.stream = cap
                        print(f"[SUCCESS] Camera hardware opened on index {index}")
                        break
                
                if self.stream and self.stream.isOpened():
                    self.thread = threading.Thread(target=self.update, args=())
                    self.thread.daemon = True
                    self.thread.start()
                    print("[SUCCESS] Background capture thread started.")
                else:
                    self.stopped = True
                    print("[ERROR] Could not open camera hardware.")
        return self

    def update(self):
        while not self.stopped:
            if self.stream and self.stream.isOpened():
                success, frame = self.stream.read()
                if success:
                    try:
                        frame = cv2.resize(frame, (640, 480))
                        processed = detect_mask(frame)
                        with self.lock:
                            self.success = True
                            self.frame = processed
                    except Exception as e:
                        print(f"[ERROR] Detection failed: {e}")
                else:
                    with self.lock:
                        self.success = False
            time.sleep(0.01)

    def stop(self):
        with self.lock:
            self.active_clients -= 1
            if self.active_clients <= 0:
                print("[INFO] Releasing camera hardware...")
                self.stopped = True
                if self.stream:
                    self.stream.release()
                self.stream = None
                self.success = False

    def get_frame(self):
        with self.lock:
            if not self.success:
                error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(error_frame, "INITIALIZING CAMERA...", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                return False, error_frame
            return True, self.frame

# Global manager instance
camera_manager = CameraStream()

def gen_frames():
    print("[INFO] MJPEG Stream: New dashboard connection.")
    camera_manager.start()
    try:
        frame_count = 0
        while True:
            success, frame = camera_manager.get_frame()
            
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ret:
                time.sleep(0.01)
                continue
                
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"[HEARTBEAT] Dashboard stream active ({frame_count} frames)")
                
            time.sleep(0.04)
    finally:
        print("[INFO] Dashboard disconnected. cleaning up...")
        camera_manager.stop()

@app.route('/video_feed')
def video_feed():
    # Adding Cache-Control headers to prevent browser caching issues
    response = Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

if __name__ == '__main__':
    # Disabling reloader is mandatory for macOS camera stability
    app.run(debug=True, port=5001, use_reloader=False)
