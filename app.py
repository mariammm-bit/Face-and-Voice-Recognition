import streamlit as st
import cv2
import numpy as np
import os
import pickle
import time
import tempfile
import librosa
import sounddevice as sd
import soundfile as sf
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from PIL import Image
import warnings
import threading
from queue import Queue
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Biometric Recognition System",
    page_icon="🔐",
    layout="wide"
)

# Initialize session state
if 'face_system' not in st.session_state:
    st.session_state.face_system = None
if 'voice_system' not in st.session_state:
    st.session_state.voice_system = None
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = "Home"
if 'registration_name' not in st.session_state:
    st.session_state.registration_name = ""
if 'is_recording_face' not in st.session_state:
    st.session_state.is_recording_face = False
if 'collected_samples' not in st.session_state:
    st.session_state.collected_samples = 0
if 'target_samples' not in st.session_state:
    st.session_state.target_samples = 20
if 'captured_faces' not in st.session_state:
    st.session_state.captured_faces = []
if 'recognizing_face' not in st.session_state:
    st.session_state.recognizing_face = False
if 'voice_recording' not in st.session_state:
    st.session_state.voice_recording = False
if 'video_capture' not in st.session_state:
    st.session_state.video_capture = None
if 'frame_placeholder' not in st.session_state:
    st.session_state.frame_placeholder = None
if 'recording_status' not in st.session_state:
    st.session_state.recording_status = "Ready"
if 'recorded_audio' not in st.session_state:
    st.session_state.recorded_audio = None

# ==================== VIDEO CAPTURE THREAD ====================
class VideoCaptureThread:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.running = False
        self.frame_queue = Queue(maxsize=1)
        self.thread = None
    
    def start(self):
        """Start video capture thread"""
        if self.running:
            return False
        
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                st.error("❌ Cannot open camera. Please check camera connection.")
                return False
            
            self.running = True
            self.thread = threading.Thread(target=self._capture_frames, daemon=True)
            self.thread.start()
            time.sleep(0.5)  # Allow camera to warm up
            return True
            
        except Exception as e:
            st.error(f"❌ Error starting camera: {e}")
            return False
    
    def _capture_frames(self):
        """Capture frames from camera"""
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Put frame in queue, replace if full
                    if self.frame_queue.full():
                        self.frame_queue.get_nowait()
                    self.frame_queue.put(frame)
                else:
                    time.sleep(0.01)
            except:
                time.sleep(0.01)
    
    def get_frame(self):
        """Get latest frame from queue"""
        try:
            return self.frame_queue.get_nowait()
        except:
            return None
    
    def stop(self):
        """Stop video capture"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        self.cap = None
        self.thread = None

# ==================== AUDIO RECORDER ====================
class AudioRecorder:
    def __init__(self):
        self.sample_rate = 16000
        self.recording = False
        self.audio_data = None
        self.recording_thread = None
    
    def start_recording(self, duration=3):
        """Start recording audio for specified duration"""
        self.recording = True
        st.session_state.recording_status = "Recording..."
        
        def record():
            try:
                # Record audio
                self.audio_data = sd.rec(int(duration * self.sample_rate), 
                                        samplerate=self.sample_rate, 
                                        channels=1)
                sd.wait()  # Wait for recording to complete
                
                # Save to temporary file
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                sf.write(temp_file.name, self.audio_data, self.sample_rate)
                
                self.recording = False
                st.session_state.recording_status = "Recording Complete"
                st.session_state.recorded_audio = temp_file.name
                
            except Exception as e:
                st.error(f"❌ Recording error: {e}")
                self.recording = False
                st.session_state.recording_status = "Recording Failed"
        
        # Start recording in a thread
        self.recording_thread = threading.Thread(target=record, daemon=True)
        self.recording_thread.start()
        return True
    
    def is_recording(self):
        """Check if currently recording"""
        return self.recording
    
    def get_audio_file(self):
        """Get path to recorded audio file"""
        return st.session_state.recorded_audio

# ==================== FACE RECOGNITION CLASS ====================
class ImprovedFaceRec:
    def __init__(self):
        # Initialize face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # LBPH recognizer with better parameters
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=80
        )
        
        self.names = []
        self.data_file = "faces_data.yml"
        self.names_file = "face_names.pkl"
        self.faces_dir = "faces_data"
        
        # Create directories
        os.makedirs(self.faces_dir, exist_ok=True)
        
        # Load existing data
        self.load_data()
    
    def load_data(self):
        """Load trained face data"""
        try:
            # Load names
            if os.path.exists(self.names_file):
                with open(self.names_file, 'rb') as f:
                    self.names = pickle.load(f)
                st.success(f"✓ Loaded {len(self.names)} face samples")
            
            # Load model
            if os.path.exists(self.data_file):
                self.recognizer.read(self.data_file)
                st.success(f"✓ Face model loaded with {len(set(self.names))} persons")
                return True
            else:
                st.warning("⚠️ No face model found")
                return False
                
        except Exception as e:
            st.error(f"❌ Error loading face data: {e}")
            self.names = []
            return False
    
    def save_data(self):
        """Save trained face data"""
        try:
            # Save model
            self.recognizer.write(self.data_file)
            
            # Save names
            with open(self.names_file, 'wb') as f:
                pickle.dump(self.names, f)
            
            st.success("✓ Face data saved")
            return True
            
        except Exception as e:
            st.error(f"❌ Error saving face data: {e}")
            return False
    
    def detect_faces(self, gray_frame):
        """Detect faces in frame"""
        try:
            if self.face_cascade.empty():
                return []
            
            # Ensure frame is grayscale
            if len(gray_frame.shape) == 3:
                gray_frame = cv2.cvtColor(gray_frame, cv2.COLOR_BGR2GRAY)
            
            faces = self.face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(100, 100)
            )
            return faces
            
        except Exception as e:
            return []
    
    def preprocess_face(self, face_img):
        """Preprocess face for recognition"""
        try:
            if face_img is None or face_img.size == 0:
                return None
            
            # Convert to grayscale if needed
            if len(face_img.shape) == 3:
                face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            else:
                face_gray = face_img
            
            # Resize to standard size
            face_resized = cv2.resize(face_gray, (200, 200))
            
            # Enhance contrast
            face_resized = cv2.equalizeHist(face_resized)
            
            return face_resized
            
        except Exception as e:
            return None
    
    def register_person(self, name, face_images):
        """Register a new person"""
        try:
            if not name or len(face_images) == 0:
                return False
            
            faces = []
            labels = []
            
            for face_img in face_images:
                if face_img is None:
                    continue
                    
                processed_face = self.preprocess_face(face_img)
                if processed_face is not None:
                    faces.append(processed_face)
                    
                    # Add name to list if not exists
                    if name not in self.names:
                        self.names.append(name)
                    
                    # Use name index as label
                    label = self.names.index(name)
                    labels.append(label)
            
            if len(faces) == 0:
                return False
            
            # Convert to numpy arrays
            faces_array = np.array(faces)
            labels_array = np.array(labels)
            
            # Train or update model
            if os.path.exists(self.data_file):
                # Update existing model
                self.recognizer.update(faces_array, labels_array)
                st.success(f"✓ Updated model for {name}")
            else:
                # Train new model
                self.recognizer.train(faces_array, labels_array)
                st.success(f"✓ Trained new model for {name}")
            
            # Save data
            self.save_data()
            
            # Save face images to directory
            person_dir = os.path.join(self.faces_dir, name)
            os.makedirs(person_dir, exist_ok=True)
            
            for i, face_img in enumerate(face_images):
                if face_img is not None:
                    cv2.imwrite(os.path.join(person_dir, f"sample_{i}.jpg"), face_img)
            
            st.success(f"✓ Registered {name} with {len(faces)} samples")
            return True
            
        except Exception as e:
            st.error(f"❌ Error registering person: {e}")
            return False
    
    def recognize_face(self, face_image):
        """Recognize a face"""
        try:
            if len(self.names) == 0:
                return "No faces registered", 0.0, False
            
            processed_face = self.preprocess_face(face_image)
            if processed_face is None:
                return "Error processing", 0.0, False
            
            # Predict
            label, confidence = self.recognizer.predict(processed_face)
            
            # LBPH: lower confidence = better match
            if confidence < 65 and label < len(self.names):
                name = self.names[label]
                confidence_percent = 100 - min(confidence, 100)
                return name, confidence_percent, True
            else:
                return "Unknown", confidence, False
                
        except Exception as e:
            return "Error", 0.0, False
    
    def get_statistics(self):
        """Get face system statistics"""
        stats = {
            'total_samples': len(self.names),
            'unique_persons': 0,
            'persons': {}
        }
        
        if self.names:
            unique_names = set(self.names)
            stats['unique_persons'] = len(unique_names)
            
            for name in unique_names:
                stats['persons'][name] = self.names.count(name)
        
        return stats

# ==================== VOICE RECOGNITION CLASS ====================
class VoiceRecognition:
    def __init__(self):
        self.model = None
        self.encoder = LabelEncoder()
        self.model_file = "voice_model.pkl"
        self.training_data_dir = "training_data"
        self.audio_recorder = AudioRecorder()
        
        # Create directories
        os.makedirs(self.training_data_dir, exist_ok=True)
        
        # Load existing model
        self.load_model()
    
    def load_model(self):
        """Load trained voice model"""
        try:
            if os.path.exists(self.model_file):
                with open(self.model_file, 'rb') as f:
                    data = pickle.load(f)
                self.model = data['model']
                self.encoder = data['encoder']
                st.success(f"✓ Loaded voice model with {len(self.encoder.classes_)} speakers")
                return True
        except:
            return False
    
    def save_model(self):
        """Save trained voice model"""
        try:
            if self.model is not None:
                data = {
                    'model': self.model,
                    'encoder': self.encoder
                }
                with open(self.model_file, 'wb') as f:
                    pickle.dump(data, f)
                st.success("✓ Voice model saved")
                return True
        except Exception as e:
            st.error(f"❌ Error saving voice model: {e}")
        return False
    
    def extract_features(self, audio_file):
        """Extract MFCC features from audio"""
        try:
            audio, sr = librosa.load(audio_file, sr=None)
            
            # Ensure audio has content
            if len(audio) < 1000:
                return None
            
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
            return np.mean(mfcc.T, axis=0)
        except Exception as e:
            st.error(f"❌ Error extracting features: {e}")
            return None
    
    def record_voice(self, duration=3):
        """Record voice from microphone"""
        try:
            if self.audio_recorder.start_recording(duration):
                return True
            return False
        except Exception as e:
            st.error(f"❌ Error recording audio: {e}")
            return False
    
    def get_recorded_audio(self):
        """Get path to recorded audio file"""
        return self.audio_recorder.get_audio_file()
    
    def train_model(self):
        """Train voice recognition model"""
        try:
            # Collect all training data
            X, y = [], []
            
            if os.path.exists(self.training_data_dir):
                for person in os.listdir(self.training_data_dir):
                    person_path = os.path.join(self.training_data_dir, person)
                    if os.path.isdir(person_path):
                        audio_files = [f for f in os.listdir(person_path) if f.lower().endswith('.wav')]
                        
                        for audio_file in audio_files:
                            file_path = os.path.join(person_path, audio_file)
                            features = self.extract_features(file_path)
                            
                            if features is not None:
                                X.append(features)
                                y.append(person)
            
            if len(X) == 0:
                return False, "No valid training data found"
            
            # Check for multiple persons
            unique_persons = set(y)
            if len(unique_persons) < 2:
                return False, f"Need at least 2 persons. Found {len(unique_persons)}."
            
            # Encode labels
            self.encoder.fit(y)
            y_encoded = self.encoder.transform(y)
            
            # Create and train model
            self.model = SVC(kernel='linear', probability=True, random_state=42)
            self.model.fit(X, y_encoded)
            
            # Save model
            self.save_model()
            
            return True, f"Trained with {len(X)} samples from {len(unique_persons)} persons"
            
        except Exception as e:
            return False, f"Error training: {e}"
    
    def recognize_voice(self, audio_file):
        """Recognize voice from audio file"""
        try:
            if self.model is None:
                return None, 0.0, {}
            
            features = self.extract_features(audio_file)
            if features is None:
                return None, 0.0, {}
            
            features = features.reshape(1, -1)
            
            # Get probabilities
            proba = self.model.predict_proba(features)[0]
            pred_idx = np.argmax(proba)
            
            # Get speaker and confidence
            speaker = self.encoder.inverse_transform([pred_idx])[0]
            confidence = proba[pred_idx] * 100
            
            # Get all probabilities
            all_probs = {}
            for idx, spkr in enumerate(self.encoder.classes_):
                all_probs[spkr] = proba[idx] * 100
            
            return speaker, confidence, all_probs
            
        except Exception as e:
            return None, 0.0, {}

# ==================== STREAMLIT APP FUNCTIONS ====================
def show_home():
    st.title("🔐 Biometric Recognition System")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👤 Face Recognition")
        st.markdown("""
        - Register faces from webcam
        - Real-time face detection
        - Identify registered persons
        - Uses OpenCV LBPH algorithm
        """)
        
        if st.button("Initialize Face System", use_container_width=True):
            try:
                st.session_state.face_system = ImprovedFaceRec()
                st.success("✅ Face system initialized!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    with col2:
        st.markdown("### 🎤 Voice Recognition")
        st.markdown("""
        - Voice sample registration
        - Voiceprint analysis
        - Speaker identification
        - Uses MFCC + SVM algorithm
        """)
        
        if st.button("Initialize Voice System", use_container_width=True):
            try:
                st.session_state.voice_system = VoiceRecognition()
                st.success("✅ Voice system initialized!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    st.markdown("### 📊 System Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Face System Status")
        if st.session_state.face_system:
            stats = st.session_state.face_system.get_statistics()
            if stats['unique_persons'] > 0:
                st.success(f"✅ {stats['unique_persons']} person(s) registered")
                with st.expander("View Details"):
                    st.write(f"**Total samples:** {stats['total_samples']}")
                    for person, count in stats['persons'].items():
                        st.write(f"👤 **{person}**: {count} samples")
            else:
                st.warning("⚠️ No faces registered yet")
        else:
            st.warning("⚠️ Not initialized")
    
    with col2:
        st.markdown("#### Voice System Status")
        if st.session_state.voice_system:
            if st.session_state.voice_system.model is not None:
                speaker_count = len(st.session_state.voice_system.encoder.classes_)
                st.success(f"✅ Model trained - {speaker_count} speaker(s)")
                with st.expander("View Speakers"):
                    for speaker in st.session_state.voice_system.encoder.classes_:
                        st.write(f"🎤 **{speaker}**")
            else:
                # Check for training data
                if os.path.exists("training_data"):
                    persons = []
                    for person in os.listdir("training_data"):
                        person_path = os.path.join("training_data", person)
                        if os.path.isdir(person_path):
                            wav_files = [f for f in os.listdir(person_path) if f.endswith('.wav')]
                            if wav_files:
                                persons.append(person)
                    
                    if persons:
                        st.info(f"📁 Training data found: {len(persons)} persons")
                    else:
                        st.warning("⚠️ No training data found")
                else:
                    st.warning("⚠️ Not trained")
        else:
            st.warning("⚠️ Not initialized")
    
    st.markdown("---")
    st.info("💡 Use the sidebar to navigate between different functions")

def start_video_capture():
    """Start video capture thread"""
    if st.session_state.video_capture is None:
        st.session_state.video_capture = VideoCaptureThread()
    
    if not st.session_state.video_capture.running:
        if st.session_state.video_capture.start():
            return True
        else:
            # Try different camera indices
            for i in range(1, 4):
                st.info(f"Trying camera index {i}...")
                st.session_state.video_capture = VideoCaptureThread(camera_index=i)
                if st.session_state.video_capture.start():
                    st.success(f"✅ Camera found on index {i}")
                    return True
            
            st.error("❌ No camera found. Please check your camera connection.")
            return False
    return True

def stop_video_capture():
    """Stop video capture thread"""
    if st.session_state.video_capture is not None:
        st.session_state.video_capture.stop()
        st.session_state.video_capture = None

# ==================== FACE RECOGNITION PAGES ====================
def register_face():
    st.title("👤 Register Face")
    
    # Initialize if needed
    if st.session_state.face_system is None:
        st.session_state.face_system = ImprovedFaceRec()
        st.warning("Face system initialized. Please start registration again.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Registration Settings")
        
        with st.form("register_form"):
            name = st.text_input("Enter name for registration:")
            target_samples = st.slider("Number of samples:", 5, 30, 20)
            
            submit_button = st.form_submit_button("🎬 Start Registration")
            
            if submit_button:
                if not name:
                    st.error("Please enter a name")
                else:
                    st.session_state.registration_name = name
                    st.session_state.target_samples = target_samples
                    st.session_state.collected_samples = 0
                    st.session_state.is_recording_face = True
                    st.session_state.captured_faces = []
                    st.success(f"✅ Registration started for **{name}**!")
                    st.info(f"Look at the camera. {target_samples} samples will be captured automatically.")
        
        # Stop button
        if st.session_state.is_recording_face:
            if st.button("⏹️ Stop Registration", type="secondary"):
                st.session_state.is_recording_face = False
                stop_video_capture()
                if len(st.session_state.captured_faces) > 0:
                    success = st.session_state.face_system.register_person(
                        st.session_state.registration_name,
                        st.session_state.captured_faces
                    )
                    if success:
                        st.success(f"✅ {st.session_state.registration_name} registered with {len(st.session_state.captured_faces)} samples!")
                        st.session_state.captured_faces = []
                        st.rerun()
                    else:
                        st.error("❌ Failed to register person")
    
    with col2:
        st.markdown("### 📹 Live Video Feed")
        
        if st.session_state.is_recording_face:
            # Progress display
            progress_col1, progress_col2 = st.columns(2)
            with progress_col1:
                st.metric("Samples", f"{st.session_state.collected_samples}/{st.session_state.target_samples}")
            with progress_col2:
                progress_percent = (st.session_state.collected_samples / st.session_state.target_samples) * 100
                st.progress(progress_percent / 100)
            
            # Create frame placeholder
            if st.session_state.frame_placeholder is None:
                st.session_state.frame_placeholder = st.empty()
            
            # Start video capture
            if start_video_capture():
                last_capture_time = time.time()
                
                # Use a container for live updates
                video_container = st.container()
                
                with video_container:
                    while st.session_state.is_recording_face:
                        try:
                            # Get frame from camera
                            frame = st.session_state.video_capture.get_frame()
                            
                            if frame is not None:
                                # Convert to grayscale for face detection
                                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                                
                                # Detect faces
                                faces = st.session_state.face_system.detect_faces(gray)
                                display_img = frame.copy()
                                
                                if len(faces) == 1:
                                    (x, y, w, h) = faces[0]
                                    
                                    current_time = time.time()
                                    if current_time - last_capture_time > 0.5:  # Capture every 0.5 seconds
                                        if st.session_state.collected_samples < st.session_state.target_samples:
                                            # Extract face
                                            face_roi = frame[y:y+h, x:x+w]
                                            
                                            # Store face
                                            st.session_state.captured_faces.append(face_roi)
                                            st.session_state.collected_samples += 1
                                            last_capture_time = current_time
                                            
                                            # Draw green rectangle for captured
                                            cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                                            cv2.putText(display_img, f"✓ {st.session_state.collected_samples}", 
                                                      (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                                            
                                            # Auto-stop when done
                                            if st.session_state.collected_samples >= st.session_state.target_samples:
                                                st.session_state.is_recording_face = False
                                                stop_video_capture()
                                                success = st.session_state.face_system.register_person(
                                                    st.session_state.registration_name,
                                                    st.session_state.captured_faces
                                                )
                                                if success:
                                                    st.success(f"✅ {st.session_state.registration_name} registered!")
                                                    st.session_state.captured_faces = []
                                                    st.rerun()
                                        else:
                                            cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 255), 2)
                                            cv2.putText(display_img, "Ready", 
                                                      (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                                    else:
                                        cv2.rectangle(display_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                                        cv2.putText(display_img, "Face detected", 
                                                  (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                                
                                elif len(faces) > 1:
                                    cv2.putText(display_img, "Multiple faces", 
                                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                                else:
                                    cv2.putText(display_img, "No face detected", 
                                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                                
                                # Convert BGR to RGB for display
                                display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
                                
                                # Update frame in placeholder
                                st.session_state.frame_placeholder.image(display_rgb, channels="RGB")
                        
                        except Exception as e:
                            st.error(f"❌ Error processing video: {e}")
                            break
                        
                        time.sleep(0.03)  # ~30 FPS
        else:
            st.info("👆 Start registration to begin face capture")
            
            # Preview camera
            if st.button("📷 Start Camera Preview"):
                if start_video_capture():
                    preview_placeholder = st.empty()
                    
                    stop_preview = False
                    col1, col2 = st.columns(2)
                    
                    with col2:
                        if st.button("Stop Preview"):
                            stop_preview = True
                            stop_video_capture()
                            st.rerun()
                    
                    while not stop_preview:
                        frame = st.session_state.video_capture.get_frame()
                        if frame is not None:
                            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            preview_placeholder.image(rgb_frame, channels="RGB")
                        
                        time.sleep(0.03)

def recognize_face():
    st.title("🔍 Recognize Faces")
    
    if st.session_state.face_system is None:
        st.error("Face system not initialized! Please initialize from Home page.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📹 Live Recognition")
        
        # Start/Stop buttons
        col_start, col_stop = st.columns(2)
        with col_start:
            if st.button("🎬 Start Live Recognition", use_container_width=True):
                st.session_state.recognizing_face = True
        
        with col_stop:
            if st.button("⏹️ Stop Recognition", use_container_width=True):
                st.session_state.recognizing_face = False
                stop_video_capture()
        
        if st.session_state.recognizing_face:
            # Create frame placeholder
            if st.session_state.frame_placeholder is None:
                st.session_state.frame_placeholder = st.empty()
            
            # Start video capture
            if start_video_capture():
                recognized_names = []
                result_container = st.container()
                
                while st.session_state.recognizing_face:
                    try:
                        # Get frame from camera
                        frame = st.session_state.video_capture.get_frame()
                        
                        if frame is not None:
                            # Convert to grayscale
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            
                            # Detect faces
                            faces = st.session_state.face_system.detect_faces(gray)
                            display_img = frame.copy()
                            
                            current_recognized = []
                            
                            for (x, y, w, h) in faces:
                                # Extract face region
                                face_roi = frame[y:y+h, x:x+w]
                                
                                # Recognize face
                                name, confidence, is_known = st.session_state.face_system.recognize_face(face_roi)
                                
                                if is_known:
                                    color = (0, 255, 0)  # Green for known
                                    text = f"{name} ({confidence:.0f}%)"
                                    current_recognized.append((name, confidence))
                                    
                                    # Add to recognized names list if not already there
                                    if name not in recognized_names:
                                        recognized_names.append(name)
                                else:
                                    color = (0, 0, 255)  # Red for unknown
                                    text = name
                                
                                # Draw rectangle around face
                                cv2.rectangle(display_img, (x, y), (x+w, y+h), color, 2)
                                
                                # Put text above rectangle
                                cv2.putText(display_img, text, (x, y-10), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            
                            # Convert BGR back to RGB for display
                            display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
                            
                            # Update frame in placeholder
                            st.session_state.frame_placeholder.image(display_rgb, channels="RGB")
                            
                            # Show recognition summary
                            if current_recognized:
                                with result_container:
                                    st.success("✅ Recognition Results:")
                                    for name, confidence in current_recognized:
                                        st.write(f"👤 **{name}** - Confidence: {confidence:.0f}%")
                    
                    except Exception as e:
                        st.error(f"❌ Error processing video: {e}")
                        break
                    
                    time.sleep(0.03)  # ~30 FPS
    
    with col2:
        st.markdown("### 📁 Upload Image")
        uploaded_file = st.file_uploader("Upload image for recognition", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file:
            try:
                # Read image
                img = Image.open(uploaded_file)
                st.image(img, caption="Uploaded Image")
                
                # Convert to BGR
                img_array = np.array(img)
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                # Convert to grayscale
                gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                
                # Detect faces
                faces = st.session_state.face_system.detect_faces(gray)
                display_img = img_bgr.copy()
                
                recognized = []
                
                for (x, y, w, h) in faces:
                    # Extract face region
                    face_roi = img_bgr[y:y+h, x:x+w]
                    
                    # Recognize face
                    name, confidence, is_known = st.session_state.face_system.recognize_face(face_roi)
                    
                    if is_known:
                        color = (0, 255, 0)  # Green for known
                        text = f"{name} ({confidence:.0f}%)"
                        recognized.append((name, confidence))
                    else:
                        color = (0, 0, 255)  # Red for unknown
                        text = name
                    
                    # Draw rectangle
                    cv2.rectangle(display_img, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(display_img, text, (x, y-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Convert BGR back to RGB for display
                display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
                
                # Display result
                st.image(display_rgb, caption="Recognition Result")
                
                # Show recognition summary
                if recognized:
                    st.success("✅ Recognized:")
                    for name, confidence in recognized:
                        st.write(f"👤 **{name}** - {confidence:.0f}%")
                elif len(faces) > 0:
                    st.warning("⚠️ Faces detected but not recognized")
                    
            except Exception as e:
                st.error(f"❌ Error processing uploaded image: {e}")

# ==================== VOICE RECOGNITION PAGES ====================
def register_voice():
    st.title("🎤 Register Voice")
    
    if st.session_state.voice_system is None:
        st.session_state.voice_system = VoiceRecognition()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Record New Voice Sample")
        
        with st.form("voice_form"):
            name = st.text_input("Enter speaker name:")
            num_samples = st.number_input("Number of samples to record:", min_value=1, max_value=10, value=3)
            record_seconds = st.slider("Recording duration (seconds):", 1, 10, 3)
            
            if st.form_submit_button("🎙️ Start Recording"):
                if not name:
                    st.error("Please enter a name")
                else:
                    # Create directory for person
                    person_dir = os.path.join("training_data", name)
                    os.makedirs(person_dir, exist_ok=True)
                    
                    # Record samples
                    for i in range(num_samples):
                        with st.spinner(f"Recording sample {i+1}/{num_samples}..."):
                            st.info(f"Speak now for sample {i+1}")
                            
                            # Create a placeholder for countdown
                            countdown_placeholder = st.empty()
                            
                            # Countdown before recording
                            for count in range(3, 0, -1):
                                countdown_placeholder.warning(f"Recording starts in {count}...")
                                time.sleep(1)
                            
                            countdown_placeholder.info("🎤 Recording... Speak now!")
                            
                            # Record audio
                            temp_file = os.path.join(person_dir, f"sample_{i+1}.wav")
                            recording = sd.rec(int(record_seconds * 16000), 
                                             samplerate=16000, 
                                             channels=1)
                            sd.wait()  # Wait for recording to complete
                            sf.write(temp_file, recording, 16000)
                            
                            countdown_placeholder.success(f"✓ Sample {i+1} recorded")
                            time.sleep(1)  # Pause between recordings
                    
                    st.success(f"✅ {num_samples} samples recorded for {name}")
                    st.balloons()
    
    with col2:
        st.markdown("### 📁 Upload Voice Samples")
        
        uploaded_files = st.file_uploader(
            "Upload WAV files",
            type=['wav'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            speaker_name = st.text_input("Enter speaker name for uploaded files:")
            
            if speaker_name and st.button("Save Uploaded Samples"):
                # Create directory for person
                person_dir = os.path.join("training_data", speaker_name)
                os.makedirs(person_dir, exist_ok=True)
                
                # Save uploaded files
                for i, uploaded_file in enumerate(uploaded_files):
                    # Save to file
                    file_path = os.path.join(person_dir, f"uploaded_{i+1}.wav")
                    with open(file_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                
                st.success(f"✓ {len(uploaded_files)} samples saved for {speaker_name}")
        
        st.markdown("---")
        st.markdown("### 📊 Current Training Data")
        
        if os.path.exists("training_data"):
            persons = []
            for person in os.listdir("training_data"):
                person_path = os.path.join("training_data", person)
                if os.path.isdir(person_path):
                    wav_files = [f for f in os.listdir(person_path) if f.endswith('.wav')]
                    if wav_files:
                        persons.append((person, len(wav_files)))
            
            if persons:
                st.info(f"Found {len(persons)} persons with voice samples:")
                for person, count in persons:
                    st.write(f"🎤 **{person}**: {count} samples")
            else:
                st.warning("No voice samples found")
        else:
            st.info("No training data directory yet")

def train_voice():
    st.title("🤖 Train Voice Model")
    
    if st.session_state.voice_system is None:
        st.session_state.voice_system = VoiceRecognition()
    
    # Check for training data
    if not os.path.exists("training_data"):
        st.error("No training data directory found!")
        st.info("""
        **Please add training data:**
        1. Go to "Register Voice" page
        2. Record voice samples or upload WAV files
        3. Organize samples by person name
        """)
        return
    
    persons = []
    total_samples = 0
    for person in os.listdir("training_data"):
        person_path = os.path.join("training_data", person)
        if os.path.isdir(person_path):
            wav_files = [f for f in os.listdir(person_path) if f.endswith('.wav')]
            if wav_files:
                persons.append((person, len(wav_files)))
                total_samples += len(wav_files)
    
    if not persons:
        st.error("No voice samples found in training_data directory!")
        return
    
    st.info(f"Found {len(persons)} persons with {total_samples} total samples")
    
    with st.expander("View Training Data Details"):
        for person, count in persons:
            st.write(f"🎤 **{person}**: {count} samples")
            
            # List sample files
            person_path = os.path.join("training_data", person)
            sample_files = [f for f in os.listdir(person_path) if f.endswith('.wav')]
            for sample in sample_files[:5]:  # Show first 5 samples
                st.write(f"  - {sample}")
            if len(sample_files) > 5:
                st.write(f"  ... and {len(sample_files) - 5} more")
    
    if st.button("🚀 Train Model Now", type="primary", use_container_width=True):
        with st.spinner("Training model... This may take a moment."):
            success, message = st.session_state.voice_system.train_model()
            
            if success:
                st.success(f"✅ {message}")
                st.balloons()
                st.rerun()
            else:
                st.error(f"❌ {message}")

def recognize_voice():
    st.title("🎤 Recognize Voice")
    
    if st.session_state.voice_system is None:
        st.error("Voice system not initialized! Please initialize from Home page.")
        return
    
    if st.session_state.voice_system.model is None:
        st.error("Voice model not trained! Please train the model first.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎙️ Live Recording")
        
        # Recording settings
        record_seconds = st.slider("Recording duration (seconds):", 1, 10, 3)
        
        # Recording status
        status_placeholder = st.empty()
        audio_placeholder = st.empty()
        result_placeholder = st.empty()
        
        if st.button("🎤 Record & Recognize", use_container_width=True):
            with st.spinner("Preparing to record..."):
                # Countdown
                countdown_placeholder = st.empty()
                for count in range(3, 0, -1):
                    countdown_placeholder.warning(f"Recording starts in {count}...")
                    time.sleep(1)
                
                countdown_placeholder.info("🎤 Recording... Speak now!")
                
                # Record audio
                temp_file = "temp_recording.wav"
                recording = sd.rec(int(record_seconds * 16000), 
                                 samplerate=16000, 
                                 channels=1)
                sd.wait()  # Wait for recording to complete
                sf.write(temp_file, recording, 16000)
                
                countdown_placeholder.success("✓ Recording complete!")
                
                # Play audio
                with open(temp_file, "rb") as audio_file:
                    audio_bytes = audio_file.read()
                audio_placeholder.audio(audio_bytes, format="audio/wav")
                
                # Recognize
                speaker, confidence, all_probs = st.session_state.voice_system.recognize_voice(temp_file)
                
                if speaker:
                    result_placeholder.success(f"✅ Identified as: **{speaker}**")
                    result_placeholder.info(f"Confidence: **{confidence:.1f}%**")
                    
                    with st.expander("View all probabilities"):
                        for spkr, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                            st.write(f"{spkr}: {prob:.1f}%")
                else:
                    result_placeholder.error("❌ Could not recognize speaker")
    
    with col2:
        st.markdown("### 📁 Upload Audio File")
        
        uploaded_file = st.file_uploader("Upload WAV file", type=['wav'])
        
        if uploaded_file:
            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                tmp.write(uploaded_file.read())
                temp_path = tmp.name
            
            try:
                # Play audio
                st.audio(uploaded_file)
                
                # Recognize
                speaker, confidence, all_probs = st.session_state.voice_system.recognize_voice(temp_path)
                
                if speaker:
                    st.success(f"✅ Identified as: **{speaker}**")
                    st.info(f"Confidence: **{confidence:.1f}%**")
                    
                    with st.expander("View all probabilities"):
                        for spkr, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                            st.write(f"{spkr}: {prob:.1f}%")
                else:
                    st.error("❌ Could not recognize speaker")
            finally:
                # Clean up temp file
                try:
                    os.unlink(temp_path)
                except:
                    pass

# ==================== SIDEBAR NAVIGATION ====================
st.sidebar.title("🔐 Biometric System")
st.sidebar.markdown("---")

# Navigation options
nav_options = {
    "Home": "🏠 Home",
    "Register Face": "👤 Register Face",
    "Recognize Face": "🔍 Recognize Face",
    "Register Voice": "🎤 Register Voice",
    "Train Voice": "🤖 Train Voice",
    "Recognize Voice": "🎤 Recognize Voice"
}

st.sidebar.markdown("### 📍 Navigation")

for key, label in nav_options.items():
    if st.sidebar.button(label, key=f"nav_{key}", use_container_width=True):
        # Stop video capture when switching tabs
        if st.session_state.video_capture is not None:
            stop_video_capture()
        st.session_state.current_tab = key
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 📦 Requirements")
with st.sidebar.expander("Show requirements"):
    st.code("""
    pip install streamlit opencv-python numpy pillow librosa scikit-learn sounddevice soundfile
    """)

# Clean up on exit
import atexit
@atexit.register
def cleanup():
    if st.session_state.video_capture is not None:
        stop_video_capture()

# ==================== MAIN APP ROUTING ====================
if st.session_state.current_tab == "Home":
    show_home()
elif st.session_state.current_tab == "Register Face":
    register_face()
elif st.session_state.current_tab == "Recognize Face":
    recognize_face()
elif st.session_state.current_tab == "Register Voice":
    register_voice()
elif st.session_state.current_tab == "Train Voice":
    train_voice()
elif st.session_state.current_tab == "Recognize Voice":
    recognize_voice()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🔐 Biometric Recognition System | Face & Voice Authentication</p>
</div>
""", unsafe_allow_html=True)