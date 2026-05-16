import cv2
import numpy as np
import os
import pickle
import time

class ImprovedFaceRec:
    def __init__(self):
        # Initialize face detector with multiple classifiers for better detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # LBPH recognizer with better parameters
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=80
        )
        
        self.names = []
        self.data_file = "faces_data.yml"
        self.names_file = "names.pkl"
        self.load_data()
        
        # Variables for tracking registration
        self.registration_active = False
        self.samples_collected = 0
        self.max_samples = 20  # Collect 20 samples per person
        
    def load_data(self):
        """Load trained data"""
        if os.path.exists(self.names_file):
            with open(self.names_file, "rb") as f:
                self.names = pickle.load(f)
        else:
            self.names = []
            
        if os.path.exists(self.data_file):
            self.recognizer.read(self.data_file)
            print(f"✓ Loaded {len(self.names)} registered faces")
        else:
            print("⚠ No trained data found. Please register faces first.")
    
    def save_data(self):
        """Save trained data"""
        self.recognizer.write(self.data_file)
        with open(self.names_file, "wb") as f:
            pickle.dump(self.names, f)
        print(f"✓ Data saved: {len(self.names)} faces")
    
    def register_face(self, name):
        """Register a new face with multiple samples"""
        print(f"\n📸 Registering face for: {name}")
        print("Instructions:")
        print("1. Look directly at the camera")
        print("2. Move your head slightly for different angles")
        print("3. System will automatically capture 20 samples")
        print("4. Press 'q' anytime to cancel")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Cannot open camera")
            return
        
        faces = []
        labels = []
        self.registration_active = True
        self.samples_collected = 0
        
        # Add name if new
        if name not in self.names:
            self.names.append(name)
            label_id = len(self.names) - 1
        else:
            label_id = self.names.index(name)
        
        cv2.namedWindow('Register Face', cv2.WINDOW_NORMAL)
        
        while self.registration_active and self.samples_collected < self.max_samples:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Apply histogram equalization for better contrast
            gray_eq = cv2.equalizeHist(gray)
            
            # Detect faces with adjusted parameters
            detected_faces = self.face_cascade.detectMultiScale(
                gray_eq, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(100, 100)
            )
            
            for (x, y, w, h) in detected_faces:
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Extract face ROI
                face_roi = gray[y:y+h, x:x+w]
                
                # Resize face to consistent size
                face_resized = cv2.resize(face_roi, (200, 200))
                
                # Collect samples every 5 frames
                if self.samples_collected < self.max_samples and len(detected_faces) > 0:
                    faces.append(face_resized)
                    labels.append(label_id)
                    self.samples_collected += 1
                    
                    print(f"✓ Sample {self.samples_collected}/{self.max_samples} captured")
                    
                    # Wait a bit between samples
                    time.sleep(0.1)
            
            # Display status
            status_text = f"Capturing: {self.samples_collected}/{self.max_samples}"
            cv2.putText(frame, status_text, (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to cancel", (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow('Register Face', frame)
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.registration_active = False
                print("⚠ Registration cancelled")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Train model if we collected samples
        if len(faces) >= 5:  # At least 5 samples
            print(f"\n🎯 Training model with {len(faces)} samples...")
            
            # Convert to numpy arrays
            faces_array = np.array(faces)
            labels_array = np.array(labels)
            
            # Check if model already has data
            if os.path.exists(self.data_file):
                self.recognizer.update(faces_array, labels_array)
                print("✓ Model updated")
            else:
                self.recognizer.train(faces_array, labels_array)
                print("✓ New model trained")
            
            self.save_data()
            print(f"✅ {name} successfully registered!")
        elif len(faces) > 0:
            print(f"⚠ Collected only {len(faces)} samples. Need at least 5 for good accuracy.")
        
        self.registration_active = False
    
    def recognize_faces(self, test_mode=False):
        """Recognize faces in real-time"""
        if len(self.names) == 0:
            print("❌ No faces registered! Please register faces first.")
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Cannot open camera")
            return
        
        print("\n🔍 Face Recognition Active")
        print("Press 'q' to quit")
        
        recognition_window = 'Face Recognition'
        if test_mode:
            recognition_window = 'Test Mode - Face Recognition'
        
        cv2.namedWindow(recognition_window, cv2.WINDOW_NORMAL)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to capture frame")
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray_eq, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(100, 100)
            )
            
            recognized_any = False
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (200, 200))
                
                # Predict
                label, confidence = self.recognizer.predict(face_resized)
                
                # Lower confidence = better match
                if confidence < 65:  # High confidence threshold
                    name = self.names[label]
                    confidence_percent = 100 - confidence
                    
                    # Green for known faces
                    color = (0, 255, 0)
                    text = f"{name} ({confidence_percent:.0f}%)"
                    
                    if not test_mode:
                        print(f"✅ Recognized: {name} ({confidence_percent:.0f}% confidence)")
                    recognized_any = True
                else:
                    # Red for unknown
                    color = (0, 0, 255)
                    text = "Unknown"
                    
                    if not test_mode:
                        print(f"❌ Unknown face detected")
                
                # Draw rectangle and text
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, text, (x, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Display status
            status = f"Registered: {len(self.names)} | Detected: {len(faces)}"
            cv2.putText(frame, status, (20, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow(recognition_window, frame)
            
            # Stop in test mode after first recognition
            if test_mode and recognized_any:
                print("✅ Test successful! Face recognized.")
                time.sleep(2)  # Show result for 2 seconds
                break
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if test_mode:
            print("🎯 Test completed")
    
    def test_recognition(self):
        """Test the recognition system with camera"""
        if len(self.names) == 0:
            print("❌ No faces registered! Please register faces first.")
            return
        
        print("\n🎯 Testing Recognition System")
        print("Look at the camera to test if you're recognized")
        print("System will automatically stop after recognition")
        
        self.recognize_faces(test_mode=True)
    
    def verify_person(self):
        """Check if a specific person is in database"""
        if len(self.names) == 0:
            print("❌ Database is empty!")
            return
        
        print("\n👤 Verification Mode")
        print("Looking for registered faces...")
        print("Press 'q' to stop manually")
        
        cap = cv2.VideoCapture(0)
        found = False
        check_frames = 100  # Check up to 100 frames
        
        cv2.namedWindow('Verification', cv2.WINDOW_NORMAL)
        
        for frame_count in range(check_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            
            faces = self.face_cascade.detectMultiScale(
                gray_eq, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(100, 100)
            )
            
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    face_roi = gray[y:y+h, x:x+w]
                    face_resized = cv2.resize(face_roi, (200, 200))
                    
                    label, confidence = self.recognizer.predict(face_resized)
                    
                    if confidence < 65:
                        name = self.names[label]
                        cv2.putText(frame, f"✅ Verified: {name}!", (50, 50), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        print(f"✅ Verified! You are {name}")
                        found = True
                        break
                    else:
                        cv2.putText(frame, "❌ Not in database", (50, 50), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Verification', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q') or found:
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if not found:
            print("❌ No registered face detected")
    
    def show_registered_names(self):
        """Show all registered names"""
        if self.names:
            print(f"\n📋 Registered Faces ({len(self.names)}):")
            print("-" * 30)
            unique_names = sorted(set(self.names))
            for i, name in enumerate(unique_names, 1):
                count = self.names.count(name)
                print(f"{i}. {name} ({count} samples)")
        else:
            print("📭 No faces registered")

# Main interface
def main():
    system = ImprovedFaceRec()
    
    while True:
        print("\n" + "="*50)
        print("IMPROVED FACE RECOGNITION SYSTEM")
        print("="*50)
        print("1. Register New Face (Automatic 20 samples)")
        print("2. Real-time Face Recognition")
        print("3. Test Recognition (Auto-stop after detection)")
        print("4. Verify if I'm in Database")
        print("5. Show Registered Names")
        print("6. Clear All Data")
        print("7. Exit")
        print("-"*50)
        
        choice = input("Choose option (1-7): ").strip()
        
        if choice == '1':
            name = input("Enter name to register: ").strip()
            if name:
                system.register_face(name)
            else:
                print("❌ Please enter a valid name")
        
        elif choice == '2':
            system.recognize_faces()
        
        elif choice == '3':
            system.test_recognition()
        
        elif choice == '4':
            system.verify_person()
        
        elif choice == '5':
            system.show_registered_names()
        
        elif choice == '6':
            confirm = input("⚠ Are you sure? This will delete all data! (y/n): ").lower()
            if confirm == 'y':
                if os.path.exists(system.data_file):
                    os.remove(system.data_file)
                if os.path.exists(system.names_file):
                    os.remove(system.names_file)
                system.names = []
                print("✅ All data cleared")
        
        elif choice == '7':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-7")

if __name__ == "__main__":
    main()