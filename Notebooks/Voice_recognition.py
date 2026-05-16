import numpy as np
import librosa
import os
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import sounddevice as sd
import soundfile as sf

class VoiceRecognition:
    def __init__(self):
        self.model = None
        self.encoder = LabelEncoder()
        
    def extract_features(self, audio_file):
        audio, sr = librosa.load(audio_file, sr=None)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        return np.mean(mfcc.T, axis=0)
    
    def record(self, seconds=3, filename="temp.wav"):
        print(f"Recording... ({seconds}s)")
        recording = sd.rec(int(seconds * 16000), samplerate=16000, channels=1)
        sd.wait()
        sf.write(filename, recording, 16000)
        print(f"Saved: {filename}")
        return filename
    
    def train(self, data_path="training_data"):
        X, y = [], []
        
        if os.path.exists(data_path):
            for person in os.listdir(data_path):
                person_path = os.path.join(data_path, person)
                if os.path.isdir(person_path):
                    for file in os.listdir(person_path):
                        if file.endswith('.wav'):
                            full_path = os.path.join(person_path, file)
                            features = self.extract_features(full_path)
                            X.append(features)
                            y.append(person)
        
        if len(X) == 0:
            print("No training data found")
            return False
        
        X = np.array(X)
        y_encoded = self.encoder.fit_transform(y)
        
        self.model = SVC(kernel='linear', probability=True, random_state=42)
        self.model.fit(X, y_encoded)
        
        print(f"Trained with {len(X)} samples from {len(set(y))} speakers")
        return True
    
    def predict(self, audio_file):
        if self.model is None:
            return "Model not trained", 0
        
        features = self.extract_features(audio_file).reshape(1, -1)
        proba = self.model.predict_proba(features)[0]
        pred_idx = np.argmax(proba)
        speaker = self.encoder.inverse_transform([pred_idx])[0]
        confidence = proba[pred_idx] * 100
        
        return speaker, confidence
    
    def verify(self, audio_file, claimed_speaker):
        predicted, confidence = self.predict(audio_file)
        verified = (predicted == claimed_speaker)
        return verified, confidence
    
    def save_model(self, filename="model.pkl"):
        with open(filename, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'encoder': self.encoder
            }, f)
        print(f"Model saved: {filename}")
    
    def load_model(self, filename="model.pkl"):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.encoder = data['encoder']
        print(f"Model loaded: {filename}")

def collect_samples():
    print("=== Collect Training Samples ===")
    name = input("Speaker name: ")
    num = int(input("Number of samples: "))
    
    os.makedirs(f"training_data/{name}", exist_ok=True)
    
    for i in range(num):
        input(f"Press Enter to record sample {i+1}/{num}...")
        filename = f"training_data/{name}/sample_{i+1}.wav"
        vr.record(seconds=3, filename=filename)
    
    print(f"Collected {num} samples for {name}")

def demo():
    print("=== Voice Recognition Demo ===")
    
    if vr.model is None:
        print("Training model first...")
        vr.train()
    
    print("1. Record and identify")
    print("2. Test with file")
    choice = input("Choose (1/2): ")
    
    if choice == '1':
        filename = vr.record(seconds=3, filename="test.wav")
    else:
        filename = input("Enter audio file path: ")
    
    if os.path.exists(filename):
        speaker, conf = vr.predict(filename)
        print(f"Result: {speaker} ({conf:.1f}% confidence)")
        
        verify = input("Verify identity? (y/n): ").lower()
        if verify == 'y':
            claimed = input("Enter claimed name: ")
            result, conf = vr.verify(filename, claimed)
            if result:
                print(f"✓ Identity verified ({conf:.1f}%)")
            else:
                print(f"✗ Identity rejected ({conf:.1f}%)")

def main_menu():
    global vr
    vr = VoiceRecognition()
    
    while True:
        print("\n=== Voice Biometric System ===")
        print("1. Collect training samples")
        print("2. Train model")
        print("3. Live recognition demo")
        print("4. Save model")
        print("5. Load model")
        print("6. Exit")
        
        choice = input("Select option: ")
        
        if choice == '1':
            collect_samples()
        elif choice == '2':
            vr.train()
        elif choice == '3':
            demo()
        elif choice == '4':
            vr.save_model()
        elif choice == '5':
            vr.load_model()
        elif choice == '6':
            print("Goodbye!")
            break

if __name__ == "__main__":
    main_menu()