import cv2
import numpy as np
import os
import pickle
import json
import time
from datetime import datetime
from scipy.spatial.distance import cosine
from skimage.feature import hog
from skimage import exposure
import tensorflow as tf
from keras import layers, models
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
import warnings
warnings.filterwarnings('ignore')

print("Make sure you have installed all required packages:")
print("pip install opencv-python numpy tensorflow scikit-image scikit-learn matplotlib")
print("\n" + "="*40)

class AdvancedFingerprintRecognizer:
    def __init__(self):
        self.input_shape = (224, 224, 1)  # للصور الرمادية
        self.database = {}  # قاعدة البيانات لتخزين الميزات
        self.encoder = LabelEncoder()
        self.models = {}  # تخزين نماذج متعددة
        self.minutiae_data = {}  # تخزين بيانات التفاصيل
        self.history_file = "fingerprint_history.json"
        self.load_history()
    
    def load_history(self):
        """تحميل سجل العمليات السابقة"""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r') as f:
                    self.database = json.load(f)
                print(f"✓ Loaded history with {len(self.database)} records")
            except:
                self.database = {}
        else:
            self.database = {}
    
    def save_history(self):
        """حفظ سجل العمليات"""
        try:
            with open(self.history_file, 'w') as f:
                json.dump(self.database, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving history: {e}")
            return False
    
    def preprocess_image(self, image_path):
        """معالجة صورة البصمة"""
        try:
            # قراءة الصورة
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot read image: {image_path}")
            
            # تغيير الحجم
            img = cv2.resize(img, (self.input_shape[0], self.input_shape[1]))
            
            # تحسين التباين
            img = cv2.equalizeHist(img)
            
            # التصفية لإزالة الضوضاء
            img = cv2.GaussianBlur(img, (5, 5), 0)
            
            # التحديد
            _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            return img
        except Exception as e:
            print(f"Error preprocessing {image_path}: {e}")
            return None
    
    def extract_features(self, image):
        """استخراج الميزات من صورة البصمة"""
        try:
            features = {}
            
            # 1. HOG Features
            hog_features, hog_image = hog(
                image, 
                orientations=8, 
                pixels_per_cell=(16, 16),
                cells_per_block=(1, 1), 
                visualize=True
            )
            features['hog'] = hog_features
            
            # 2. Minutiae-like features (مبسط)
            sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            gradient_direction = np.arctan2(sobely, sobelx)
            
            features['gradient_magnitude'] = np.mean(gradient_magnitude)
            features['gradient_variance'] = np.var(gradient_magnitude)
            
            # 3. Texture features
            features['mean_intensity'] = np.mean(image)
            features['std_intensity'] = np.std(image)
            
            # 4. Fourier Transform features
            f_transform = np.fft.fft2(image)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
            features['fourier_mean'] = np.mean(magnitude_spectrum)
            features['fourier_std'] = np.std(magnitude_spectrum)
            
            # تحويل الميزات إلى متجه واحد
            feature_vector = []
            feature_vector.extend(features['hog'])
            feature_vector.extend([
                features['gradient_magnitude'],
                features['gradient_variance'],
                features['mean_intensity'],
                features['std_intensity'],
                features['fourier_mean'],
                features['fourier_std']
            ])
            
            return np.array(feature_vector)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def calculate_similarity(self, features1, features2):
        """حساب التشابه بين ميزتين"""
        try:
            if features1 is None or features2 is None:
                return 0.0
            
            # استخدام جيب تمام التباعد (cosine similarity)
            similarity = 1 - cosine(features1, features2)
            
            # تطبيع النتيجة بين 0 و 1
            similarity = max(0.0, min(1.0, similarity))
            
            return similarity
            
        except:
            return 0.0
    
    def build_ml_model(self):
        """بناء نموذج تعلم الآلة"""
        try:
            # نموذج CNN بسيط
            model = models.Sequential([
                layers.Input(shape=self.input_shape),
                layers.Conv2D(32, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.Flatten(),
                layers.Dense(64, activation='relu'),
                layers.Dense(1, activation='sigmoid')
            ])
            
            model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            self.models['cnn'] = model
            print("✓ CNN model built successfully")
            
            # نموذج SVM للتصنيف
            self.models['svm'] = SVC(kernel='linear', probability=True)
            print("✓ SVM model initialized")
            
            # نموذج KNN للتصنيف
            self.models['knn'] = KNeighborsClassifier(n_neighbors=3)
            print("✓ KNN model initialized")
            
            return True
            
        except Exception as e:
            print(f"Error building ML model: {e}")
            return False
    
    def register_fingerprint(self, image_path, person_id, person_name=""):
        """تسجيل بصمة جديدة"""
        try:
            # معالجة الصورة
            processed_img = self.preprocess_image(image_path)
            if processed_img is None:
                return False
            
            # استخراج الميزات
            features = self.extract_features(processed_img)
            if features is None:
                return False
            
            # حفظ في قاعدة البيانات
            record_id = f"{person_id}_{int(time.time())}"
            
            self.database[record_id] = {
                'person_id': person_id,
                'person_name': person_name,
                'features': features.tolist(),
                'image_path': image_path,
                'registration_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'sample_count': 1
            }
            
            # حفظ السجل
            self.save_history()
            
            print(f"✓ Fingerprint registered for {person_name if person_name else person_id}")
            print(f"  Record ID: {record_id}")
            print(f"  Features extracted: {len(features)} dimensions")
            
            return record_id
            
        except Exception as e:
            print(f"Error registering fingerprint: {e}")
            return None
    
    def verify_fingerprint(self, test_image_path, person_id, threshold=0.85):
        """التحقق من بصمة مقابل شخص معين"""
        try:
            # معالجة صورة الاختبار
            test_img = self.preprocess_image(test_image_path)
            if test_img is None:
                return False, 0.0
            
            # استخراج الميزات
            test_features = self.extract_features(test_img)
            if test_features is None:
                return False, 0.0
            
            # البحث عن جميع عينات الشخص
            person_samples = []
            for record_id, record in self.database.items():
                if record['person_id'] == person_id:
                    person_samples.append(record)
            
            if not person_samples:
                print(f"No registered fingerprints found for person {person_id}")
                return False, 0.0
            
            # حساب التشابه مع كل عينة
            max_similarity = 0.0
            best_match = None
            
            for sample in person_samples:
                sample_features = np.array(sample['features'])
                similarity = self.calculate_similarity(test_features, sample_features)
                
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = sample
            
            # اتخاذ القرار
            is_match = max_similarity >= threshold
            
            print(f"Verification for person {person_id}:")
            print(f"  Max similarity: {max_similarity:.4f}")
            print(f"  Threshold: {threshold}")
            print(f"  Result: {'MATCH' if is_match else 'NO MATCH'}")
            
            return is_match, max_similarity
            
        except Exception as e:
            print(f"Error verifying fingerprint: {e}")
            return False, 0.0
    
    def identify_fingerprint(self, test_image_path, threshold=0.8):
        """تحديد هوية الشخص من بصمة"""
        try:
            # معالجة صورة الاختبار
            test_img = self.preprocess_image(test_image_path)
            if test_img is None:
                return None, 0.0
            
            # استخراج الميزات
            test_features = self.extract_features(test_img)
            if test_features is None:
                return None, 0.0
            
            # البحث في قاعدة البيانات
            best_match_id = None
            best_match_name = "Unknown"
            max_similarity = 0.0
            
            for record_id, record in self.database.items():
                sample_features = np.array(record['features'])
                similarity = self.calculate_similarity(test_features, sample_features)
                
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match_id = record['person_id']
                    best_match_name = record['person_name']
            
            # اتخاذ القرار
            if max_similarity >= threshold:
                result = best_match_id
                print(f"✓ Identification successful!")
                print(f"  Person: {best_match_name} (ID: {best_match_id})")
                print(f"  Confidence: {max_similarity:.4f}")
            else:
                result = None
                print(f"✗ No match found")
                print(f"  Best similarity: {max_similarity:.4f} (below threshold {threshold})")
            
            return result, max_similarity
            
        except Exception as e:
            print(f"Error identifying fingerprint: {e}")
            return None, 0.0
    
    def add_sample(self, image_path, person_id):
        """إضافة عينة إضافية لشخص مسجل"""
        try:
            # التحقق من وجود الشخص
            person_exists = False
            for record in self.database.values():
                if record['person_id'] == person_id:
                    person_exists = True
                    person_name = record['person_name']
                    break
            
            if not person_exists:
                print(f"Person {person_id} not found in database")
                return False
            
            # تسجيل العينة الجديدة
            record_id = self.register_fingerprint(image_path, person_id, person_name)
            
            if record_id:
                # تحديث عدد العينات
                for rid, record in self.database.items():
                    if record['person_id'] == person_id:
                        record['sample_count'] += 1
                
                self.save_history()
                print(f"✓ Additional sample added for {person_name}")
                return True
            
            return False
            
        except Exception as e:
            print(f"Error adding sample: {e}")
            return False
    
    def get_statistics(self):
        """الحصول على إحصائيات قاعدة البيانات"""
        stats = {
            'total_records': len(self.database),
            'unique_persons': len(set(record['person_id'] for record in self.database.values())),
            'persons': {}
        }
        
        # جمع إحصائيات لكل شخص
        for record in self.database.values():
            person_id = record['person_id']
            if person_id not in stats['persons']:
                stats['persons'][person_id] = {
                    'name': record['person_name'],
                    'samples': 0,
                    'first_registered': record['registration_date']
                }
            stats['persons'][person_id]['samples'] += 1
        
        return stats
    
    def visualize_features(self, image_path):
        """تصور ميزات البصمة"""
        try:
            img = self.preprocess_image(image_path)
            if img is None:
                return None
            
            features = self.extract_features(img)
            
            # إنشاء صورة عرض
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            
            # الصورة الأصلية
            axes[0, 0].imshow(img, cmap='gray')
            axes[0, 0].set_title('Processed Image')
            axes[0, 0].axis('off')
            
            # HOG features
            hog_features, hog_image = hog(
                img, 
                orientations=8, 
                pixels_per_cell=(16, 16),
                cells_per_block=(1, 1), 
                visualize=True
            )
            axes[0, 1].imshow(hog_image, cmap='gray')
            axes[0, 1].set_title('HOG Features')
            axes[0, 1].axis('off')
            
            # Gradient magnitude
            sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            axes[0, 2].imshow(gradient_magnitude, cmap='hot')
            axes[0, 2].set_title('Gradient Magnitude')
            axes[0, 2].axis('off')
            
            # Fourier transform
            f_transform = np.fft.fft2(img)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
            axes[1, 0].imshow(magnitude_spectrum, cmap='hot')
            axes[1, 0].set_title('Fourier Spectrum')
            axes[1, 0].axis('off')
            
            # Feature distribution
            if features is not None:
                axes[1, 1].hist(features, bins=50, alpha=0.7, color='blue')
                axes[1, 1].set_title('Feature Distribution')
                axes[1, 1].set_xlabel('Feature Value')
                axes[1, 1].set_ylabel('Frequency')
            
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"Error visualizing features: {e}")
            return None
    
    def run_demo(self):
        """تشغيل عرض توضيحي للنظام"""
        print("\n" + "="*40)
        print("Fingerprint Recognition System Demo")
        print("="*40)
        
        # إنشاء صور تجريبية
        self.create_sample_images()
        
        # تنظيف قاعدة البيانات القديمة
        self.database = {}
        
        # تسجيل شخصين
        print("\n1. Registering fingerprints...")
        
        # تسجيل الشخص الأول
        record1 = self.register_fingerprint(
            "sample_fp1.jpg", 
            "P001", 
            "John Doe"
        )
        
        # تسجيل الشخص الثاني
        record2 = self.register_fingerprint(
            "sample_fp2.jpg", 
            "P002", 
            "Jane Smith"
        )
        
        # إضافة عينة إضافية للشخص الأول
        print("\n2. Adding additional sample for John Doe...")
        self.add_sample("sample_fp1_v2.jpg", "P001")
        
        # التحقق من بصمة
        print("\n3. Verifying fingerprint...")
        is_match, confidence = self.verify_fingerprint(
            "sample_fp1.jpg", 
            "P001", 
            threshold=0.8
        )
        
        # تحديد هوية
        print("\n4. Identifying fingerprint...")
        person_id, confidence = self.identify_fingerprint(
            "sample_fp1.jpg", 
            threshold=0.75
        )
        
        # عرض الإحصائيات
        print("\n5. Database Statistics:")
        stats = self.get_statistics()
        print(f"   Total records: {stats['total_records']}")
        print(f"   Unique persons: {stats['unique_persons']}")
        for person_id, person_info in stats['persons'].items():
            print(f"   - {person_info['name']}: {person_info['samples']} samples")
        
        print("\n✓ Demo completed successfully!")
    
    def create_sample_images(self):
        """إنشاء صور بصمات تجريبية للعرض"""
        try:
            # صورة تجريبية 1
            img1 = np.random.rand(224, 224) * 255
            img1 = img1.astype(np.uint8)
            
            # إضافة بعض الأنماط
            for i in range(50, 150, 10):
                cv2.line(img1, (i, 50), (i+50, 150), 255, 2)
            
            cv2.imwrite("sample_fp1.jpg", img1)
            print("Created sample image: sample_fp1.jpg")
            
            # صورة تجريبية 2 (مختلفة)
            img2 = np.random.rand(224, 224) * 255
            img2 = img2.astype(np.uint8)
            
            # إضافة أنماط دائرية
            for i in range(70, 180, 20):
                cv2.circle(img2, (112, 112), i, 200, 3)
            
            cv2.imwrite("sample_fp2.jpg", img2)
            print("Created sample image: sample_fp2.jpg")
            
            # نسخة مختلفة من الصورة الأولى
            img3 = img1.copy()
            img3 = cv2.rotate(img3, cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite("sample_fp1_v2.jpg", img3)
            print("Created sample image: sample_fp1_v2.jpg")
            
        except Exception as e:
            print(f"Error creating sample images: {e}")

def run_tests():
    """تشغيل اختبارات النظام"""
    print("\n" + "="*40)
    print("Running Tests")
    print("="*40)
    
    recognizer = AdvancedFingerprintRecognizer()
    
    # اختبار 1: استخراج الميزات
    print("\nTest 1: Feature Extraction")
    try:
        # إنشاء صورة اختبار
        test_img = np.random.rand(224, 224) * 255
        test_img = test_img.astype(np.uint8)
        cv2.imwrite("test_fingerprint.jpg", test_img)
        
        features = recognizer.extract_features(test_img)
        if features is not None:
            print(f"✓ Feature extraction successful")
            print(f"  Feature vector length: {len(features)}")
        else:
            print("✗ Feature extraction failed")
    except Exception as e:
        print(f"✗ Feature extraction failed: {e}")
    
    # اختبار 2: حساب التشابه
    print("\nTest 2: Similarity Calculation")
    try:
        # إنشاء متجهين عشوائيين
        vec1 = np.random.rand(100)
        vec2 = vec1 + np.random.rand(100) * 0.1  # مشابه ولكن مع بعض الاختلاف
        
        similarity = recognizer.calculate_similarity(vec1, vec2)
        print(f"✓ Similarity calculation successful")
        print(f"  Similarity score: {similarity:.4f}")
        
        # اختبار التشابه التام
        similarity_identical = recognizer.calculate_similarity(vec1, vec1)
        print(f"  Similarity for identical vectors: {similarity_identical:.4f}")
    except Exception as e:
        print(f"✗ Similarity calculation failed: {e}")
    
    # اختبار 3: بناء النموذج
    print("\nTest 3: Model Building")
    try:
        success = recognizer.build_ml_model()
        if success:
            print("✓ Model building successful")
            print(f"  Number of models: {len(recognizer.models)}")
        else:
            print("✗ Model building failed")
    except Exception as e:
        print(f"✗ Model building failed: {e}")

# تشغيل الاختبارات والعرض التوضيحي
if __name__ == "__main__":
    run_tests()
    
    # تشغيل العرض التوضيحي
    recognizer = AdvancedFingerprintRecognizer()
    recognizer.run_demo()
    
    print("\n=== How to Use in VS Code ===")
    print("1. Create a new Python file in VS Code")
    print("2. Copy this entire code into the file")
    print("3. Save as 'fingerprint_system.py'")
    print("4. Install required packages (see above)")
    print("5. Run with: python fingerprint_system.py")
    print("6. Replace sample images with real fingerprint images")
    print("\nFor real usage, replace image paths with your actual fingerprint images!")
