import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import cv2
from PIL import Image
import json
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)

class FastMelanomaClassifier:
    def __init__(self, data_path, target_size=(64, 64)):  # Daha küçük boyut
        self.data_path = data_path
        self.target_size = target_size
        self.model = None
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=50)  # Daha az PCA bileşeni
        
    def organize_data_fast(self, max_samples_per_class=500):  # Sınırlı veri
        """Hızlı veri düzenleme - sınırlı örneklerle"""
        print("Hizli veri duzenleme basliyor...")
        
        # Hedef klasörleri oluştur
        target_dirs = [
            'data/train/melanoma', 'data/train/benign',
            'data/val/melanoma', 'data/val/benign',
            'data/test/melanoma', 'data/test/benign'
        ]
        
        for dir_path in target_dirs:
            os.makedirs(dir_path, exist_ok=True)
        
        # Sınırlı sayıda dosya al
        train_malignant = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'malignant'))[:max_samples_per_class]
        train_benign = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'benign'))[:max_samples_per_class]
        test_malignant = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'malignant'))[:max_samples_per_class//2]
        test_benign = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'benign'))[:max_samples_per_class//2]
        
        # Train verilerini train/val olarak böl (%80/%20)
        train_malignant_train, train_malignant_val = train_test_split(
            train_malignant, test_size=0.2, random_state=42
        )
        train_benign_train, train_benign_val = train_test_split(
            train_benign, test_size=0.2, random_state=42
        )
        
        # Dosyaları kopyala
        def copy_files(file_list, source_dir, target_dir):
            for file in file_list:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    source_path = os.path.join(source_dir, file)
                    target_path = os.path.join(target_dir, file)
                    shutil.copy2(source_path, target_path)
        
        # Train dosyalarını kopyala
        copy_files(train_malignant_train, 
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'malignant'),
                  'data/train/melanoma')
        copy_files(train_benign_train,
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'benign'),
                  'data/train/benign')
        
        # Validation dosyalarını kopyala
        copy_files(train_malignant_val,
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'malignant'),
                  'data/val/melanoma')
        copy_files(train_benign_val,
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'benign'),
                  'data/val/benign')
        
        # Test dosyalarını kopyala
        copy_files(test_malignant,
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'malignant'),
                  'data/test/melanoma')
        copy_files(test_benign,
                  os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'benign'),
                  'data/test/benign')
        
        print("Hizli veri duzenleme tamamlandi!")
        self.print_data_distribution()
    
    def print_data_distribution(self):
        """Veri dağılımını yazdır"""
        print("\nVeri Dagitimi:")
        for split in ['train', 'val', 'test']:
            melanoma_count = len(os.listdir(f'data/{split}/melanoma'))
            benign_count = len(os.listdir(f'data/{split}/benign'))
            total = melanoma_count + benign_count
            print(f"{split.capitalize()}: {total} goruntu ({melanoma_count} melanoma, {benign_count} benign)")
    
    def load_and_preprocess_images_fast(self, data_dir):
        """Hızlı görüntü yükleme ve ön işleme"""
        images = []
        labels = []
        
        # Melanoma klasörü
        melanoma_dir = os.path.join(data_dir, 'melanoma')
        if os.path.exists(melanoma_dir):
            for filename in os.listdir(melanoma_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(melanoma_dir, filename)
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, self.target_size)  # Küçük boyut
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = img.flatten()  # Düzleştir
                        images.append(img)
                        labels.append(1)  # Melanoma = 1
        
        # Benign klasörü
        benign_dir = os.path.join(data_dir, 'benign')
        if os.path.exists(benign_dir):
            for filename in os.listdir(benign_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(benign_dir, filename)
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.resize(img, self.target_size)  # Küçük boyut
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = img.flatten()  # Düzleştir
                        images.append(img)
                        labels.append(0)  # Benign = 0
        
        return np.array(images), np.array(labels)
    
    def create_fast_model(self):
        """Hızlı SVM modeli oluştur"""
        print("Hizli SVM modeli olusturuluyor...")
        
        # Pipeline oluştur
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=50)),  # Daha az bileşen
            ('classifier', SVC(
                kernel='rbf',
                probability=True,
                random_state=42,
                C=1.0,
                gamma='scale'
            ))
        ])
        
        print("Hizli model olusturuldu!")
    
    def train_fast_model(self):
        """Hızlı model eğitimi"""
        print("Hizli model egitimi basliyor...")
        
        # Train verilerini yükle
        X_train, y_train = self.load_and_preprocess_images_fast('data/train')
        print(f"Train verisi yuklendi: {X_train.shape[0]} goruntu")
        
        # Modeli eğit
        self.model.fit(X_train, y_train)
        
        print("Hizli model egitimi tamamlandi!")
        
        # Validation accuracy hesapla
        X_val, y_val = self.load_and_preprocess_images_fast('data/val')
        val_score = self.model.score(X_val, y_val)
        print(f"Validation Accuracy: {val_score:.4f}")
    
    def evaluate_fast_model(self):
        """Hızlı model değerlendirmesi"""
        print("Hizli model degerlendirmesi yapiliyor...")
        
        # Test verilerini yükle
        X_test, y_test = self.load_and_preprocess_images_fast('data/test')
        
        # Tahminler
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]  # Melanoma olasılığı
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Benign', 'Melanoma'],
                   yticklabels=['Benign', 'Melanoma'])
        plt.title('Confusion Matrix - Fast Model')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix_fast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Classification Report
        report = classification_report(y_test, y_pred,
                                     target_names=['Benign', 'Melanoma'])
        print("\nClassification Report:")
        print(report)
        
        # ROC-AUC
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Fast Model')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.savefig('roc_curve_fast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'confusion_matrix': cm,
            'classification_report': report,
            'roc_auc': roc_auc,
            'predictions': y_pred_proba,
            'labels': y_test
        }
    
    def predict_single_image_fast(self, image_path):
        """Hızlı tek görüntü tahmini"""
        print(f"Hizli goruntu tahmin ediliyor: {image_path}")
        
        # Görüntüyü yükle ve ön işle
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Goruntu yuklenemedi!"}
        
        img = cv2.resize(img, self.target_size)  # Küçük boyut
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = img.flatten().reshape(1, -1)
        
        # Tahmin yap
        prediction_proba = self.model.predict_proba(img_array)[0][1]  # Melanoma olasılığı
        
        # Risk skoru ve tahmin
        risk_score = float(prediction_proba)
        
        if prediction_proba > 0.5:
            prediction_text = "Yuksek risk"
            recommendation = "Dermatoloji uzmanina basvurmaniz onerilir"
        else:
            prediction_text = "Dusuk risk"
            recommendation = "Duzenli kontrol onerilir"
        
        result = {
            "risk_skoru": risk_score,
            "tahmin": prediction_text,
            "oneri": recommendation
        }
        
        print(f"Tahmin sonucu: {result}")
        return result
    
    def save_fast_model(self, filename='fast_melanoma_model.pkl'):
        """Hızlı modeli kaydet"""
        import joblib
        joblib.dump(self.model, filename)
        print(f"Hizli model {filename} dosyasina kaydedildi!")

def main():
    """Ana fonksiyon - Hızlı versiyon"""
    print("Fast Melanoma Skin Cancer Classification Model")
    print("=" * 50)
    
    # Sınıfı başlat - küçük boyut ve sınırlı veri
    classifier = FastMelanomaClassifier('dataset', target_size=(64, 64))
    
    # Hızlı veri düzenleme - sadece 500 örnek per class
    classifier.organize_data_fast(max_samples_per_class=500)
    
    # Hızlı model oluştur
    classifier.create_fast_model()
    
    # Hızlı model eğitimi
    classifier.train_fast_model()
    
    # Hızlı model değerlendirmesi
    evaluation_results = classifier.evaluate_fast_model()
    
    # Modeli kaydet
    classifier.save_fast_model()
    
    print("\nHizli model egitimi ve degerlendirmesi tamamlandi!")
    print("Sonuclar:")
    print(f"- Model: fast_melanoma_model.pkl")
    print(f"- Confusion Matrix: confusion_matrix_fast.png")
    print(f"- ROC Curve: roc_curve_fast.png")
    print(f"- ROC-AUC Score: {evaluation_results['roc_auc']:.4f}")

if __name__ == "__main__":
    main()
