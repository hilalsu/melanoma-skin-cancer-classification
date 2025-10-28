import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical
import json
from PIL import Image
import cv2
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class MelanomaClassifier:
    def __init__(self, data_path, target_size=(224, 224)):
        self.data_path = data_path
        self.target_size = target_size
        self.model = None
        self.history = None
        
    def organize_data(self):
        """Veri klasörlerini düzenle ve train/val/test split uygula"""
        print("Veri klasörlerini düzenleniyor...")
        
        # Hedef klasörleri oluştur
        target_dirs = [
            'data/train/melanoma', 'data/train/benign',
            'data/val/melanoma', 'data/val/benign',
            'data/test/melanoma', 'data/test/benign'
        ]
        
        for dir_path in target_dirs:
            os.makedirs(dir_path, exist_ok=True)
        
        # Mevcut veri klasörlerinden dosyaları al
        train_malignant = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'malignant'))
        train_benign = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'train', 'benign'))
        test_malignant = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'malignant'))
        test_benign = os.listdir(os.path.join(self.data_path, 'melanoma_cancer_dataset', 'test', 'benign'))
        
        # Train verilerini train/val olarak böl (%70/%15)
        train_malignant_train, train_malignant_val = train_test_split(
            train_malignant, test_size=0.15, random_state=42
        )
        train_benign_train, train_benign_val = train_test_split(
            train_benign, test_size=0.15, random_state=42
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
        
        print("Veri düzenleme tamamlandı!")
        self.print_data_distribution()
    
    def print_data_distribution(self):
        """Veri dağılımını yazdır"""
        print("\nVeri Dağılımı:")
        for split in ['train', 'val', 'test']:
            melanoma_count = len(os.listdir(f'data/{split}/melanoma'))
            benign_count = len(os.listdir(f'data/{split}/benign'))
            total = melanoma_count + benign_count
            print(f"{split.capitalize()}: {total} görüntü ({melanoma_count} melanoma, {benign_count} benign)")
    
    def create_data_generators(self):
        """Veri arttırma ile ImageDataGenerator'ları oluştur"""
        print("Veri arttırma ile ImageDataGenerator'lar oluşturuluyor...")
        
        # Veri arttırma parametreleri
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Train generator
        self.train_generator = train_datagen.flow_from_directory(
            'data/train',
            target_size=self.target_size,
            batch_size=16,
            class_mode='binary',
            shuffle=True
        )
        
        # Validation generator
        self.val_generator = val_test_datagen.flow_from_directory(
            'data/val',
            target_size=self.target_size,
            batch_size=16,
            class_mode='binary',
            shuffle=False
        )
        
        # Test generator
        self.test_generator = val_test_datagen.flow_from_directory(
            'data/test',
            target_size=self.target_size,
            batch_size=16,
            class_mode='binary',
            shuffle=False
        )
        
        print(f"Train: {self.train_generator.samples} görüntü")
        print(f"Validation: {self.val_generator.samples} görüntü")
        print(f"Test: {self.test_generator.samples} görüntü")
    
    def create_model(self):
        """EfficientNetB0 tabanlı model oluştur"""
        print("EfficientNetB0 tabanlı model oluşturuluyor...")
        
        # Base model
        base_model = EfficientNetB0(
            include_top=False,
            input_shape=(224, 224, 3),
            weights='imagenet'
        )
        
        # Base model'i dondur
        base_model.trainable = False
        
        # Model mimarisi
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        predictions = Dense(1, activation='sigmoid')(x)
        
        # Model oluştur
        self.model = Model(inputs=base_model.input, outputs=predictions)
        
        # Model'i compile et
        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'AUC']
        )
        
        print("Model oluşturuldu ve compile edildi!")
        self.model.summary()
    
    def train_model(self, epochs=10):
        """Modeli eğit"""
        print("Model eğitimi başlıyor...")
        
        # Callback'ler
        checkpoint = ModelCheckpoint(
            'best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=3,
            restore_best_weights=True,
            verbose=1
        )
        
        # Model eğitimi
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=[checkpoint, early_stopping],
            verbose=1
        )
        
        print("Model eğitimi tamamlandı!")
    
    def plot_training_history(self):
        """Eğitim grafiklerini çiz ve kaydet"""
        print("Eğitim grafikleri çiziliyor...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy grafiği
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss grafiği
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Eğitim grafikleri kaydedildi!")
    
    def evaluate_model(self):
        """Test verisi üzerinde modeli değerlendir"""
        print("Model değerlendirmesi yapılıyor...")
        
        # Test verisi üzerinde tahmin
        test_predictions = self.model.predict(self.test_generator)
        test_labels = self.test_generator.classes
        
        # Binary tahminler
        binary_predictions = (test_predictions > 0.5).astype(int).flatten()
        
        # Confusion Matrix
        cm = confusion_matrix(test_labels, binary_predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Benign', 'Melanoma'],
                   yticklabels=['Benign', 'Melanoma'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Classification Report
        report = classification_report(test_labels, binary_predictions,
                                     target_names=['Benign', 'Melanoma'])
        print("\nClassification Report:")
        print(report)
        
        # ROC-AUC
        roc_auc = roc_auc_score(test_labels, test_predictions)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(test_labels, test_predictions)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'confusion_matrix': cm,
            'classification_report': report,
            'roc_auc': roc_auc,
            'predictions': test_predictions,
            'labels': test_labels
        }
    
    def predict_single_image(self, image_path):
        """Tek görüntü için tahmin yap"""
        print(f"Görüntü tahmin ediliyor: {image_path}")
        
        # Görüntüyü yükle ve ön işle
        img = Image.open(image_path)
        img = img.convert('RGB')
        img = img.resize(self.target_size)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Tahmin yap
        prediction = self.model.predict(img_array)[0][0]
        
        # Risk skoru ve tahmin
        risk_score = float(prediction)
        
        if prediction > 0.5:
            prediction_text = "Yüksek risk"
            recommendation = "Dermatoloji uzmanına başvurmanız önerilir"
        else:
            prediction_text = "Düşük risk"
            recommendation = "Düzenli kontrol önerilir"
        
        result = {
            "risk_skoru": risk_score,
            "tahmin": prediction_text,
            "öneri": recommendation
        }
        
        print(f"Tahmin sonucu: {result}")
        return result
    
    def save_prediction_json(self, image_path, output_path="prediction_result.json"):
        """Tahmin sonucunu JSON olarak kaydet"""
        result = self.predict_single_image(image_path)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"Tahmin sonucu {output_path} dosyasına kaydedildi!")
        return result

def main():
    """Ana fonksiyon"""
    print("Melanoma Skin Cancer Classification Model")
    print("=" * 50)
    
    # Sınıfı başlat
    classifier = MelanomaClassifier('dataset')
    
    # Veri düzenleme
    classifier.organize_data()
    
    # Veri generator'ları oluştur
    classifier.create_data_generators()
    
    # Model oluştur
    classifier.create_model()
    
    # Modeli eğit
    classifier.train_model(epochs=10)
    
    # Eğitim grafiklerini çiz
    classifier.plot_training_history()
    
    # Modeli değerlendir
    evaluation_results = classifier.evaluate_model()
    
    print("\nModel eğitimi ve değerlendirmesi tamamlandı!")
    print("Sonuçlar:")
    print(f"- En iyi model: best_model.h5")
    print(f"- Eğitim grafikleri: training_history.png")
    print(f"- Confusion Matrix: confusion_matrix.png")
    print(f"- ROC Curve: roc_curve.png")
    print(f"- ROC-AUC Score: {evaluation_results['roc_auc']:.4f}")

if __name__ == "__main__":
    main()
