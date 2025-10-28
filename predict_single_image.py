import os
import json
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import cv2

class MelanomaPredictor:
    def __init__(self, model_path='best_model.h5', target_size=(224, 224)):
        """
        Melanoma tahmin sınıfı
        
        Args:
            model_path: Eğitilmiş model dosyasının yolu
            target_size: Görüntü boyutu
        """
        self.target_size = target_size
        self.model = None
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Eğitilmiş modeli yükle"""
        try:
            self.model = load_model(model_path)
            print(f"Model başarıyla yüklendi: {model_path}")
        except Exception as e:
            print(f"Model yüklenirken hata: {e}")
            print("Lütfen önce modeli eğitin!")
    
    def preprocess_image(self, image_path):
        """Görüntüyü ön işle"""
        try:
            # Görüntüyü yükle
            img = Image.open(image_path)
            img = img.convert('RGB')
            
            # Boyutu ayarla
            img = img.resize(self.target_size)
            
            # Normalize et
            img_array = np.array(img) / 255.0
            
            # Batch boyutu ekle
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
        except Exception as e:
            print(f"Görüntü ön işlenirken hata: {e}")
            return None
    
    def predict(self, image_path):
        """Tek görüntü için tahmin yap"""
        if self.model is None:
            return {"error": "Model yüklenmedi!"}
        
        # Görüntüyü ön işle
        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return {"error": "Görüntü işlenemedi!"}
        
        # Tahmin yap
        prediction = self.model.predict(processed_img)[0][0]
        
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
        
        return result
    
    def predict_with_visualization(self, image_path, save_path=None):
        """Tahmin yap ve görselleştir"""
        if self.model is None:
            print("Model yüklenmedi!")
            return None
        
        # Tahmin yap
        result = self.predict(image_path)
        
        if "error" in result:
            print(result["error"])
            return result
        
        # Görüntüyü yükle ve göster
        img = Image.open(image_path)
        img = img.convert('RGB')
        
        # Grafik oluştur
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Orijinal görüntü
        ax1.imshow(img)
        ax1.set_title(f'Orijinal Görüntü\n{os.path.basename(image_path)}')
        ax1.axis('off')
        
        # Risk skoru grafiği
        risk_score = result["risk_skoru"]
        colors = ['green' if risk_score < 0.5 else 'red']
        ax2.bar(['Risk Skoru'], [risk_score], color=colors, alpha=0.7)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('Risk Skoru')
        ax2.set_title(f'Tahmin: {result["tahmin"]}\nRisk Skoru: {risk_score:.4f}')
        
        # Metin bilgileri
        info_text = f"""
Tahmin: {result["tahmin"]}
Risk Skoru: {risk_score:.4f}
Öneri: {result["öneri"]}
        """
        
        plt.figtext(0.5, 0.02, info_text, ha='center', fontsize=12, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Görselleştirme kaydedildi: {save_path}")
        
        plt.show()
        
        return result
    
    def save_prediction_json(self, image_path, output_path="prediction_result.json"):
        """Tahmin sonucunu JSON olarak kaydet"""
        result = self.predict(image_path)
        
        if "error" not in result:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"Tahmin sonucu {output_path} dosyasına kaydedildi!")
        
        return result

def main():
    """Ana fonksiyon - tek görüntü tahmin örneği"""
    print("Melanoma Skin Cancer Prediction Tool")
    print("=" * 40)
    
    # Tahmin sınıfını başlat
    predictor = MelanomaPredictor()
    
    # Örnek kullanım
    if os.path.exists('best_model.h5'):
        # Test görüntüsü yolu (örnek)
        test_image_path = input("Tahmin edilecek görüntünün yolunu girin: ").strip()
        
        if os.path.exists(test_image_path):
            print(f"\nGörüntü tahmin ediliyor: {test_image_path}")
            
            # Tahmin yap
            result = predictor.predict(test_image_path)
            print(f"\nTahmin Sonucu:")
            print(f"Risk Skoru: {result['risk_skoru']:.4f}")
            print(f"Tahmin: {result['tahmin']}")
            print(f"Öneri: {result['öneri']}")
            
            # JSON olarak kaydet
            predictor.save_prediction_json(test_image_path)
            
            # Görselleştirme ile tahmin
            visualize = input("\nGörselleştirme ile tahmin yapmak ister misiniz? (y/n): ").lower()
            if visualize == 'y':
                predictor.predict_with_visualization(test_image_path, "prediction_visualization.png")
        else:
            print("Görüntü dosyası bulunamadı!")
    else:
        print("Model dosyası (best_model.h5) bulunamadı!")
        print("Lütfen önce melanoma_classifier.py scriptini çalıştırarak modeli eğitin!")

if __name__ == "__main__":
    main()
