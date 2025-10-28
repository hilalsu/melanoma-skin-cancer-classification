import os
import json
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import joblib

class FastMelanomaPredictor:
    def __init__(self, model_path='fast_melanoma_model.pkl', target_size=(64, 64)):
        """
        Hızlı Melanoma tahmin sınıfı
        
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
            self.model = joblib.load(model_path)
            print(f"Model basariyla yuklendi: {model_path}")
        except Exception as e:
            print(f"Model yuklenirken hata: {e}")
            print("Lutfen once modeli egitin!")
    
    def preprocess_image(self, image_path):
        """Görüntüyü ön işle"""
        try:
            # Görüntüyü yükle
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # Boyutu ayarla
            img = cv2.resize(img, self.target_size)
            
            # Renk dönüşümü
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Düzleştir
            img_array = img.flatten()
            
            return img_array.reshape(1, -1)
        except Exception as e:
            print(f"Goruntu on islenirken hata: {e}")
            return None
    
    def predict(self, image_path):
        """Tek görüntü için tahmin yap"""
        if self.model is None:
            return {"error": "Model yuklenmedi!"}
        
        # Görüntüyü ön işle
        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return {"error": "Goruntu islenemedi!"}
        
        # Tahmin yap
        prediction_proba = self.model.predict_proba(processed_img)[0][1]
        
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
        
        return result
    
    def predict_with_visualization(self, image_path, save_path=None):
        """Tahmin yap ve görselleştir"""
        if self.model is None:
            print("Model yuklenmedi!")
            return None
        
        # Tahmin yap
        result = self.predict(image_path)
        
        if "error" in result:
            print(result["error"])
            return result
        
        # Görüntüyü yükle ve göster
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Grafik oluştur
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Orijinal görüntü
        ax1.imshow(img)
        ax1.set_title(f'Orijinal Goruntu\n{os.path.basename(image_path)}')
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
Oneri: {result["oneri"]}
        """
        
        plt.figtext(0.5, 0.02, info_text, ha='center', fontsize=12, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gorsellestirme kaydedildi: {save_path}")
        
        plt.show()
        
        return result
    
    def save_prediction_json(self, image_path, output_path="prediction_result.json"):
        """Tahmin sonucunu JSON olarak kaydet"""
        result = self.predict(image_path)
        
        if "error" not in result:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"Tahmin sonucu {output_path} dosyasina kaydedildi!")
        
        return result

def main():
    """Ana fonksiyon - tek görüntü tahmin örneği"""
    print("Fast Melanoma Skin Cancer Prediction Tool")
    print("=" * 45)
    
    # Tahmin sınıfını başlat
    predictor = FastMelanomaPredictor()
    
    # Örnek kullanım
    if os.path.exists('fast_melanoma_model.pkl'):
        # Test görüntüsü yolu (örnek)
        test_image_path = input("Tahmin edilecek goruntunun yolunu girin: ").strip()
        
        if os.path.exists(test_image_path):
            print(f"\nGoruntu tahmin ediliyor: {test_image_path}")
            
            # Tahmin yap
            result = predictor.predict(test_image_path)
            print(f"\nTahmin Sonucu:")
            print(f"Risk Skoru: {result['risk_skoru']:.4f}")
            print(f"Tahmin: {result['tahmin']}")
            print(f"Oneri: {result['oneri']}")
            
            # JSON olarak kaydet
            predictor.save_prediction_json(test_image_path)
            
            # Görselleştirme ile tahmin
            visualize = input("\nGorsellestirme ile tahmin yapmak ister misiniz? (y/n): ").lower()
            if visualize == 'y':
                predictor.predict_with_visualization(test_image_path, "prediction_visualization_fast.png")
        else:
            print("Goruntu dosyasi bulunamadi!")
    else:
        print("Model dosyasi (fast_melanoma_model.pkl) bulunamadi!")
        print("Lutfen once fast_melanoma_classifier.py scriptini calistirarak modeli egitin!")

if __name__ == "__main__":
    main()
