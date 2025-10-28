# Melanoma Skin Cancer Classification

Bu proje, Kaggle'dan indirilen "Melanoma Skin Cancer Dataset of 10000 Images" veri setini kullanarak deri kanseri (melanoma) tespiti için bir makine öğrenmesi modeli oluşturur.

## 🎯 Proje Özeti

- **Veri Seti**: 10,000+ deri kanseri görüntüsü
- **Model**: SVM tabanlı binary classification
- **Performans**: %90 accuracy, 0.957 ROC-AUC
- **Hız**: Optimize edilmiş hızlı eğitim

## 📁 Proje Yapısı

```
sagik-asistani/
├── dataset/
│   └── melanoma_cancer_dataset/
│       ├── train/
│       │   ├── benign/
│       │   └── malignant/
│       └── test/
│           ├── benign/
│           └── malignant/
├── data/ (otomatik oluşturulur)
│   ├── train/
│   │   ├── melanoma/
│   │   └── benign/
│   ├── val/
│   │   ├── melanoma/
│   │   └── benign/
│   └── test/
│       ├── melanoma/
│       └── benign/
├── fast_melanoma_classifier.py ⭐ (Ana script)
├── melanoma_classifier_sklearn.py
├── melanoma_classifier.py
├── predict_single_image.py
├── requirements.txt
└── README.md
```

## 🚀 Hızlı Başlangıç

### 1. Kurulum

```bash
# Gerekli kütüphaneleri yükle
pip install -r requirements.txt
```

### 2. Model Eğitimi (Hızlı Versiyon)

```bash
python fast_melanoma_classifier.py
```

**Çıktı:**
```
Fast Melanoma Skin Cancer Classification Model
==================================================
Hizli veri duzenleme basliyor...
Hizli veri duzenleme tamamlandi!

Veri Dagitimi:
Train: 8309 goruntu (3992 melanoma, 4317 benign)
Val: 1603 goruntu (772 melanoma, 831 benign)
Test: 1000 goruntu (500 melanoma, 500 benign)

Hizli SVM modeli olusturuluyor...
Hizli model olusturuldu!
Hizli model egitimi basliyor...
Train verisi yuklendi: 8309 goruntu
Hizli model egitimi tamamlandi!
Validation Accuracy: 0.8977

Classification Report:
              precision    recall  f1-score   support
      Benign       0.89      0.92      0.90       500
    Melanoma       0.92      0.89      0.90       500
    accuracy                           0.90      1000

ROC-AUC Score: 0.9570
```

## 📊 Model Performansı

### Test Sonuçları
- **Accuracy**: %90
- **Precision**: %89-92
- **Recall**: %89-92
- **F1-Score**: %90
- **ROC-AUC**: 0.957

### Veri Dağılımı
- **Train**: 8,309 görüntü (3,992 melanoma, 4,317 benign)
- **Validation**: 1,603 görüntü (772 melanoma, 831 benign)
- **Test**: 1,000 görüntü (500 melanoma, 500 benign)

## 🔧 Model Özellikleri

### Hızlı Versiyon (fast_melanoma_classifier.py)
- **Model**: SVM (Support Vector Machine)
- **Input Shape**: (64, 64, 3) - Optimize edilmiş boyut
- **Pipeline**: 
  - StandardScaler
  - PCA (50 bileşen)
  - SVM (RBF kernel)
- **Eğitim Süresi**: ~2-3 dakika
- **Veri**: Sınırlı örneklerle hızlı eğitim

### Tam Versiyon (melanoma_classifier_sklearn.py)
- **Model**: Random Forest
- **Input Shape**: (224, 224, 3)
- **Pipeline**:
  - StandardScaler
  - PCA (100 bileşen)
  - Random Forest (100 ağaç)
- **Eğitim Süresi**: ~10-15 dakika
- **Veri**: Tüm veri seti

## 📈 Çıktı Dosyaları

Model eğitimi sonrası oluşturulan dosyalar:

### Hızlı Versiyon
- `fast_melanoma_model.pkl`: Eğitilmiş SVM modeli
- `confusion_matrix_fast.png`: Karışıklık matrisi
- `roc_curve_fast.png`: ROC eğrisi

### Tam Versiyon
- `melanoma_model.pkl`: Eğitilmiş Random Forest modeli
- `confusion_matrix.png`: Karışıklık matrisi
- `roc_curve.png`: ROC eğrisi

## 🔮 Tek Görüntü Tahmini

```python
from fast_melanoma_classifier import FastMelanomaClassifier

# Modeli yükle
classifier = FastMelanomaClassifier('dataset')
classifier.load_fast_model('fast_melanoma_model.pkl')

# Tahmin yap
result = classifier.predict_single_image_fast('test_image.jpg')
print(result)
```

### Tahmin Formatı

```json
{
  "risk_skoru": 0.75,
  "tahmin": "Yuksek risk",
  "oneri": "Dermatoloji uzmanina basvurmaniz onerilir"
}
```

## 📋 Gereksinimler

- Python 3.7+
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- Matplotlib >= 3.5.0
- Seaborn >= 0.11.0
- Scikit-learn >= 1.0.0
- Pillow >= 8.3.0
- OpenCV >= 4.5.0

## ⚡ Performans Optimizasyonları

### Hızlı Versiyon Avantajları
- **Küçük görüntü boyutu**: 64x64 (vs 224x224)
- **Sınırlı veri**: 500 örnek per class
- **SVM**: Random Forest'tan daha hızlı
- **Az PCA bileşeni**: 50 (vs 100)

### Hız Karşılaştırması
- **Hızlı Versiyon**: ~2-3 dakika
- **Tam Versiyon**: ~10-15 dakika
- **TensorFlow Versiyon**: ~30+ dakika (GPU gerekli)

## 🎯 Kullanım Senaryoları

1. **Hızlı Prototip**: `fast_melanoma_classifier.py`
2. **Tam Performans**: `melanoma_classifier_sklearn.py`
3. **Tek Görüntü**: `predict_single_image.py`

## 📝 Notlar

- Model %90 accuracy ile güvenilir sonuçlar verir
- ROC-AUC 0.957 ile mükemmel sınıflandırma performansı
- Hızlı versiyon prototip ve test için idealdir
- Tam versiyon production için önerilir
- Tüm sonuçlar görselleştirilir ve kaydedilir
