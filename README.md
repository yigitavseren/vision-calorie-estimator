# Tabak Hesabı — Görüntü İşleme ve Derin Öğrenme Tabanlı Akıllı Yemek & Kalori Tahmini

Bu proje; 2 boyutlu tekil yemek ve **4 bölmeli yemekhane tabldot** fotoğraflarından klasik bilgisayarlı görü teknikleri ile derin öğrenme modellerini birleştirerek yemek tanıma, piksel-santimetre kalibrasyonu, segmentasyon ve fiziksel hacim-özkütle tabanlı kalori/makro besin tahmini yapan tam kapsamlı bir web uygulamasıdır.

**GitHub Deposu:** https://github.com/yigitavseren/vision-calorie-estimator

---

## Temel Özellikler

- **Tekil Tabak ve 4 Bölmeli Tabldot Analizi:** Yemekhane tepsilerindeki 4 bölmeyi yatay/dikey minimum-enerji ayraç çizgileri (`split_x`, `split_y`) ile izole ederek her bölmeyi diğerlerinden sızıntı olmadan ayrı ayrı sınıflandırır ve kalorisini hesaplar.
- **Klasik Görüntü İşleme + Derin Öğrenme Hibrit Hattı:**
  - **Ön İşleme (`src/pipeline/preprocessing.py`):** En-boy koruyarak ölçekleme, kenar koruyucu `Bilateral Filter`, CIE `LAB` L-kanalına `CLAHE` aydınlatma normalizasyonu, `HSV` dönüşümü ve `Laplacian` keskinlik analizi.
  - **Tabak / Tepsi Kalibrasyonu (`src/pipeline/plate_calibration.py`):** Adaptif `Canny`, `Hough Circle Transform`, perspektif açılar için `cv2.fitEllipse`, yemekhane tepsisi için `cv2.minAreaRect` ve yakın çekim taşmaları için `food_enclosing_ellipse` ölçekleme koruması.
  - **Hibrit Segmentasyon (`src/pipeline/segmentation.py`):** `LAB ΔE`, `HSV` doygunluk, `Sobel` doku gradyanı, `Otsu` eşikleme, `GrabCut`, morfolojik açma/kapama, `Connected Components`, `LAB + Uzamsal K-Means` ve `YOLO11n-seg`.
  - **Sınıflandırma (`src/pipeline/classifier.py`, `src/pipeline/tabldot_detector.py`):** Çok-kipli `SigLIP-2` + Türk menü görselleriyle eğitilmiş görsel prototip adaptörü (`models/siglip2_menu_adapter.pt`) + 40 sınıflı özel eğitilmiş `YOLO11s` tabldot modeli (`models/tabldot_yolo.pt`).
  - **Fiziksel Kalori ve Makro Tahmini (`src/pipeline/calorie_estimator.py`):**
    $$V_{\text{cm}^3} = A_{\text{cm}^2} \times h_{\text{cm}} \times k_{\text{shape}}, \quad m_{\text{g}} = V_{\text{cm}^3} \times \rho_{\text{g/cm}^3}, \quad \text{Kalori} = \frac{m_{\text{g}}}{100} \times \text{kcal}_{100\text{g}}$$
- **Modern Web Platformu (`app.py`, `src/storage.py`, `templates/index.html`, `static/styles.css`):**
  - **Rol Tabanlı Kullanıcı / Admin Girişi:** SQLite tabanlı kalıcı oturum yönetimi.
  - **Kalori Hesapla:** Sürükle-bırak yükleme, canlı kamera çekimi, 4 analiz ayarı, anlık sonuç ve satır bazlı yemek düzeltme.
  - **Besin Kütüphanesi (149 Yemek & Meyve):** Her yemek için fotoğraf, arama, kategori/kalori sıralaması, `100g` ve `1 Porsiyon` besin değerleri; Admin yetkisiyle kalıcı fotoğraf yükleme ve besin düzenleme.
  - **Fotoğraflı Geçmiş & Günlük Hedef Takibi:** Kullanıcının analiz ettiği her tabak fotoğrafı ve besin değerleri hesabında saklanır.
  - **Admin Paneli & Doğruluk Raporu:** Yalnızca yöneticilere açık model güven/kalibrasyon/fiziksel hacim tabloları, 6 aşamalı canlı CV görselleri ve eğitim grafikleri.

---

## Kurulum ve Kullanım Kılavuzu

### 1. Kurulum

```powershell
# Depoyu klonlayın
git clone https://github.com/yigitavseren/vision-calorie-estimator.git
cd vision-calorie-estimator

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### 2. Web Uygulamasını Başlatma

```powershell
python app.py
```

Tarayıcıda `http://127.0.0.1:5000` adresini açın.

### 3. Giriş Bilgileri

| Rol | Kullanıcı Adı | Şifre | Yetki Özeti |
| --- | --- | --- | --- |
| **Kullanıcı** | `kullanici` | `123456` | Kalori hesaplama, kamera/dosya yükleme, 149 yemek kütüphanesi, fotoğraflı geçmiş |
| **Admin** | `admin` | `admin123` | Tüm kullanıcı özellikleri + CV doğruluk/aşama görselleri, eğitim metrikleri, kütüphane fotoğraf & besin düzenleme |

### 4. Test ve Değerlendirme

```powershell
# Birim ve entegrasyon testlerini çalıştırın
python tests/test_pipeline.py

# Sentetik yer-gerçeği veri seti üzerinde kalibrasyon, IoU ve kalori MAPE ölçümü
python evaluate.py
```

---

## Proje Dizin Yapısı

```text
YemekProjesi/
├── app.py                          # Flask API, oturum, geçmiş ve Admin uç noktaları
├── evaluate.py                     # Ground-truth IoU, Dice, Kalibrasyon ve Kalori MAPE ölçümü
├── train.py / train_yolo.py        # SigLIP-2 adaptör ve YOLO11s tabldot eğitim betikleri
├── requirements.txt                # Python bağımlılıkları
├── data/
│   ├── nutrition_db.json           # 149 yemek için kalori, makro, yoğunluk ve yükseklik tablosu
│   └── demo_samples/               # Hazır örnek tabak ve tabldot fotoğrafları
├── models/
│   ├── siglip2_menu_adapter.pt     # Menü görselleri için eğitilmiş SigLIP-2 prototip adaptörü
│   ├── tabldot_yolo.pt             # 40 sınıflı YOLO11s tabldot dedektörü
│   └── yolo11n-seg.pt              # Örnek segmentasyon destek ağırlığı
├── src/
│   ├── storage.py                  # SQLite kullanıcı, geçmiş ve kalıcı fotoğraf/besin depolama
│   └── pipeline/
│       ├── preprocessing.py        # Bilateral Filter, LAB CLAHE, Laplacian keskinlik
│       ├── plate_calibration.py    # Canny, Hough Circle, Ellipse, Tabldot Rect
│       ├── segmentation.py         # GrabCut, Otsu, Sobel, K-Means, 4-Bölüm ayırma
│       ├── classifier.py           # SigLIP-2 + Menü Adaptörü + ConvNeXt-Tiny yedek
│       ├── tabldot_detector.py     # Gri+CLAHE domain uyumlu YOLO11s çıkarımı
│       ├── calorie_estimator.py    # Hacim-özkütle tabanlı fiziksel kalori/makro hesabı
│       └── analyzer.py             # Tüm aşamaları birleştiren ana orkestrasyon hattı
├── static/
│   ├── styles.css                  # Açık mavi modern arayüz stilleri
│   ├── food_images/                # 149 yemeğin kütüphane görselleri
│   └── reports/                    # Eğitim grafik çıktıları
├── templates/
│   └── index.html                  # Tek sayfa giriş kapısı, stüdyo, kütüphane, geçmiş, admin paneli
└── tests/
    └── test_pipeline.py            # Otomatik birim ve Flask entegrasyon testleri
```
