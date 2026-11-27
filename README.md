# Görüntü İşleme Tabanlı Yemek Tanıma ve Fiziksel Kalori Tahmini

Bu proje, 2 boyutlu yemek fotoğraflarından klasik görüntü işleme ve derin öğrenme yöntemlerini birleştirerek:
1. Yemeğin türünü tanımayı,
2. Tabak referansı ile piksel-santimetre kalibrasyonu yapmayı,
3. Yemeği arka plandan ve tabaktan segmente edip gerçek alanını ($\text{cm}^2$) ölçmeyi,
4. Hacim-özkütle modeli üzerinden yaklaşık gramaj, kalori (kcal) ve makro besin değerlerini tahmin etmeyi amaçlar.

## Çalıştırma

```powershell
# 1. Demo test görsellerini oluşturun (ilk kez)
python scripts/generate_demo_samples.py

# 2. Değerlendirme metriklerini (IoU, Dice, Kalibrasyon Hatası, Kalori MAPE) ölçün
python evaluate.py

# 3. Web arayüzünü başlatın -> http://127.0.0.1:5000
python app.py
```

## Model Eğitimi (RTX 4060 GPU)

Projede varsayılan olarak ImageNet-1K ön-eğitimli `ConvNeXt-Tiny` (yemek sınıfları eşlemeli) çalışır. Türk mutfağı veya `Food-101` veri seti üzerinde yüksek doğruluk için fine-tuning yapabilirsiniz:

```powershell
# Özel Türk mutfağı klasörü (data/custom_foods/<sinif_adi>/*.jpg)
python train.py --dataset custom --data-dir data/custom_foods --epochs 15 --batch-size 32

# Food-101 veri seti (otomatik indirir)
python train.py --dataset food101 --epochs 10 --batch-size 32
```

Eğitim tamamlandığında `models/food_classifier.pth` kaydedilir ve `app.py` otomatik olarak yeni modeli yükler.
Eğer `models/yolo11n-seg.pt` veya `models/yolov8n-seg.pt` dosyasını `models/` altına koyarsanız hibrit YOLO-Seg + GrabCut segmentasyonu da otomatik devreye girer.

## Mimari Aşamalar

1. **Ön İşleme (`src/pipeline/preprocessing.py`):** En-boy koruyarak boyutlandırma, kenar koruyucu `Bilateral Filter`, CIE LAB uzayında `L` kanalına `CLAHE` aydınlatma normalizasyonu, `Laplacian` keskinlik/parlaklık/kontrast metrikleri.
2. **Tabak Kalibrasyonu (`src/pipeline/plate_calibration.py`):** Adaptif `Canny` kenar tespiti + `Hough Circle Transform` + perspektif açılar için `fitEllipse` ile tabak tespiti ve $\text{px/cm}$ ölçek çıkarımı.
3. **Hibrit Segmentasyon (`src/pipeline/segmentation.py`):** Tabak iç çeperinden zemin rengi tahmini, LAB $\Delta E$ + HSV doygunluk + `Otsu` eşikleme, `GrabCut`, morfolojik `Opening/Closing` ve `Connected Components` analizi (+ opsiyonel `YOLO-Seg`).
4. **Sınıflandırma (`src/pipeline/classifier.py`):** Segmentasyon ROI kırpma + tam kare birleşimli `ConvNeXt-Tiny` (GPU/CUDA destekli).
5. **Fiziksel Kalori Tahmini (`src/pipeline/calorie_estimator.py`):**
   $$V_{\text{cm}^3} = A_{\text{cm}^2} \times h_{\text{cm}} \times k_{\text{shape}}, \quad m_{\text{g}} = V_{\text{cm}^3} \times \rho_{\text{g/cm}^3}, \quad \text{Kalori} = \frac{m_{\text{g}}}{100} \times \text{kcal}_{100\text{g}}$$
