# Yapay Zeka ile Üretilmiş vs Gerçek Görüntü Sınıflandırma

Veri seti: [Kaggle – AI Generated Images vs Real Images](https://www.kaggle.com/datasets/cashbowman/ai-generated-images-vs-real-images)
(539 yapay zeka, 436 gerçek görsel)

## Kurulum
```bash
pip install -r requirements.txt
```

## Kullanım
```bash
python main.py prepare            # indir, temizle (bozuk/kopya), 256x256 PNG'ye çevir, train/val/test böl (%70/15/15)
python main.py classic            # Yöntem 1: el yapımı özellikler + SVM / Random Forest
python main.py cnn                # Yöntem 2: ResNet18 transfer öğrenme (--arch efficientnet_b0 de seçilebilir)
python main.py predict foto.jpg   # tek görsel veya klasör için tahmin (iki modelin ortalaması da verilir)
```

## Yöntemler
**1. Klasik görüntü işleme (63 özellik)**: FFT radyal güç spektrumu, gürültü kalıntısı istatistikleri
(görüntü − medyan filtre), LBP ve GLCM doku özellikleri, RGB/HSV renk istatistikleri, renklilik,
kanallar arası korelasyon, Laplace keskinliği, Canny kenar yoğunluğu. 5 katlı çapraz doğrulama ile SVM ve
Random Forest için hiperparametre araması yapılır.

**2. Derin öğrenme**: ImageNet ile önceden eğitilmiş ResNet18 ince ayarlanır (veri artırma, sınıf ağırlıkları,
kosinüs öğrenme oranı, erken durdurma, yatay çevirme ile test-zamanı artırma).

## Sonuçlar (test kümesi, 147 görsel)
| Model | Doğruluk | F1 | ROC-AUC |
|---|---|---|---|
| Klasik (SVM) | 0.755 | 0.786 | 0.804 |
| CNN (ResNet18) | 0.837 | 0.852 | 0.900 |

Grafikler `results/` klasöründe: karışıklık matrisleri, ROC eğrileri, eğitim geçmişi, özellik önemleri.

## Notlar
- Tüm görseller sınıftan bağımsız olarak aynı işlemden geçer (RGB, 256x256 merkez kırpma, kayıpsız PNG). Böylece
  model dosya biçimi veya çözünürlük farkını ezberleyemez.
- Veri seti küçük ve "gerçek" sınıfı fotoğrafların yanında çizim/sanat eseri de içeriyor; sonuçlar başka
  kaynaklardan gelen görsellere birebir genellenmeyebilir.
