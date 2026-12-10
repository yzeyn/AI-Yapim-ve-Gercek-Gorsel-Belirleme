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
python main.py cnn                # Yöntem 2: ResNet18 transfer öğrenme
python main.py cnn --arch vgg16   # Yöntem 3: VGG16 transfer öğrenme (--arch efficientnet_b0 de seçilebilir)
python main.py compare            # eğitilmiş modellerin test metriklerini karşılaştır (tablo + grafik)
python main.py predict foto.jpg   # tek görsel veya klasör için tahmin (eğitilmiş tüm modeller + ortalamaları)
python main.py gui                # arayüz: "Görsel Seç" ile bilgisayardan görsel seç, 3 modelin sonuçlarını karşılaştır
```

## Arayüz
`python main.py gui` ile açılan arayüzde **Görsel Seç** ile bilgisayardan bir görsel seçilir. Görsel üç modelle
(Klasik SVM, ResNet18, VGG16) değerlendirilir. Sonuçlar, modellerin test kümesi metrikleriyle birlikte tabloda,
olasılıklar ise karar eşiğine (0.5) göre grafikte karşılaştırılır. Nihai karar, üç modelin olasılık ortalamasıdır
(ensemble).

![Arayüz ekran görüntüsü](docs/arayuz.png)

*Örnek: test kümesindeki gerçek bir görselde Klasik ve ResNet18 modelleri "Gerçek", VGG16 ise "Yapay Zeka" diyor.
Ortalama 0.406 olduğu için nihai karar "Gerçek".*

## Yöntemler
**1. Klasik görüntü işleme (63 özellik)**: FFT radyal güç spektrumu, gürültü kalıntısı istatistikleri
(görüntü − medyan filtre), LBP ve GLCM doku özellikleri, RGB/HSV renk istatistikleri, renklilik,
kanallar arası korelasyon, Laplace keskinliği, Canny kenar yoğunluğu. 5 katlı çapraz doğrulama ile SVM ve
Random Forest için hiperparametre araması yapılır.

**2. Derin öğrenme**: ImageNet ile önceden eğitilmiş ResNet18 ve VGG16 ince ayarlanır (veri artırma, sınıf ağırlıkları,
kosinüs öğrenme oranı, erken durdurma, yatay çevirme ile test-zamanı artırma). VGG16'da (~138M parametre) aşırı
öğrenmeyi azaltmak için ilk 4 evrişim bloğu dondurulur; yalnızca 5. blok ve tam bağlantılı katmanlar daha düşük
öğrenme oranıyla (1e-4) eğitilir.

## Sonuçlar (test kümesi, 147 görsel)
| Model | Doğruluk | F1 | ROC-AUC |
|---|---|---|---|
| Klasik (SVM) | 0.755 | 0.786 | 0.804 |
| CNN (ResNet18) | 0.837 | 0.852 | 0.900 |
| CNN (VGG16) | 0.803 | 0.830 | 0.903 |

Grafikler `results/` klasöründe: karışıklık matrisleri, ROC eğrileri, eğitim geçmişi, özellik önemleri ve
model karşılaştırması (`model_comparison.png`).

ResNet18, 0.5 eşiğinde doğruluk ve F1'de en iyisidir. VGG16'nın ROC-AUC değeri ResNet18 ile neredeyse aynıdır
(0.903 / 0.900), yani sıralama yeteneği benzerdir; ancak gerçek görsellerin bir kısmını yapay zeka olarak
etiketlediği için (gerçek sınıfı duyarlılığı 0.71) doğruluğu daha düşüktür. VGG16, ResNet18'den ~12 kat büyüktür
(~528 MB / ~45 MB) ve CPU'da epoch başına ~105 sn sürer; bu veri setinde bu boyut ek bir kazanç sağlamamaktadır.
Test kümesi küçük olduğundan (147 görsel) iki CNN arasındaki fark istatistiksel olarak kesin değildir.

## Notlar
- Tüm görseller sınıftan bağımsız olarak aynı işlemden geçer (RGB, 256x256 merkez kırpma, kayıpsız PNG). Böylece
  model dosya biçimi veya çözünürlük farkını ezberleyemez.
- Veri seti küçük ve "gerçek" sınıfı fotoğrafların yanında çizim/sanat eseri de içeriyor; sonuçlar başka
  kaynaklardan gelen görsellere birebir genellenmeyebilir.
