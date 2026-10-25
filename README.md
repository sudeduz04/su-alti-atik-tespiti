# Sualtı Atık Tespiti ve Kirlilik Haritalama Sistemi

Sualtı görüntülerinde atıkların tespit edilmesi, görüntü iyileştirme yöntemlerinin tespit başarısına etkisinin incelenmesi ve atık dağılımının görselleştirilmesi amacıyla geliştirilen bir projedir.

Proje, Yazılım Mühendisliği 4. sınıf Sayısal Görüntü İşleme dersi kapsamında geliştirilmektedir.

## Projenin Amacı

Sualtı görüntülerindeki renk kayması, düşük kontrast ve bulanıklık gibi sorunlar, atıkların tespit edilmesini zorlaştırabilir.

Bu projede aşağıdaki çalışmalar hedeflenmektedir:

- Sualtı görüntülerindeki belirli atık türlerinin tespit edilmesi.
- Renk ve kontrast iyileştirme yöntemlerinin uygulanması.
- Ham ve iyileştirilmiş görüntülerle elde edilen tespit sonuçlarının karşılaştırılması.
- Tespit edilen atıkların tür ve konum bilgilerinin analiz edilmesi.
- Atık dağılımının yoğunluk görselleriyle sunulması.

Coğrafi haritalama, uygun konum verisinin bulunmasına bağlıdır. Konum verisi bulunmadığında görüntü düzeyinde veya bölge bazında dağılım analizi yapılması planlanmaktadır.

## Kullanılan Teknolojiler

- Python
- OpenCV
- NumPy
- Matplotlib
- PyTorch
- Ultralytics YOLO11n
- Git

Model eğitimi, Apple Silicon cihazda PyTorch MPS desteğiyle gerçekleştirilmektedir. Eğitim kodu, MPS kullanılamadığında CPU ile çalışacak şekilde hazırlanmıştır.

## Veri Seti

Mevcut çalışmada **SeaClear Marine Debris Dataset** kullanılmaktadır.

Veri seti:

- 8610 görüntü,
- 31555 nesne etiketi,
- 40 kategori,
- COCO JSON biçiminde nesne etiketleri

içermektedir.

Görüntüler Bistrina, Jakljan, Lokrum, Marseille ve Slano bölgelerinden farklı kameralarla toplanmıştır. Görüntü boyutları 1920 × 1080 pikseldir.

### Seçilen Sınıflar

Bu çalışmada dört atık sınıfına odaklanılmaktadır:

| YOLO sınıf ID | Veri setindeki ad | Açıklama |
|---|---|---|
| 0 | can_metal | Metal kutu |
| 1 | bottle_plastic | Plastik şişe |
| 2 | bottle_glass | Cam şişe |
| 3 | tire_rubber | Lastik |

Diğer kategoriler bu dört sınıflı tespit görevinin hedefleri arasında değildir. Hedef sınıf içermeyen görüntüler de veri bölmelerinde tutulmuştur.

### Veri Bölmesi

Aynı bölgedeki benzer görüntülerin eğitim ve değerlendirme gruplarına dağılmasını azaltmak amacıyla bölge bazında ayrım yapılmıştır.

| Grup | Bölgeler | Görüntü sayısı |
|---|---|---:|
| Eğitim | Bistrina, Lokrum, Marseille | 8065 |
| Doğrulama | Jakljan | 306 |
| Test | Slano | 239 |

Bölge ve görüntü ID’leri gruplar arasında çakışmamaktadır. Bu kontrol, farklı ID’lere sahip görüntülerin görsel olarak aynı olmadığını garanti etmez.

Test grubu, geliştirme sırasında model ve ayar seçimi için kullanılmamaktadır.

## Proje Yapısı

```text
sualti-atik-tespiti/
├── data/
│   ├── seaclear/                  # Kaynak görüntüler ve COCO etiketleri
│   ├── seaclear_bolunmus/         # Eğitim, doğrulama ve test listeleri
│   └── seaclear_yolo/             # YOLO etiketleri ve görüntü bağlantıları
├── outputs/                      # İnceleme ve karşılaştırma görselleri
├── runs/                         # Eğitim ve değerlendirme sonuçları
├── seaclear_incele.py
├── seaclear_ornekleri_goster.py
├── seaclear_gruplari_incele.py
├── seaclear_bolme_hazirla.py
├── seaclear_yolo_hazirla.py
├── seaclear_yolo_kontrol.py
├── seaclear_model_egit.py
└── README.md
```

Önceki TrashCan veri setine ait kodlar ve deney çıktıları ayrıca arşivlenmiştir.

## Çalıştırma

Komutlar proje ana klasöründe çalıştırılmalıdır.

### 1. Sanal Ortamı Etkinleştirme

macOS / Linux:

```bash
source .venv/bin/activate
```

Kodların çalıştırılabilmesi için kullanılan Python kütüphanelerinin ortamda kurulu olması gerekir.

### 2. Veri Setini Yerleştirme

Kaynak dosyalar aşağıdaki yapıda bulunmalıdır:

```text
data/seaclear/
├── Bistrina/
├── Jakljan/
├── Lokrum/
├── Marseille/
├── Slano/
├── dataset.json
└── README.txt
```

### 3. Veri Setini İnceleme

```bash
python seaclear_incele.py
python seaclear_gruplari_incele.py
python seaclear_ornekleri_goster.py
```

Bu adımlarda sınıf sayıları, bölge ve kamera dağılımları ile örnek etiketli görüntüler incelenir.

### 4. Bölmeleri ve YOLO Etiketlerini Hazırlama

```bash
python seaclear_bolme_hazirla.py
python seaclear_yolo_hazirla.py
python seaclear_yolo_kontrol.py
```

COCO kutuları, YOLO’nun normalize edilmiş merkez ve boyut biçimine dönüştürülür:

```text
class_id x_center y_center width height
```

YOLO hazırlama kodu, görüntüleri kopyalamak yerine kaynak dosyalara sembolik bağlantı oluşturur. Bu nedenle kaynak görüntülerin konumu korunmalıdır.

Mevcut bir `data/seaclear_yolo` klasörü varsa hazırlama kodu üzerine yazmadan durur.

### 5. Başlangıç Modelini Eğitme

Proje ana klasöründe `yolo11n.pt` başlangıç ağırlığı bulunmalıdır.

```bash
python seaclear_model_egit.py
```

macOS üzerinde işlem sırasında sistemin boşta uyumasını önlemek için:

```bash
caffeinate -i python seaclear_model_egit.py
```

Başlangıç deneyi 5 epoch, 640 piksel görüntü boyutu ve 4 batch boyutu ile hazırlanmıştır.

## Mevcut Durum

- [x] SeaClear veri setinin sınıf dağılımı incelendi.
- [x] Bölge ve kamera grupları analiz edildi.
- [x] Bölge bazında eğitim, doğrulama ve test listeleri oluşturuldu.
- [x] Dört hedef sınıf için YOLO etiketleri hazırlandı.
- [x] Örnek görüntülerde dönüştürülmüş kutular görsel olarak incelendi.
- [x] Ham görüntülerle başlangıç modeli eğitildi.
- [x] Eğitim ve doğrulama başarıları karşılaştırıldı.
- [ ] Eğitimde renk artırma ayarlarının etkisi karşılaştırılacak.
- [ ] SeaClear görüntülerine iyileştirme yöntemleri uygulanacak.
- [ ] Ham ve iyileştirilmiş görüntü deneyleri karşılaştırılacak.
- [ ] Seçilen model test grubunda değerlendirilecek.
- [ ] Atık dağılımı ve yoğunluk görselleştirmeleri hazırlanacak.

## İlk Deneyin Bulguları

Ham görüntülerle gerçekleştirilen 5 epoch’luk başlangıç deneyinde, son epoch modelinin sonuçları şöyledir:

| Ölçüt | Eğitim grubu | Doğrulama grubu |
|---|---:|---:|
| mAP50 | %75,6 | %19,0 |
| mAP50–95 | %54,2 | %11,2 |

Doğrulama grubundaki sınıf bazlı AP50 değerleri:

| Sınıf | AP50 |
|---|---:|
| Metal kutu | %5,08 |
| Plastik şişe | %2,68 |
| Cam şişe | %4,38 |
| Lastik | %63,70 |

Sonuçlar, eğitim görüntülerinde öğrenme gerçekleştiğini ancak farklı bölgedeki görüntülere genellemenin sınırlı kaldığını göstermektedir. Genel ortalama, sınıflar arasındaki başarı farklarıyla birlikte yorumlanmalıdır.

Bu değerler başlangıç deneyine aittir; nihai test başarısı değildir.

## Sınırlılıklar

- Bazı atıklar küçük, bulanık veya kısmen örtülüdür.
- Sınıfların bölgelere dağılımı dengesizdir.
- Lastik etiketlerinin büyük bölümü Marseille görüntülerindedir.
- Benzer çekimlerden gelen kareler bağımsız örnek çeşitliliğini sınırlayabilir.
- Test grubunda yalnızca 11 lastik etiketi bulunmaktadır.
- Coğrafi yoğunluk haritası için uygun konum bilgisi gereklidir.

## Kaynaklar

- [SeaClear veri seti deposu](https://github.com/adjuras/seaclear-dataset)
- [SeaClear resmî veri kaydı](https://data.4tu.nl/datasets/4f1dff25-e157-4399-a5d4-478055461689)
- [Kullanılan Kaggle kopyası](https://www.kaggle.com/datasets/jocelyndumlao/seaclear-marine-debris-detection-and-segmentation)

Veri seti bu depo kapsamında yeniden dağıtılmamaktadır. Kullanım ve lisans koşulları kaynak veri setinden kontrol edilmelidir.