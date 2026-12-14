# Su Altı Atık Tespiti ve Kirlilik Haritalama Sistemi

Su altı görüntülerinde atıkların tespit edilmesi, görüntü iyileştirme yöntemlerinin tespit başarısına etkisinin incelenmesi ve atık dağılımının görselleştirilmesi amacıyla geliştirilen bir projedir.

Proje, Yazılım Mühendisliği 4. sınıf Sayısal Görüntü İşleme dersi kapsamında geliştirilmektedir.

## Projenin Amacı

Su altı görüntülerindeki renk kayması, düşük kontrast ve bulanıklık gibi sorunlar, atıkların tespit edilmesini zorlaştırabilir.

Bu projede aşağıdaki çalışmalar hedeflenmektedir:

- Su altı görüntülerindeki belirli atık türlerinin tespit edilmesi.
- Renk ve kontrast iyileştirme yöntemlerinin uygulanması.
- Ham ve iyileştirilmiş görüntülerle elde edilen tespit sonuçlarının karşılaştırılması.
- Tespit edilen atıkların tür ve konum bilgilerinin analiz edilmesi.
- Atık dağılımının yoğunluk görselleriyle sunulması.

## Yerel web arayüzü

```bash
cd ~/Desktop/sualti-atik-tespiti
source .venv/bin/activate
python seaclear_web.py
```

Terminal açıkken [localhost:8765](http://localhost:8765) adresini açın. Durdurmak için Ctrl+C kullanın. Sunucu yalnızca bu Mac üzerinde çalışır. CPU üzerinde dört Jakljan örneğini açılışta analiz eder. Demo dosyaları ve her iki deneyin CSV kayıtları gereklidir.

**Görüntü seç** ile en fazla 15 MB ve 25 megapiksel JPG, PNG veya WebP yükleyin. Fotoğraf bellekte işlenir. Etiketler yalnızca hazır örneklerde görünür. **Deneyler** sekmesi ham ve CLAHE doğrulama sonuçlarını gösterir.

## Sunum demosu • macOS / MacBook Air M4

VS Code’da proje klasörünü açın. **Python: Select Interpreter** ile `.venv/bin/python` seçin. Mevcut ortam Python 3.9.6 kullanıyor. Terminalde aşağıdaki ilk blok yeterli.

```bash
cd ~/Desktop/sualti-atik-tespiti
source .venv/bin/activate
python seaclear_demo.py --sunum --cpu
```

Bu komut Önizleme’de deney grafiğini ve dört Jakljan örneğini açar. CPU, sunum için doğrulanan seçenektir. Her çalıştırma `outputs/demo/` altında yeni bir klasör oluşturur. PNG’leri önceden açarak çevrimdışı sunabilirsiniz. İlk açılışta yazı tipi önbelleği hazırlanabilir.

Kendi JPG veya PNG fotoğrafınızı seçmek için aynı terminalde çalıştırın.

```bash
python seaclear_demo.py
```

Dosya yolu da verebilirsiniz. Örneğin aşağıdaki komut yalnızca kaydeder.

```bash
python seaclear_demo.py "data/seaclear/Jakljan/Bluerobotics HD/4272.jpg" --cpu --acma
```

Varsayılan olarak PyTorch MPS kullanılabiliyorsa Apple GPU’su, aksi halde CPU seçilir. Cihaz terminalde görünür. MPS hatasında `--cpu` ekleyin. Kendi fotoğrafınızda referans etiketi yerine sınıf sayıları gösterilir. Slano görüntülerini geliştirme demosuna dahil etmeyin.

**Yalnızca yeni kurulum için** Python 3.11 yüklüyse mevcut ortama dokunmadan aşağıdaki ayrı ortamı kullanabilirsiniz. Yeni kurulum paket indirmesi gerektirir.

```bash
python3.11 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -r requirements.txt
python seaclear_demo.py --sunum --cpu
```

Tek fotoğraf için `runs/seaclear_ham_hafif_renk/weights/best.pt` gerekir. Kök dizindeki `yolo11n.pt` başlangıç ağırlığıdır. Sunum modu ayrıca iki hafif renk deneyinin CSV kayıtlarını, `data/seaclear_bolunmus/val.json`, Jakljan kaynak fotoğraflarını ve `data/seaclear_yolo/labels/val/` etiketlerini kullanır. Eksik dosyaları aynı yollarla yedekten geri getirin. Veri ve yeni demo çıktıları Git dışında tutulur.

## Sunum sırası ve yorum

1. **deneyler.png** ile aynı eğitim ayarlarında ham ve CLAHE eğrilerini gösterin.
2. **3889** numaralı karede lastik kutusu etiketle örtüşüyor. CPU demosunda güven 0,91. Güven, modelin o kutuya verdiği puandır.
3. **3669** numaralı karede üç cam şişe etiketi var. Model üç plastik ve bir cam kutusu üretiyor. Yakın veya yinelenen tahminler yoğunluğu artırabilir.
4. **3665** numaralı karede beş cam şişe etiketine rağmen eşiği geçen kutu yok. “Tespit bulunamadı” durumunda fotoğraf renklendirilmez.
5. **3626** numaralı karede hedef etiketi yokken bir metal kutu tahmini var. Etiketlere göre yanlış alarmdır.

Bunlar özellikle seçilmiş örneklerdir. Genel performans için tüm doğrulama grubuna bakılır. Demoda giriş boyutu ayarı 640, güven eşiği 0,25 ve çakışan kutuları eleme eşiği (NMS IoU) 0,70. Tek kare tahminleriyle toplu değerlendirme farklı sayıda kutu üretebilir.

### Isı haritası neyi ölçüyor?

Her tahmin kutusunun merkezi 640 × 360 ızgaraya eşit ağırlıkla bir oy ekler. Gauss filtresi (sigma 24 hücre) bu oyları çevreye yayar. Sonuç o karenin en yüksek değerine bölünür. Mavi düşük, sarı orta-yüksek, kırmızı en yüksek göreli yoğunluğu gösterir. Çok düşük değerler saydamdır. Tek kutu da kırmızı merkez oluşturabilir. Farklı fotoğrafların renkleri doğrudan karşılaştırılamaz.

8.610 kaynak görüntünün EXIF GPS alanında konum kaydı bulunmadı. COCO görüntü ve nesne kayıtlarında coğrafi koordinat alanı yok. Bölge ve kamera bilgisi pikseli dünya koordinatına dönüştürmeye yetmez. Harita model tahminlerinin fotoğraf üzerindeki dağılımını gösterir. Deniz tabanında alan başına atık miktarı ölçülmedi.

## Ham ve CLAHE deneyleri

CLAHE, görüntüyü küçük bölgelere ayırıp yerel kontrastı sınırlandırarak artırır. LAB renk uzayının aydınlık kanalına uygulandı (8 × 8, clipLimit 2). [Örnek görseller](outputs/seaclear_clahe/). İki deneyde YOLO11n, 5 tur, 640 piksel, batch 4, aynı hafif renk artırımı ve aynı bölmeler kullanıldı. İki CSV’de de en yüksek doğrulama mAP50 ve mAP50–95 dördüncü turda.

| Deney ve kayıt | 4. tur mAP50 | 4. tur mAP50–95 | Son tur mAP50 |
|---|---:|---:|---:|
| [Ham](runs/seaclear_ham_hafif_renk/results.csv) | %24,72 | %13,79 | %21,33 |
| [CLAHE](runs/seaclear_clahe_hafif_renk/results.csv) | %21,77 | %12,85 | %19,54 |

Ham model 2,95 yüzde puan önde olduğu için demoda seçildi. Tek deney çifti CLAHE’nin her durumda performansı düşürdüğünü göstermez.

IoU, iki kutunun kesişim alanının birleşim alanına oranıdır. AP50, doğru sınıf ve en az 0,50 IoU koşuluyla farklı güven eşiklerinde doğru tahmin oranı ile gerçek nesneleri yakalama oranı arasındaki ilişkiyi özetler. mAP50 dört sınıfın AP50 ortalamasıdır. Fotoğraf doğruluğunu ölçmez. mAP50–95, 0,50 ile 0,95 arasındaki eşikleri 0,05 adımlarla ortalar.

Ham best.pt ile CPU üzerinde tekrar doğrulama (Ultralytics, 306 görüntü, 417 hedef, imgsz 640, batch 4) mAP50 %24,7 ve mAP50–95 %13,8 verdi.

| Sınıf | Etiket | AP50 |
|---|---:|---:|
| Metal kutu | 92 | %11,42 |
| Plastik şişe | 56 | %1,48 |
| Cam şişe | 232 | %12,24 |
| Lastik | 37 | %73,63 |

**Nihai test** için doğrulanmış sonuç kaydı bulunamadı. Slano üzerinde değerlendirme çalıştırılmadı. İleride tek seferlik testten önce ham best.pt, split=test, imgsz=640, batch=4, conf=0,001, NMS IoU=0,70, CPU ve mAP50 ile mAP50–95 ölçütleri sabitlenebilir. Düşük değerlendirme eşiği, farklı güven seviyelerindeki tahminleri ölçmek içindir.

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
├── seaclear_demo.py             # Tahmin, yoğunluk ve deney grafiği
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

## Geçmiş veri hazırlama ve eğitim adımları

Demo için bu adımları çalıştırmayın. Mevcut bölmeleri ve eğitim sonuçlarını koruyun.

### Veri Setini Yerleştirme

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

### Veri Setini İnceleme

```bash
python seaclear_incele.py
python seaclear_gruplari_incele.py
python seaclear_ornekleri_goster.py
```

Bu adımlarda sınıf sayıları, bölge ve kamera dağılımları ile örnek etiketli görüntüler incelenir.

### Bölmeleri ve YOLO Etiketlerini Hazırlama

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

### Başlangıç Modelini Eğitme

Proje ana klasöründe `yolo11n.pt` başlangıç ağırlığı bulunmalıdır.

```bash
python seaclear_model_egit.py
```

macOS üzerinde işlem sırasında sistemin boşta uyumasını önlemek için:

```bash
caffeinate -i python seaclear_model_egit.py
```

Başlangıç deneyi 5 epoch, 640 piksel görüntü boyutu ve 4 batch boyutu ile hazırlanmıştır.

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