import json
import random
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import matplotlib.pyplot as plt

proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "dataset" / "material_version"
goruntu_klasoru = veri_klasoru / "train"
cikti_klasoru = proje / "outputs" / "yontem_karsilastirma"
cikti_klasoru.mkdir(parents=True, exist_ok=True)


# Bir fonksiyon, tekrar kullanacağımız işlemleri bir araya getirir.
def renk_dengele(goruntu):
    # Ondalıklı hesaplama yapabilmek için veri türünü değiştir.
    resim = goruntu.astype(np.float32)

    # Mavi, yeşil ve kırmızı kanalların ortalamaları
    ortalamalar = resim.mean(axis=(0, 1))
    hedef = ortalamalar.mean()

    # Aşırı renk değişimini önlemek için katsayıları sınırla.
    katsayilar = np.clip(
        hedef / np.maximum(ortalamalar, 1.0),
        0.5,
        2.0
    )

    sonuc = resim * katsayilar

    # Piksel değerlerini 0–255 aralığında tut.
    return np.clip(sonuc, 0, 255).astype(np.uint8)


def clahe_uygula(goruntu):
    lab = cv2.cvtColor(goruntu, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.2,
        tileGridSize=(8, 8)
    )

    yeni_l = clahe.apply(l)
    yeni_lab = cv2.merge((yeni_l, a, b))

    return cv2.cvtColor(yeni_lab, cv2.COLOR_LAB2BGR)


# 1. Eğitim etiketlerini oku.
with (veri_klasoru / "instances_train_trashcan.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

siniflar = {
    sinif["id"]: sinif["name"]
    for sinif in veri["categories"]
}

atik_siniflari = {
    sinif_id
    for sinif_id, ad in siniflar.items()
    if "trash" in ad.lower()
}

if not atik_siniflari:
    raise ValueError("Adında 'trash' geçen sınıf bulunamadı.")

atikli_goruntu_idleri = {
    etiket["image_id"]
    for etiket in veri["annotations"]
    if etiket["category_id"] in atik_siniflari
}

# Görüntü dosyalarını bul.
dosyalar = {
    yol.name: yol
    for yol in goruntu_klasoru.rglob("*")
    if yol.is_file()
    and yol.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

# 2. Atık içeren görüntüleri video adına göre grupla.
videolar = defaultdict(list)

for bilgi in veri["images"]:
    if bilgi["id"] not in atikli_goruntu_idleri:
        continue

    dosya_adi = Path(bilgi["file_name"]).name

    if dosya_adi not in dosyalar:
        continue

    # Örnek: vid_000555_frame0000041.jpg → vid_000555
    video_adi = dosya_adi.split("_frame")[0]
    videolar[video_adi].append(bilgi)

if not videolar:
    raise ValueError("Dosyası bulunan atık etiketli görüntü bulunamadı.")

# 3. Farklı videolardan birer görüntü seç.
rastgele = random.Random(42)
video_adlari = sorted(videolar)
rastgele.shuffle(video_adlari)

secilenler = []

for video_adi in video_adlari[:12]:
    adaylar = sorted(
        videolar[video_adi],
        key=lambda bilgi: bilgi["file_name"]
    )
    secilenler.append(rastgele.choice(adaylar))

# Seçimi kaydet: sonraki denemelerde hangi kareleri kullandığımız belli olsun.
secim_yolu = cikti_klasoru / "secilen_goruntuler.txt"
secim_yolu.write_text(
    "\n".join(bilgi["file_name"] for bilgi in secilenler),
    encoding="utf-8"
)

# 4. Her sayfada 3 fotoğraf, her fotoğraf için 4 yöntem göster.
for baslangic in range(0, len(secilenler), 3):
    grup = secilenler[baslangic:baslangic + 3]

    fig, eksenler = plt.subplots(
        len(grup),
        4,
        figsize=(16, 3.6 * len(grup)),
        squeeze=False
    )

    for satir, bilgi in enumerate(grup):
        dosya_adi = Path(bilgi["file_name"]).name
        goruntu = cv2.imread(str(dosyalar[dosya_adi]))

        if goruntu is None:
            raise ValueError(f"Görüntü okunamadı: {dosya_adi}")

        filtrelenmis = cv2.bilateralFilter(
            goruntu,
            d=5,
            sigmaColor=25,
            sigmaSpace=25
        )

        surumler = [
            ("Orijinal", goruntu),
            ("Renk dengeleme", renk_dengele(goruntu)),
            ("CLAHE", clahe_uygula(goruntu)),
            ("Bilateral + CLAHE", clahe_uygula(filtrelenmis))
        ]

        for sutun, (baslik, resim) in enumerate(surumler):
            eksen = eksenler[satir, sutun]
            rgb = cv2.cvtColor(resim, cv2.COLOR_BGR2RGB)

            eksen.imshow(rgb)
            eksen.set_title(baslik, fontsize=10)
            eksen.set_xticks([])
            eksen.set_yticks([])

            if sutun == 0:
                eksen.set_ylabel(dosya_adi, fontsize=8)

    fig.tight_layout()

    sayfa_no = baslangic // 3 + 1
    sonuc_yolu = cikti_klasoru / f"karsilastirma_{sayfa_no}.png"

    fig.savefig(sonuc_yolu, dpi=150)
    plt.close(fig)

    print("Kaydedildi:", sonuc_yolu)

print("\nKarşılaştırılan görüntü sayısı:", len(secilenler))
print("Sonuç klasörü:", cikti_klasoru)