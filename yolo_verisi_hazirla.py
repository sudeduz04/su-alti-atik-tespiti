import json
import math
import shutil
from pathlib import Path

proje = Path(__file__).resolve().parent
listeler = proje / "data" / "bolunmus"
hedef = proje / "data" / "yolo_ham"

# Yanlışlıkla eski ve yeni verileri karıştırmayı önle.
if hedef.exists():
    raise FileExistsError(
        f"Hedef klasör zaten var: {hedef}\n"
        "Yeniden hazırlamak için farklı bir hedef klasör adı kullan."
    )

# Bütün listeleri önce oku ve kontrol et.
veriler = {}

for bolum in ["train", "val", "test"]:
    with (listeler / f"{bolum}.json").open(
        "r", encoding="utf-8"
    ) as dosya:
        veriler[bolum] = json.load(dosya)

siniflar = veriler["train"]["siniflar"]
sinif_numaralari = {
    ad: numara for numara, ad in enumerate(siniflar)
}

hazir_kayitlar = {}
gorulen_videolar = set()

for bolum, veri in veriler.items():
    if veri["siniflar"] != siniflar:
        raise ValueError("Grupların sınıf listeleri farklı.")

    videolar = set(veri["videolar"])

    if gorulen_videolar & videolar:
        raise ValueError("Gruplar arasında ortak video bulundu.")

    gorulen_videolar.update(videolar)

    kayitlar = []
    dosya_kokleri = set()

    for bilgi in veri["goruntuler"]:
        kaynak = proje / bilgi["dosya"]

        if not kaynak.is_file():
            raise FileNotFoundError(f"Görüntü bulunamadı: {kaynak}")

        # JPG ve PNG aynı kök ada sahipse etiketleri çakışır.
        if kaynak.stem in dosya_kokleri:
            raise ValueError(f"Tekrarlanan görüntü adı: {kaynak.stem}")

        dosya_kokleri.add(kaynak.stem)

        w = bilgi["genislik"]
        h = bilgi["yukseklik"]

        if w <= 0 or h <= 0:
            raise ValueError(f"Geçersiz görüntü boyutu: {kaynak.name}")

        satirlar = []

        for atik in bilgi["atiklar"]:
            x, y, kutu_w, kutu_h = atik["bbox"]

            if not all(math.isfinite(v) for v in [x, y, kutu_w, kutu_h]):
                raise ValueError(f"Geçersiz kutu: {kaynak.name}")

            if kutu_w <= 0 or kutu_h <= 0:
                raise ValueError(f"Sıfır veya negatif kutu: {kaynak.name}")

            # Görüntü sınırlarının dışına taşan kutuları sınırla.
            x1 = max(0, min(w, x))
            y1 = max(0, min(h, y))
            x2 = max(0, min(w, x + kutu_w))
            y2 = max(0, min(h, y + kutu_h))

            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Görüntü dışında kutu: {kaynak.name}")

            merkez_x = ((x1 + x2) / 2) / w
            merkez_y = ((y1 + y2) / 2) / h
            genislik = (x2 - x1) / w
            yukseklik = (y2 - y1) / h

            sinif_no = sinif_numaralari[atik["sinif"]]

            satirlar.append(
                f"{sinif_no} {merkez_x:.8f} {merkez_y:.8f} "
                f"{genislik:.8f} {yukseklik:.8f}"
            )

        kayitlar.append((kaynak, satirlar))

    hazir_kayitlar[bolum] = kayitlar

# Kontroller tamamlandı; şimdi dosyaları oluştur.
for bolum, kayitlar in hazir_kayitlar.items():
    resim_klasoru = hedef / "images" / bolum
    etiket_klasoru = hedef / "labels" / bolum

    resim_klasoru.mkdir(parents=True)
    etiket_klasoru.mkdir(parents=True)

    nesne_sayisi = 0
    bos_etiket_sayisi = 0

    for kaynak, satirlar in kayitlar:
        shutil.copy2(kaynak, resim_klasoru / kaynak.name)

        metin = "\n".join(satirlar)

        if metin:
            metin += "\n"
        else:
            bos_etiket_sayisi += 1

        (etiket_klasoru / f"{kaynak.stem}.txt").write_text(
            metin, encoding="utf-8"
        )

        nesne_sayisi += len(satirlar)

    print(f"\n{bolum.upper()}")
    print("Görüntü:", len(kayitlar))
    print("Atık kutusu:", nesne_sayisi)
    print("Atık etiketi olmayan görüntü:", bos_etiket_sayisi)

# JSON ile yazılan metinler YAML içinde de kullanılabilir.
ayarlar = [
    f"path: {json.dumps(str(hedef), ensure_ascii=False)}",
    "train: images/train",
    "val: images/val",
    "test: images/test",
    "names:"
]

for numara, ad in enumerate(siniflar):
    ayarlar.append(f"  {numara}: {ad}")

(hedef / "data.yaml").write_text(
    "\n".join(ayarlar) + "\n",
    encoding="utf-8"
)

# Hangi bölme listelerinin kullanıldığını da sakla.
for bolum in veriler:
    shutil.copy2(
        listeler / f"{bolum}.json",
        hedef / f"{bolum}_kaynak_liste.json"
    )

print("\nYOLO verisi hazır:", hedef)