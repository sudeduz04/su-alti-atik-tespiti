import json
import random
from pathlib import Path
from collections import defaultdict, Counter

proje = Path(__file__).resolve().parent
kaynak = proje / "data" / "dataset" / "material_version"
hedef = proje / "data" / "bolunmus"
hedef.mkdir(parents=True, exist_ok=True)

videolar = defaultdict(list)
siniflar = None

# 1. Mevcut train ve val kayıtlarını birlikte oku.
for eski_bolum in ["train", "val"]:
    json_yolu = kaynak / f"instances_{eski_bolum}_trashcan.json"

    with json_yolu.open("r", encoding="utf-8") as dosya:
        veri = json.load(dosya)

    mevcut_siniflar = {
        sinif["id"]: sinif["name"]
        for sinif in veri["categories"]
    }

    if siniflar is None:
        siniflar = mevcut_siniflar
    elif siniflar != mevcut_siniflar:
        raise ValueError("İki dosyadaki sınıf eşleştirmeleri farklı.")

    # Görüntü kimlikleri iki JSON'da aynı olabilir.
    # Bu nedenle her dosyanın etiketlerini ayrı eşleştiriyoruz.
    etiketler = defaultdict(list)

    for etiket in veri["annotations"]:
        etiketler[etiket["image_id"]].append(etiket)

    # Görüntü dosyalarını bul.
    dosyalar = {}

    for yol in (kaynak / eski_bolum).rglob("*"):
        if yol.is_file() and yol.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }:
            if yol.name in dosyalar:
                raise ValueError(f"Tekrarlanan dosya adı: {yol.name}")
            dosyalar[yol.name] = yol

    for bilgi in veri["images"]:
        dosya_adi = Path(bilgi["file_name"]).name

        if "_frame" not in dosya_adi:
            raise ValueError(f"Beklenmeyen dosya adı: {dosya_adi}")

        goruntu_yolu = dosyalar.get(dosya_adi)

        if goruntu_yolu is None:
            raise FileNotFoundError(f"Görüntü bulunamadı: {dosya_adi}")

        video_adi = dosya_adi.split("_frame")[0]

        kayit = {
            "video": video_adi,
            "dosya": goruntu_yolu.relative_to(proje).as_posix(),
            "genislik": bilgi["width"],
            "yukseklik": bilgi["height"],
            "atiklar": [
                {
                    "sinif": siniflar[etiket["category_id"]],
                    "bbox": etiket["bbox"]
                }
                for etiket in etiketler[bilgi["id"]]
                if siniflar[etiket["category_id"]].startswith("trash")
            ]
        }

        videolar[video_adi].append(kayit)

# 2. Videoları tekrarlanabilir şekilde karıştır.
video_adlari = sorted(videolar)
random.Random(42).shuffle(video_adlari)

# Oranlar görüntü sayısına değil, video sayısına uygulanıyor.
train_son = int(len(video_adlari) * 0.70)
val_son = train_son + int(len(video_adlari) * 0.15)

gruplar = {
    "train": video_adlari[:train_son],
    "val": video_adlari[train_son:val_son],
    "test": video_adlari[val_son:]
}

# 3. Hiçbir video iki grupta bulunmamalı.
assert not set(gruplar["train"]) & set(gruplar["val"])
assert not set(gruplar["train"]) & set(gruplar["test"])
assert not set(gruplar["val"]) & set(gruplar["test"])

atik_siniflari = sorted(
    ad for ad in siniflar.values()
    if ad.startswith("trash")
)

# 4. Her grubun listesini kaydet ve sınıf dağılımını göster.
for bolum, video_listesi in gruplar.items():
    kayitlar = [
        kayit
        for video in video_listesi
        for kayit in videolar[video]
    ]

    sayilar = Counter(
        atik["sinif"]
        for kayit in kayitlar
        for atik in kayit["atiklar"]
    )

    sonuc = {
        "seed": 42,
        "videolar": video_listesi,
        "siniflar": atik_siniflari,
        "goruntuler": kayitlar
    }

    with (hedef / f"{bolum}.json").open(
        "w", encoding="utf-8"
    ) as dosya:
        json.dump(sonuc, dosya, ensure_ascii=False, indent=2)

    print(f"\n--- {bolum.upper()} ---")
    print("Video sayısı:", len(video_listesi))
    print("Görüntü sayısı:", len(kayitlar))
    print(
        "Atık etiketi olmayan görüntü:",
        sum(not kayit["atiklar"] for kayit in kayitlar)
    )

    for sinif in atik_siniflari:
        print(f"{sinif}: {sayilar[sinif]}")

print("\nListeler kaydedildi:", hedef)
print("Ortak video kontrolü başarılı.")