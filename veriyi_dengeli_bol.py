import json
import random
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

proje = Path(__file__).resolve().parent
klasor = proje / "data" / "bolunmus"

# 1. Önceki listeleri birleştir.
videolar = defaultdict(list)
siniflar = None

for bolum in ["train", "val", "test"]:
    with (klasor / f"{bolum}.json").open(
        "r", encoding="utf-8"
    ) as dosya:
        veri = json.load(dosya)

    if siniflar is None:
        siniflar = veri["siniflar"]
    elif siniflar != veri["siniflar"]:
        raise ValueError("Sınıf listeleri uyuşmuyor.")

    for goruntu in veri["goruntuler"]:
        videolar[goruntu["video"]].append(goruntu)

video_adlari = sorted(videolar)
sinif_indeksleri = {
    ad: indeks for indeks, ad in enumerate(siniflar)
}

# Her satır bir video, her sütun bir atık sınıfı.
nesne_sayilari = np.zeros(
    (len(video_adlari), len(siniflar)),
    dtype=int
)

goruntu_sayilari = np.array([
    len(videolar[video]) for video in video_adlari
])

for video_indeksi, video in enumerate(video_adlari):
    for goruntu in videolar[video]:
        for atik in goruntu["atiklar"]:
            sinif_indeksi = sinif_indeksleri[atik["sinif"]]
            nesne_sayilari[video_indeksi, sinif_indeksi] += 1

sinif_varligi = nesne_sayilari > 0
toplam_nesneler = nesne_sayilari.sum(axis=0)

oranlar = np.array([0.70, 0.15, 0.15])
train_son = int(len(video_adlari) * oranlar[0])
val_son = train_son + int(len(video_adlari) * oranlar[1])

rastgele = random.Random(42)
en_iyi_puan = float("inf")
en_iyi_gruplar = None

# 2. Farklı video bölmelerini dene.
for deneme in range(30000):
    indeksler = list(range(len(video_adlari)))
    rastgele.shuffle(indeksler)

    gruplar = [
        indeksler[:train_son],
        indeksler[train_son:val_son],
        indeksler[val_son:]
    ]

    # Her sınıf her grupta en az iki farklı videoda olsun.
    if any(
        np.any(sinif_varligi[grup].sum(axis=0) < 2)
        for grup in gruplar
    ):
        continue

    puan = 0.0

    for grup, hedef_oran in zip(gruplar, oranlar):
        nesne_oranlari = (
            nesne_sayilari[grup].sum(axis=0)
            / np.maximum(toplam_nesneler, 1)
        )

        goruntu_orani = (
            goruntu_sayilari[grup].sum()
            / goruntu_sayilari.sum()
        )

        # Sınıfları eşit ağırlıkla değerlendir.
        puan += np.mean((nesne_oranlari - hedef_oran) ** 2)
        puan += (goruntu_orani - hedef_oran) ** 2

    if puan < en_iyi_puan:
        en_iyi_puan = puan
        en_iyi_gruplar = [grup.copy() for grup in gruplar]

if en_iyi_gruplar is None:
    raise RuntimeError(
        "Koşulları sağlayan bölme bulunamadı. "
        "Mevcut dosyalar değiştirilmedi."
    )

# 3. Ortak video olmadığını kontrol et.
grup_kumeleri = [set(grup) for grup in en_iyi_gruplar]

assert not grup_kumeleri[0] & grup_kumeleri[1]
assert not grup_kumeleri[0] & grup_kumeleri[2]
assert not grup_kumeleri[1] & grup_kumeleri[2]

# 4. Eski listeleri bir kez yedekle.
for bolum in ["train", "val", "test"]:
    eski_yol = klasor / f"{bolum}.json"
    yedek_yol = klasor / f"{bolum}_ilk_bolme.json"

    if not yedek_yol.exists():
        yedek_yol.write_bytes(eski_yol.read_bytes())

# 5. Yeni listeleri kaydet.
for bolum, grup in zip(
    ["train", "val", "test"], en_iyi_gruplar
):
    secilen_videolar = sorted(video_adlari[i] for i in grup)

    kayitlar = [
        goruntu
        for video in secilen_videolar
        for goruntu in videolar[video]
    ]

    sonuc = {
        "seed": 42,
        "yontem": "video_bazli_sinif_dengesi",
        "videolar": secilen_videolar,
        "siniflar": siniflar,
        "goruntuler": kayitlar
    }

    with (klasor / f"{bolum}.json").open(
        "w", encoding="utf-8"
    ) as dosya:
        json.dump(sonuc, dosya, ensure_ascii=False, indent=2)

    sayilar = Counter(
        atik["sinif"]
        for goruntu in kayitlar
        for atik in goruntu["atiklar"]
    )

    video_sayilari = sinif_varligi[grup].sum(axis=0)

    print(f"\n--- {bolum.upper()} ---")
    print("Video sayısı:", len(secilen_videolar))
    print("Görüntü sayısı:", len(kayitlar))

    for sinif, video_sayisi in zip(siniflar, video_sayilari):
        print(
            f"{sinif}: {sayilar[sinif]} nesne, "
            f"{video_sayisi} video"
        )

print("\nYeni listeler kaydedildi.")
print("Her sınıf her grupta en az iki videoda bulunuyor.")
print("Gruplar arasında ortak video yok.")