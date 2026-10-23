import json
from pathlib import Path
from collections import defaultdict, Counter

proje = Path(__file__).resolve().parent
veri_klasoru = proje / "data" / "seaclear"

hedefler = {
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber",
}

with (veri_klasoru / "dataset.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

siniflar = {
    kayit["id"]: kayit["name"]
    for kayit in veri["categories"]
}

# Görüntü dosyalarını adlarına göre bul.
dosya_indeksi = defaultdict(list)

for yol in veri_klasoru.rglob("*"):
    if yol.is_file() and yol.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:
        dosya_indeksi[yol.name].append(yol)

goruntu_yollari = {}
sorunlar = []

for bilgi in veri["images"]:
    goreli_yol = Path(bilgi["file_name"])
    dogrudan = veri_klasoru / goreli_yol

    if dogrudan.is_file():
        yol = dogrudan
    else:
        eslesenler = dosya_indeksi.get(goreli_yol.name, [])

        if len(eslesenler) != 1:
            sorunlar.append(
                f"{bilgi['id']} | {bilgi['file_name']} | "
                f"{len(eslesenler)} eşleşme"
            )
            continue

        yol = eslesenler[0]

    goruntu_yollari[bilgi["id"]] = yol.relative_to(veri_klasoru)

if sorunlar:
    print("Görüntü yolu sorunları:")
    for sorun in sorunlar[:20]:
        print(sorun)
    raise SystemExit(
        f"Toplam {len(sorunlar)} sorun var. "
        "Yanlış dosya seçmemek için işlem durduruldu."
    )

# Her görüntüde hedef sınıflardan kaç nesne bulunduğunu say.
goruntu_nesneleri = defaultdict(Counter)

for etiket in veri["annotations"]:
    ad = siniflar[etiket["category_id"]]
    if ad in hedefler:
        goruntu_nesneleri[etiket["image_id"]][ad] += 1

grup_goruntuleri = defaultdict(set)
grup_nesneleri = defaultdict(Counter)
grup_sinif_goruntuleri = defaultdict(lambda: defaultdict(set))

for goruntu_id, sayilar in goruntu_nesneleri.items():
    yol = goruntu_yollari[goruntu_id]

    # Şimdilik üst klasörü grup olarak inceliyoruz.
    # Bu, kesin çekim dizisi olduğu anlamına gelmez.
    grup = yol.parent.as_posix()

    grup_goruntuleri[grup].add(goruntu_id)
    grup_nesneleri[grup].update(sayilar)

    for ad in sayilar:
        grup_sinif_goruntuleri[grup][ad].add(goruntu_id)

print("Toplam JSON görüntüsü:", len(veri["images"]))
print("Yolu bulunan görüntü:", len(goruntu_yollari))
print("Dört sınıftan en az birini içeren görüntü:",
      len(goruntu_nesneleri))

print("\nKLASÖRLERE GÖRE DAĞILIM")
print("Her sınıf için: görüntü sayısı / nesne sayısı")

for grup in sorted(grup_goruntuleri):
    print(f"\n{grup}")
    print("  Hedef sınıf içeren görüntü:",
          len(grup_goruntuleri[grup]))

    for ad in sorted(hedefler):
        goruntu_sayisi = len(grup_sinif_goruntuleri[grup][ad])
        nesne_sayisi = grup_nesneleri[grup][ad]
        print(f"  {ad}: {goruntu_sayisi} / {nesne_sayisi}")

print("\nİLK 10 GÖRÜNTÜ YOLU")
for goruntu_id in sorted(goruntu_yollari)[:10]:
    print(goruntu_yollari[goruntu_id].as_posix())

print("\nREADME DOSYALARI")
readmeler = sorted(
    yol for yol in veri_klasoru.rglob("*")
    if yol.is_file() and yol.name.lower().startswith("readme")
)

if not readmeler:
    print("README bulunamadı.")

for yol in readmeler:
    print(f"\n--- {yol.relative_to(veri_klasoru)} ---")
    metin = yol.read_text(encoding="utf-8", errors="replace")
    print(metin[:12000])
    if len(metin) > 12000:
        print("[Uzun metnin devamı gösterilmedi.]")