import json
from pathlib import Path
from collections import defaultdict, Counter

proje = Path(__file__).resolve().parent
kaynak = proje / "data" / "seaclear"
cikti = proje / "data" / "seaclear_bolunmus"

hedefler = [
    "can_metal",
    "bottle_plastic",
    "bottle_glass",
    "tire_rubber",
]

bolge_gruplari = {
    "Bistrina": "train",
    "Lokrum": "train",
    "Marseille": "train",
    "Jakljan": "val",
    "Slano": "test",
}

with (kaynak / "dataset.json").open(
    "r", encoding="utf-8"
) as dosya:
    veri = json.load(dosya)

siniflar = {
    kayit["id"]: kayit["name"]
    for kayit in veri["categories"]
}

dosya_indeksi = defaultdict(list)

for yol in kaynak.rglob("*"):
    if yol.is_file() and yol.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:
        dosya_indeksi[yol.name].append(yol)

etiketler = defaultdict(Counter)

for etiket in veri["annotations"]:
    ad = siniflar[etiket["category_id"]]
    if ad in hedefler:
        etiketler[etiket["image_id"]][ad] += 1

gruplar = {"train": [], "val": [], "test": []}
gorulen_idler = set()

for bilgi in veri["images"]:
    goruntu_id = bilgi["id"]

    if goruntu_id in gorulen_idler:
        raise ValueError(f"Tekrarlanan görüntü ID: {goruntu_id}")
    gorulen_idler.add(goruntu_id)

    dogrudan = kaynak / bilgi["file_name"]

    if dogrudan.is_file():
        yol = dogrudan
    else:
        adaylar = dosya_indeksi.get(
            Path(bilgi["file_name"]).name, []
        )
        if len(adaylar) != 1:
            raise ValueError(
                f"Görüntü yolu belirsiz: {bilgi['file_name']}"
            )
        yol = adaylar[0]

    goreli = yol.relative_to(kaynak)
    bolge = goreli.parts[0]

    if bolge not in bolge_gruplari:
        raise ValueError(f"Tanımsız bölge: {bolge}")

    grup = bolge_gruplari[bolge]

    gruplar[grup].append({
        "image_id": goruntu_id,
        "file_name": goreli.as_posix(),
        "region": bolge,
        "camera": goreli.parent.name,
        "target_counts": dict(etiketler[goruntu_id]),
    })

# Bölge ve görüntü ID'lerinin gruplar arasında ayrıldığını doğrula.
adlar = list(gruplar)

for i, birinci in enumerate(adlar):
    for ikinci in adlar[i + 1:]:
        ids1 = {x["image_id"] for x in gruplar[birinci]}
        ids2 = {x["image_id"] for x in gruplar[ikinci]}
        bolgeler1 = {x["region"] for x in gruplar[birinci]}
        bolgeler2 = {x["region"] for x in gruplar[ikinci]}

        if ids1 & ids2 or bolgeler1 & bolgeler2:
            raise ValueError("Gruplar arasında örtüşme bulundu.")

cikti.mkdir(parents=True, exist_ok=True)

for grup, kayitlar in gruplar.items():
    sonuc = {
        "split": grup,
        "target_classes": hedefler,
        "images": kayitlar,
    }

    with (cikti / f"{grup}.json").open(
        "w", encoding="utf-8"
    ) as dosya:
        json.dump(sonuc, dosya, ensure_ascii=False, indent=2)

    toplamlar = Counter()
    hedefli_goruntu = 0

    for kayit in kayitlar:
        toplamlar.update(kayit["target_counts"])
        if kayit["target_counts"]:
            hedefli_goruntu += 1

    print(f"\n{grup.upper()}")
    print("Toplam görüntü:", len(kayitlar))
    print("Hedef sınıf içeren görüntü:", hedefli_goruntu)
    print("Hedef sınıf içermeyen görüntü:",
          len(kayitlar) - hedefli_goruntu)

    for ad in hedefler:
        print(f"  {ad}: {toplamlar[ad]} nesne")

print("\nBölge ve görüntü ID örtüşmesi: yok")
print("Listeler kaydedildi:", cikti)