"""Sabit model ile doğrulama veya nihai test. Tekrar yazmayı reddeder."""
import argparse
import json
import tempfile
from pathlib import Path
from seaclear_demo import ROOT, MODEL, NAMES, YOLO, cv2
from seaclear_isleme import combined


def measure(kind):
    split = 'test' if kind == 'test' else 'val'
    dest = ROOT / 'runs' / ('seaclear_olcum_' + kind)
    if dest.exists():
        raise SystemExit(f'Ölçüm klasörü mevcut, tekrar çalıştırılmadı: {dest}')
    base = ROOT / 'data/seaclear_yolo'
    rows = json.loads((ROOT / f'data/seaclear_bolunmus/{split}.json').read_text())['images']
    assert len(rows) == (239 if split == 'test' else 306)
    model = YOLO(str(MODEL))
    assert model.names == dict(enumerate(NAMES))
    args = dict(split=split, device='cpu', imgsz=640, batch=4, conf=.001, iou=.70,
                workers=0, plots=False, save_json=False, augment=False, half=False)
    with tempfile.TemporaryDirectory() as temp:
        # İzole etiket önbelleği, özgün veriye yazılmaz.
        root = Path(temp).resolve()
        for part in ['images', 'labels']:
            (root/part).mkdir()
        count = 0
        for row in rows:
            stem = 'sc_%06d' % row['image_id']
            src = ROOT / 'data/seaclear' / row['file_name']
            assert src.is_file() and row['region'] == ('Slano' if split == 'test' else 'Jakljan')
            labels = (base/'labels'/split/(stem+'.txt')).read_text()
            count += len(labels.splitlines())
            (root/'labels'/(stem+'.txt')).write_text(labels)
            if kind == 'birlesik':
                rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
                if not cv2.imwrite(str(root/'images'/(stem+'.png')), combined(rgb)[:,:,::-1],
                                   [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise IOError(src)
            else:
                (root/'images'/(stem+src.suffix)).symlink_to(src)
        config = root/'data.yaml'
        config.write_text(json.dumps(dict(path=str(root), train='images', val='images',
                                          test='images', names=NAMES)))
        dest.mkdir()
        m = model.val(data=str(config), project=str(dest), name='yolo', **args)
        assert int(m.nt_per_class.sum()) == count
        report = dict(kind=kind, model=str(MODEL.relative_to(ROOT)), settings=args,
                      images=len(rows), objects=count, map50=float(m.box.map50),
                      map5095=float(m.box.map), classes=[
                          dict(name=name, labels=int(n), ap50=float(score) if n else None)
                          for name,n,score in zip(NAMES,m.nt_per_class,m.box.ap50)])
        with (dest/'sonuc.json').open('x') as out:
            json.dump(report,out,indent=2)
        print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['ham', 'birlesik', 'test'])
    measure(parser.parse_args().kind)
