"""Resize the photos of one edition (short side 320) into one zip. Run: python scripts/pack_images.py kaggle|panje"""
import io, os, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps

DATA = Path(__file__).resolve().parent.parent / "data"


def shrink(name):
    with Image.open(DATA / name) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        scale = 320 / min(im.size)
        if scale < 1: im = im.resize([round(s * scale) for s in im.size], Image.Resampling.LANCZOS)
        out = io.BytesIO(); im.save(out, "JPEG", quality=90)
    return name, out.getvalue()


if __name__ == "__main__":
    edition = sys.argv[1]
    wanted = set(pd.read_csv(DATA / f"{edition}_dataset.csv", low_memory=False).path)
    names = [f.name for f in os.scandir(DATA) if f.name in wanted]      # disk order is much faster on a hard disk
    assert len(names) == len(wanted), "some photos are missing"
    other = DATA / ("kaggle_images.zip" if edition == "panje" else "panje_images.zip")
    with zipfile.ZipFile(DATA / f"{edition}_images.zip", "a", zipfile.ZIP_STORED) as z, ProcessPoolExecutor(8) as pool:
        if other.is_file():                       # photos the other edition has already resized
            with zipfile.ZipFile(other) as ready:
                for name in ready.namelist():
                    if name in wanted and name not in z.NameToInfo: z.writestr(name, ready.read(name))
            names = [n for n in names if n not in z.NameToInfo]
        print("still to resize", len(names), flush=True)
        for i, (name, data) in enumerate(pool.map(shrink, names, chunksize=64), 1):
            z.writestr(name, data)
            if i % 20000 == 0: print(i, "of", len(names), flush=True)
        assert wanted <= set(z.namelist()), "some photos were not packed"
    print("packed", len(wanted))
