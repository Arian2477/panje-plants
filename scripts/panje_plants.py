"""Panje plant check: photo in, plant names with cat/dog status out.

Files needed side by side: panje_plants.py and panje_model.pt
Install:  pip install torch torchvision pillow
Use:      from panje_plants import check_plant
          result = check_plant("photo.jpg")        # a path, or an opened file such as an upload
"""
import sys
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms as T

# Load the model once, when the site starts.
saved = torch.load(Path(__file__).with_name("panje_model.pt"), map_location="cpu", weights_only=True)
model = models.convnext_tiny()
model.classifier[2] = nn.Linear(768, len(saved["labels"]))
model.load_state_dict(saved["model"])
model.eval()

prepare = T.Compose([T.Resize(288), T.CenterCrop(256), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
FA = {"toxic": "سمی", "non_toxic": "در فهرست غیرسمی‌ها", "unknown": "نامشخص", "not_confirmed": "تأیید نشده"}


def check_plant(photo):
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    small = 320 / min(image.size)                     # same size as the training photos
    if small < 1: image = image.resize([round(n * small) for n in image.size], Image.Resampling.LANCZOS)
    with torch.inference_mode():
        x = prepare(image)[None]                      # (1, 3, 256, 256)
        both = model(torch.cat([x, x.flip(3)])).softmax(1)       # the photo and its mirror image, as in the evaluation
        scores, ids = both.mean(0).topk(3)            # the 3 most likely plants
    best = scores[0].item()
    sure = best >= saved["threshold"]                 # both limits were chosen on validation photos
    safe = best >= saved["safe_threshold"]            # "non-toxic" is only said with a very high score
    plants = []
    for n, (score, i) in enumerate(zip(scores.tolist(), ids.tolist())):
        p = saved["labels"][i]
        status = {pet: "not_confirmed" if p[pet] == "non_toxic" and not (safe and n == 0) else p[pet] for pet in ("cat", "dog")}
        plants.append({"name": p["label"], "score": round(score * 100, 1), "cat": FA[status["cat"]], "dog": FA[status["dog"]],
                       "sources": [s for s in str(p["sources"]).split(" | ") if s.startswith("http")]})
    toxic = any("سمی" == p[pet] for p in (plants[:1] if safe else plants) for pet in ("cat", "dog"))
    if safe or (sure and toxic and "سمی" in (plants[0]["cat"], plants[0]["dog"])):
        message = "محتمل‌ترین گیاه پیدا شد. وضعیت سمیت مربوط به همین نام است."
    elif sure:
        message = "این نام محتمل است، ولی برای اطمینان از بی‌خطر بودن کافی نیست. عکس واضح‌تری از برگ و گل بفرستید."
    else:
        message = "مطمئن نیستم. لطفاً عکس واضح‌تری از برگ و گل بفرستید و به این نام‌ها تکیه نکنید."
    if toxic and not safe and "سمی" not in (plants[0]["cat"], plants[0]["dog"]):
        message += " بین گیاه‌های محتمل، گیاه سمی هم هست؛ تا مشخص شدن نام، حیوان را از گیاه دور نگه دارید."
    return {
        "sure": sure,
        "possible_toxic": toxic,          # below the strict limit, one toxic plant among the 3 names is enough
        "plants": plants,
        "message": message,
        "warning": "این نتیجه تشخیص دامپزشکی نیست. اگر حیوان گیاهی خورده است، فوراً با دامپزشک تماس بگیرید.",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(check_plant(sys.argv[1]), ensure_ascii=False, indent=2))
