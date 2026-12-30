"""Add openly licensed iNaturalist research-grade photos (through GBIF) to classes with few photos.

Run: python scripts/download_extra.py [max_species]     Safe to stop and run again.
Writes data/ex_<photo id>.jpg and data/extra_photos.csv, then run build_datasets.py again.
"""
import hashlib, io, json, re, sys, threading, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from PIL import Image
from build_datasets import DATA, OUT, Kew, binomial, class_tables, load_aspca, load_photos

TARGET = 300            # fill every species up to this many photos
PER_OBSERVER = 10       # avoid one person's garden dominating a class
INAT = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"      # iNaturalist Research-grade Observations
PLAN, TABLE = OUT / "extra_plan.json", DATA / "extra_photos.csv"


LOCAL = threading.local()      # one open connection per thread is much faster than a new one per photo


def get(url, tries=4):
    for i in range(tries):
        try:
            if not hasattr(LOCAL, "web"):
                LOCAL.web = requests.Session(); LOCAL.web.headers["User-Agent"] = "plant-dataset-builder"
            reply = LOCAL.web.get(url, timeout=40)
            if reply.status_code in (403, 404, 410): return None
            reply.raise_for_status()
            return reply.content
        except requests.RequestException:
            if i == tries - 1: return None
            time.sleep(2 ** i * 2)


def search(job):
    """Open-license photos of one species, one photo per observation."""
    key, name, need, seen, kew = job
    q = urllib.parse.urlencode(dict(scientificName=name, kingdom="Plantae", strict="true"))
    match = json.loads(get("https://api.gbif.org/v1/species/match?" + q) or "{}")
    if match.get("matchType") != "EXACT" or match.get("rank") != "SPECIES": return key, []
    taxon, rows, people = match.get("acceptedUsageKey") or match["usageKey"], [], {}
    for offset in range(0, 1500, 300):
        q = urllib.parse.urlencode(dict(taxonKey=taxon, datasetKey=INAT, mediaType="StillImage", limit=300, offset=offset))
        page = json.loads(get("https://api.gbif.org/v1/occurrence/search?" + q) or "{}")
        for r in page.get("results", []):
            obs, who = str(r.get("catalogNumber")), r.get("recordedBy", "")
            same = "species:" + str(kew.find(binomial(r.get("species", "")) or "")[0]) == key
            if not same or obs in seen or people.get(who, 0) >= PER_OBSERVER: continue
            for m in r.get("media", []):
                photo = re.search(r"inaturalist-open-data\.s3\.amazonaws\.com/photos/(\d+)/original\.(jpe?g|png)", m.get("identifier", ""), re.I)
                lic = m.get("license", "").lower()
                if photo and re.search(r"/(by|by-sa|by-nc|by-nc-sa|zero)/", lic):
                    rows.append(dict(path=f"ex_{photo[1]}.jpg", scientific_name=name, group_id="inaturalist:" + obs, source="iNaturalist research-grade (GBIF)",
                                     source_url=f"https://www.inaturalist.org/observations/{obs}", license=lic, author=m.get("rightsHolder") or m.get("creator") or who,
                                     url=m["identifier"].replace("/original.", "/medium.")))
                    seen.add(obs); people[who] = people.get(who, 0) + 1
                    break
            if len(rows) >= need: return key, rows
        if page.get("endOfRecords", True): break
    return key, rows


def download(row):
    file = DATA / row["path"]
    data = file.read_bytes() if file.is_file() else get(row["url"])
    try:
        with Image.open(io.BytesIO(data)) as im: rgb = im.convert("RGB")
        if min(rgb.size) < 150: return None
    except Exception: return None
    if not file.is_file(): file.write_bytes(data)
    return {**row, "pixel_sha256": hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()}


def main():
    offline = "--offline" in sys.argv          # only index the photos that are already on disk, no internet
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and not offline else None
    if PLAN.is_file() and not limit:
        plan = json.loads(PLAN.read_text("utf-8"))
    else:
        kew = Kew(); photos = load_photos(kew)
        _, species, _ = class_tables(kew, load_aspca(kew))
        species = species[species.evidence.ne("none") & ~species.label.str.contains("×")]
        have = photos.key.value_counts()
        seen = set(photos.source_url.astype(str).str.extract(r"observations/(\d+)")[0].dropna()) | set(photos.group_id.astype(str).str.extract(r"inaturalist:(\d+)")[0].dropna())
        jobs = [(s.key, s.label, TARGET - have.get(s.key, 0), seen, kew) for s in species.itertuples() if have.get(s.key, 0) < TARGET][:limit]
        plan = []
        with ThreadPoolExecutor(6) as pool:
            for i, (_, rows) in enumerate(pool.map(search, jobs), 1):
                plan += rows
                if i % 25 == 0: print("searched", i, "of", len(jobs), "photos", len(plan), flush=True)
        if not limit: PLAN.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    if offline:
        here = {f.name for f in DATA.glob("ex_*.jpg")}
        plan = [row for row in plan if row["path"] in here]
    known = pd.read_csv(TABLE).to_dict("records") if TABLE.is_file() and not limit else []      # finished earlier
    names = {row["path"] for row in known}
    plan = [row for row in plan if row["path"] not in names]
    print("photos to index" if offline else "photos to download", len(plan), flush=True)
    done, started = [], time.time()
    with ThreadPoolExecutor(32) as pool:
        for i, row in enumerate(pool.map(download, plan), 1):
            if row: done.append(row)
            if i % 2000 == 0: print(i, "of", len(plan), "saved", len(done), round(i / (time.time() - started)), "per second", flush=True)
    if not limit or not TABLE.is_file(): pd.DataFrame(known + done).drop(columns="url", errors="ignore").to_csv(TABLE, index=False, encoding="utf-8")
    print("finished: saved", len(done), "failed", len(plan) - len(done), "seconds", round(time.time() - started))


if __name__ == "__main__":
    main()
