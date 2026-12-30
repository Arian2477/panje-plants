"""Build the two Plants datasets from one simple rule set.

kaggle_*.csv : strict. Exact species, ASPCA status for BOTH cat and dog, open license, >=100 photos.
panje_*.csv  : large. Every current class + rarer ASPCA species + ASPCA genus pages (e.g. "Alocasia spp.").

Run: python scripts/build_datasets.py
"""
import html, json, re, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "results"
# These names mean different plants depending on the author, so they are never matched by name alone.
HOMONYMS = {"Celosia spicata", "Smilax lanceolata", "Antirrhinum multiflorum", "Epidendrum atropurpureum"}


# ---------- 1. Kew names: any plant name -> one accepted species ----------
def load_kew():
    cols = ["plant_name_id", "taxon_rank", "taxon_status", "genus", "taxon_name", "accepted_plant_name_id", "parent_plant_name_id"]
    with zipfile.ZipFile(OUT / "WCVP_2026-06-04.zip") as z:
        return pd.read_csv(z.open("wcvp_names.csv"), sep="|", usecols=cols, dtype=str, quoting=3, keep_default_na=False)


class Kew:
    def __init__(self):
        t = load_kew()
        self.genera = set(t.genus)
        self.rows = {k: g for k, g in t[["plant_name_id", "taxon_rank", "taxon_name", "parent_plant_name_id"]].set_index("plant_name_id").to_dict("index").items()}
        self.names = {}
        for name, status, accepted in zip(t.taxon_name, t.taxon_status, t.accepted_plant_name_id):
            self.names.setdefault(name, []).append((status, accepted))
        self.memo = {}

    def find(self, name):
        """Return (species_id, accepted_name, is_variety). Ambiguous names return (None, None, False)."""
        if name not in self.memo:
            result = self._find(name)
            if result[0] is None and " × " not in name:
                result = self._find(name.replace(" ", " × ", 1))
            self.memo[name] = result
        return self.memo[name]

    def _find(self, name):
        records = self.names.get(name, [])
        for allowed in (("Accepted", "Artificial Hybrid"), ("Synonym", "Orthographic"), ("Illegitimate", "Invalid")):
            ids, variety = set(), False
            for status, accepted in records:
                if status not in allowed or accepted not in self.rows:
                    continue
                row = self.rows[accepted]
                if row["taxon_rank"] != "Species" and row["parent_plant_name_id"] in self.rows:
                    accepted, variety = row["parent_plant_name_id"], True
                ids.add(accepted)
            if len(ids) == 1:
                i = ids.pop()
                return i, self.rows[i]["taxon_name"], variety
            if ids:
                break
        return None, None, False


def binomial(text):
    m = re.match(r"^([A-Z][a-z-]+) (?:[x×] ?)?([a-z][a-z-]{2,})", re.sub(r"\s+", " ", str(text)).strip())
    return f"{m[1]} {m[2]}" if m else None


# ---------- 2. ASPCA lists: every page -> species or genus, with cat and dog status ----------
def load_aspca(kew):
    rows = []
    for pet in ("cat", "dog"):
        page = (DATA / f"aspca_{pet}s_list.html").read_text("utf-8")
        nontoxic_starts = page.index("<h2>Plants Non-Toxic to")
        for m in re.finditer(r'field-content"><a href="([^"]+)">(.*?)</a>.*?<b>Scientific Names:</b> <i>(.*?)</i>', page, re.S):
            name = html.unescape(re.sub("<.*?>", "", m[3])).replace("\xa0", " ").replace("\ufffd", " ")
            rows.append(dict(pet=pet, url="https://www.aspca.org" + m[1], common=html.unescape(m[2]).strip(),
                             aspca_name=re.sub(r"\s+", " ", name).strip(), status="toxic" if m.start() < nontoxic_starts else "non_toxic"))
    pages = pd.DataFrame(rows)
    spelling = dict(pd.read_csv(DATA / "aspca_spelling.csv").values)
    found = []
    for name in pages.aspca_name:
        key, label, match = None, None, "unmatched"
        genus = re.match(r"^([A-Z][a-z]+)\s*(spp?\.?|species|Species)?$", name)
        base = binomial(name)
        if genus and genus[1] in kew.genera:
            key, label, match = "genus:" + genus[1], genus[1] + " spp.", "genus"
        elif base in HOMONYMS or spelling.get(base) in HOMONYMS:
            match = "homonym"
        elif base and base.split()[1] not in ("species", "spp", "cultivar", "and"):
            fixed = spelling.get(base, base)
            i, accepted, variety = kew.find(fixed)
            if i:
                narrow = variety or re.search(r"\b(cv|var|ssp|subsp)\b|['\"]", name[len(base):])
                key, label = "species:" + i, accepted
                match = "variety" if narrow else "spelling" if fixed != base else "exact" if accepted == fixed else "synonym"
        found.append((key, label, match))
    pages[["key", "label", "match"]] = found
    return pages


def status_table(pages):
    """One row per species/genus. Pages that disagree become 'conflict', never a guess."""
    one = lambda s: s.iloc[0] if s.nunique() == 1 else "conflict"
    t = pages.groupby(["key", "label", "pet"]).status.agg(one).unstack("pet").fillna("unknown").reset_index()
    links = pages.groupby("key").url.agg(lambda s: " | ".join(sorted(set(s))))
    return t.assign(sources=t.key.map(links))


# ---------- 3. Local photos: one row per file ----------
def load_photos(kew):
    base = pd.read_csv(DATA / "canonical_dataset.csv", low_memory=False)
    base = base.assign(old_split=base.split, author=base.publisher_or_author)
    parts = [base]
    for name in ("release_dataset.csv", "dataset179.csv", "aspca_partial_species_images.csv", "candidate_identity_images.csv",
                 "aspca_group_representatives.csv", "extra_photos.csv"):
        if (DATA / name).is_file():
            d = pd.read_csv(DATA / name, low_memory=False)
            parts.append(d.rename(columns={"publisher_or_author": "author", "publisher": "author"}))
    big = pd.read_csv(DATA / "dataset.csv", low_memory=False)
    house = big.label_key.where(big.source.eq("houseplant47"))
    big["scientific_name"] = big.source_scientific_name.fillna(house.where(house.str.startswith("species:", na=False)).str[8:])
    big["group_id"] = [f"plantnet:{int(o)}" if pd.notna(o) else f"prepared:{g}" for o, g in zip(big.plantnet_observation_id, big.group_id)]
    big["house_genus"] = big.label_key.where(big.source.eq("houseplant47") & big.label_key.str.startswith("group:")).str[6:].str.split("_").str[0]
    parts.append(big)
    keep = ["path", "scientific_name", "house_genus", "group_id", "old_split", "source", "source_url", "license", "author", "pixel_sha256"]
    p = pd.concat([d.reindex(columns=keep) for d in parts], ignore_index=True)
    for c in ("scientific_name", "house_genus"): p[c] = p.groupby("path")[c].transform("first")      # a repeated row may lack the name
    p = p.drop_duplicates("path")

    removed = set()
    for name in ("canonical_quarantined_images.csv", "canonical_integrity_exclusions.csv", "combined_quarantine.csv"):
        d = pd.read_csv(OUT / name, low_memory=False)
        if "path" in d: removed |= set(d.path.astype(str).str.split("/").str[-1])
    on_disk = {f.name for f in DATA.iterdir() if f.suffix == ".jpg"}
    p = p[p.path.isin(on_disk) & ~p.path.isin(removed)].copy()

    ids = {n: kew.find(binomial(n) or "") for n in p.scientific_name.dropna().unique()}
    p["key"] = [f"species:{ids[n][0]}" if n in ids and ids[n][0] else None for n in p.scientific_name]
    p["genus"] = [ids[n][1].split()[0] if n in ids and ids[n][0] else g for n, g in zip(p.scientific_name, p.house_genus)]
    return p


def open_license(text):
    """Creative Commons that allows derivatives. Unverified web images and ND photos are out."""
    t = str(text).lower()
    return ("cc" in t or "creativecommons" in t or "public domain" in t) and "nd" not in re.split(r"[^a-z]+", t) and "unverified" not in t


# ---------- 4. Clean, split, save ----------
def make(photos, classes, min_photos, min_groups, name):
    p = photos[photos.key.isin(classes.key)].copy()
    p = p[p.groupby("pixel_sha256").key.transform("nunique").eq(1) & p.groupby("group_id").key.transform("nunique").eq(1)]
    p = p.sort_values(["old_split", "path"]).drop_duplicates("pixel_sha256")   # already-split copies win
    count = p.groupby("key").agg(images=("path", "size"), groups=("group_id", "nunique"))
    good = count[(count.images >= min_photos) & (count.groups >= min_groups)].index
    p = p[p.key.isin(good)].copy()

    # Photos already in the current split stay there. New observations are split 80/10/10 per class.
    split = p.dropna(subset="old_split").drop_duplicates("group_id").set_index("group_id").old_split.to_dict()
    p["fixed"] = p.group_id.map(split)
    for _, part in p.groupby("key"):
        new = part[part.fixed.isna()].group_id.drop_duplicates().sample(frac=1, random_state=2027)
        n = round(len(new) * .1) if part.fixed.notna().any() else max(2, round(len(new) * .1))
        split.update({g: "test" if i < n else "val" if i < 2 * n else "train" for i, g in enumerate(new)})
    p["split"] = p.group_id.map(split)
    complete = p.groupby("key").split.nunique()
    p = p[p.key.isin(complete[complete.eq(3)].index)]

    labels = classes[classes.key.isin(p.key)].sort_values("label").reset_index(drop=True)
    labels.insert(0, "class_id", labels.index)
    p["class_id"] = p.key.map(labels.set_index("key").class_id)
    p["label"] = p.key.map(labels.set_index("key").label)
    sizes = p.pivot_table(index="key", columns="split", values="path", aggfunc="size").reindex(labels.key)
    for s in ("train", "val", "test"): labels[s] = sizes[s].values
    assert p.path.is_unique and p.pixel_sha256.is_unique and p.groupby("group_id").split.nunique().max() == 1
    cols = ["path", "class_id", "label", "split", "group_id", "source", "source_url", "license", "author", "pixel_sha256"]
    dataset_page = {"plantnet_v2": "https://zenodo.org/records/5645731",       # these sources have no per-photo page
                    "houseplant47": "https://huggingface.co/datasets/kakasher/house-plant-species"}
    clef = p.source.where(p.source.str.startswith("PlantCLEF")).notna()
    p["source_url"] = p.source_url.fillna(p.source.map(dataset_page)).mask(p.source_url.isna() & clef, "https://www.imageclef.org/plantclef2022")
    p["author"] = p.author.astype(str).str.replace(r"@[\w-]+(\.[\w-]+)+", "@...", regex=True)      # no private e-mail addresses
    p.sort_values(["class_id", "path"])[cols].to_csv(DATA / f"{name}_dataset.csv", index=False, encoding="utf-8")
    labels.to_csv(DATA / f"{name}_labels.csv", index=False, encoding="utf-8")
    return dict(classes=len(labels), photos=len(p), split=p.split.value_counts().to_dict(), scope=labels.scope.value_counts().to_dict(),
                cat=labels.cat.value_counts().to_dict(), dog=labels.dog.value_counts().to_dict())


def both_known(t):
    return t[t.cat.isin(["toxic", "non_toxic"]) & t.dog.isin(["toxic", "non_toxic"])]


def class_tables(kew, pages):
    """strict = Kaggle species; single = all Panje species; genus = Panje genus classes."""
    species = status_table(pages[pages.match.isin(["exact", "synonym", "spelling"])]).assign(scope="species", evidence="ASPCA")
    variety = status_table(pages[pages.match.eq("variety")])
    variety = variety[~variety.key.isin(species.key)].assign(scope="variety", evidence="ASPCA")

    # Classes of the current model that have no ASPCA cat/dog page: keep them, with their own evidence or "unknown".
    old = pd.read_csv(DATA / "release_labels.csv").fillna("")
    old["key"] = ["species:" + (kew.find(binomial(n))[0] or "?") for n in old.scientific_name]
    old["label"] = [kew.find(binomial(n))[1] for n in old.scientific_name]
    old = old[~old.key.isin([*species.key, *variety.key, "species:?"])].drop_duplicates("key")
    fix = lambda s: s.replace("non_toxic_reported", "non_toxic")
    other = pd.DataFrame(dict(key=old.key, label=old.label, cat=old.cat_status.map(fix), dog=old.dog_status.map(fix),
                              sources=[a or b for a, b in zip(old.cat_sources, old.dog_sources)], scope="species"))
    other["evidence"] = ["none" if c == d == "unknown" else "other_source" for c, d in zip(other.cat, other.dog)]

    genus = both_known(status_table(pages[pages.match.eq("genus")])).assign(scope="genus", evidence="ASPCA")
    for g in genus.itertuples():   # drop a genus page when ASPCA lists a member with a different status
        members = species[species.label.str.split().str[0].eq(g.key[6:])]
        if (members.cat.ne(g.cat) | members.dog.ne(g.dog)).any(): genus = genus[genus.key.ne(g.key)]

    # Common houseplants without an ASPCA page: the app should know their name and say "unknown", not call them another plant.
    names = pd.read_csv(DATA / "dataset.csv", usecols=["label_key", "source"], low_memory=False).query("source == 'houseplant47'").label_key.unique()
    blank = dict(cat="unknown", dog="unknown", sources="", evidence="none")
    found = [kew.find(n[8:]) for n in names if n.startswith("species:")]
    extra = pd.DataFrame([dict(key="species:" + i, label=accepted, scope="species", **blank) for i, accepted, _ in found
                          if i and "genus:" + accepted.split()[0] not in set(genus.key)])      # an ASPCA genus page is better than "unknown"
    single = pd.concat([species, variety, other])
    single = pd.concat([single, extra[~extra.key.isin(single.key)]])
    families = {"Orchidaceae"}
    groups = {n[6:].split("_")[0] for n in names if n.startswith("group:")} - families
    extra = pd.DataFrame([dict(key="genus:" + g, label=g + " spp.", scope="genus", **blank) for g in sorted(groups)])
    return both_known(species), single, pd.concat([genus, extra[~extra.key.isin(genus.key)]])


def main():
    kew = Kew(); print("Kew names loaded", flush=True)
    pages = load_aspca(kew); print("ASPCA pages matched", flush=True)
    photos = load_photos(kew); print("photos listed", len(photos), flush=True)
    strict, single, genus = class_tables(kew, pages)
    kaggle = make(photos[photos.license.map(open_license)], strict, 100, 50, "kaggle")

    enough = photos[photos.key.isin(single.key)].groupby("key").agg(n=("path", "size"), g=("group_id", "nunique"))
    own = set(enough[(enough.n >= 30) & (enough.g >= 15)].index)

    wide = photos.copy()
    use_genus = ~wide.key.isin(own) & ("genus:" + wide.genus.fillna("")).isin(genus.key)
    no_page = set(genus[genus.evidence.eq("none")].key)      # for these, houseplant photos only
    use_genus &= ~("genus:" + wide.genus.fillna("")).isin(no_page) | wide.house_genus.notna()
    wide.loc[use_genus, "key"] = "genus:" + wide.genus
    panje = make(wide, pd.concat([single, genus]), 30, 15, "panje")

    now = pd.read_csv(DATA / "canonical_labels.csv", dtype=str)
    now_keys = set("species:" + now.wcvp_id)
    summary = dict(aspca_pages=int(pages.url.nunique()), page_match=pages.drop_duplicates("url").match.value_counts().to_dict(),
                   species_with_both_pets=len(strict), current_classes=len(now), current_with_both_pets=len(now_keys & set(strict.key)),
                   current_images=int(now.images.astype(int).sum()), kaggle=kaggle, panje=panje)
    pages.drop_duplicates("url").to_csv(OUT / "aspca_recheck.csv", index=False, encoding="utf-8")
    (OUT / "editions_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
