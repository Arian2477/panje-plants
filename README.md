# Panje Plants: is this plant toxic to my cat or dog?

Send a plant photo and get the most likely plant names, each with its cat and dog toxicity status and a link to the source. The model knows **474 plant classes**, including common houseplants.

> **Research and teaching project. Not a veterinary diagnostic tool.** "Non-toxic" means *listed as non-toxic by the source*, not *safe to eat*. If an animal has eaten a plant, contact a veterinarian or a poison control centre.

**Teaching edition on Kaggle:** [openly licensed dataset](https://www.kaggle.com/datasets/aliranjbar333/plants-toxic-to-cats-dogs-aspca-linked-photos) (123,783 photos, 319 species) and [training notebook with results](https://www.kaggle.com/code/aliranjbar333/is-this-plant-toxic-to-cats-or-dogs). It uses separate data and code, so its numbers differ from the ones below.

## Use it

1. Download `panje_site.zip` from [Releases](../../releases) and unpack it. It holds `panje_plants.py` and `panje_model.pt`.
2. `pip install torch torchvision pillow`
3. Call one function:

```python
from panje_plants import check_plant
result = check_plant("photo.jpg")      # a path or an uploaded file; about 0.1 s on a laptop CPU
```

The messages are in Persian. `result` contains the three most likely plants, `sure`, `possible_toxic`, a message and a warning.

**Careful by design:** the word "non-toxic" is shown only when the score is at least 0.81. This limit was chosen on validation photos. Below it, the status reads "not confirmed".

## Results

Tested on 16,631 photos that were used neither for training nor for choosing the limits.

| Measure | All photos | Houseplant photos (1,405) |
|---|---:|---:|
| Correct name (top 1) | 90.1% | 93.7% |
| Correct name among 3 suggestions | 96.2% | |
| Macro-F1 (every class counts the same) | 0.851 | |

**The dangerous mistake: a toxic plant called non-toxic**

| | Cat | Dog |
|---|---:|---:|
| Photos of toxic plants | 7,231 | 7,365 |
| Called non-toxic if every answer is accepted | 276 (3.8%) | 285 (3.9%) |
| Called non-toxic with the 0.81 limit | **7 (0.1%)** | **7 (0.1%)** |

The price of this limit: 70% of the photos of non-toxic plants are confirmed as non-toxic. The rest get "not confirmed".

![Charts](results/panje_charts.png)

## Known limits

- **Plants outside the 474 classes still get a name.** In a check with one photo each of 197 unknown species, 20% received a name with a "sure" score, and 7% were called non-toxic above the 0.81 limit. This is the most important remaining risk.
- Test photos come from the same platforms as the training photos. Results on blurry phone photos will probably be lower, and no separate phone-photo test has been done yet.
- Houseplant photos and their labels were collected from the internet and were not checked by a botanist. Near-identical copies may exist in both training and test, which would make the houseplant result look better than it is.
- Some rare classes have only a few test photos.
- 25 classes have no complete cat/dog source. They are marked "unknown", never "safe".

## How it was made

- **Toxicity:** ASPCA cat and dog plant lists, read on 29 December 2026. A few classes use another source, which is linked in `data/panje_labels.csv`.
- **Names:** matched to accepted species in Kew's World Checklist of Vascular Plants. A species page is used first, then a genus page such as "Tulipa spp.". Pages that contradict each other are never guessed.
- **Photos:** 166,683 photos from Pl@ntNet-300K, PlantCLEF 2022, iNaturalist/GBIF and a public houseplant collection. All photos of one observation stay in one split.
- **Model:** ConvNeXt-Tiny pretrained on ImageNet, 14 epochs, rare classes drawn more often, averaged weights.

| File | Purpose |
|---|---|
| `scripts/panje_plants.py` | The single file for a website |
| `scripts/panje_train.py` | Training and evaluation |
| `scripts/build_datasets.py`, `download_extra.py`, `pack_images.py` | Data preparation |
| `data/panje_labels.csv` | Classes, cat/dog status and source links |
| `data/panje_photo_list.csv.gz` | Every photo's source page, license and author |

The data scripts document the method. They need the original source tables and photos, which are not included here.

## Data and rights

- **Code:** MIT.
- **Photos are not included.** Many are CC BY-NC, some do not allow changes, and the rights of 14,073 houseplant photos are unverified. The photo list gives the source page, license and author as far as the sources provide them.
- **Model weights:** trained on these photos. They are shared for research and teaching. Check the rights position before any commercial use.

## Sources

ASPCA Animal Poison Control, *Toxic and Non-Toxic Plants List* · Govaerts et al. (2021), *World Checklist of Vascular Plants*, Scientific Data 8, 215 · Garcin et al. (2021), *Pl@ntNet-300K*, NeurIPS Datasets and Benchmarks · PlantCLEF 2022 · iNaturalist and GBIF · Liu et al. (2022), *A ConvNet for the 2020s*, CVPR
