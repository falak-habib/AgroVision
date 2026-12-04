# AgroVision — Binary Leaf-Presence Dataset (`backend/leaf_presence/`)

Curated binary image dataset for training and validating AgroVision's upcoming **leaf-presence gate** (`LEAF_PRESENT` vs. `NO_LEAF_PRESENT`), which runs before the existing 38-class MobileNetV2 crop disease classifier.

---

## 1. Class Definitions

- **`LEAF_PRESENT` (`4,115` images):** Photographs containing at least one clearly identifiable leaf — covering healthy and diseased leaves; green, yellow, brown, dried, and damaged leaves; multiple crop and plant species; attached and detached leaves; single and multiple leaves/plants; simple and complex backgrounds; indoor and outdoor lighting.
- **`NO_LEAF_PRESENT` (`3,278` images):** Photographs without clearly identifiable leaves — covering people, animals, vehicles, buildings, indoor scenes, furniture, food, everyday objects (both complex scenes and plain/studio backgrounds), outdoor grass/ground scenes, and natural textures (soil, dirt, bark, rock/gravel).
- **`MANUAL_REVIEW` (`53` images):** Ambiguous candidates (`50` `COCO-val2017` `vase` scenes + `3` borderline foliage scenes `nl_01658`, `nl_00147`, `nl_01437`) set aside for manual inspection and excluded from `manifest.csv`.

---

## 2. Folder Structure

```text
backend/leaf_presence/
├── datasets/                   # GITIGNORED (never commit raw images)
│   ├── LEAF_PRESENT/           # 4,115 verified leaf images
│   ├── NO_LEAF_PRESENT/        # 3,278 verified non-leaf images
│   └── MANUAL_REVIEW/          # 53 ambiguous images for manual review
├── manifests/
│   └── manifest.csv            # 7,393 image metadata records (ID, label, source, filenames, sha256, WxH)
└── README.md                   # This file
```

---

## 3. Dataset Sources

| Class | Source Dataset | Count | Background / Coverage |
| :--- | :--- | :---: | :--- |
| `LEAF_PRESENT` | **PlantVillage-Dataset** (`spMohanty/PlantVillage-Dataset`, `raw/color`) | `1,443` | Plain studio leaves across 14 crops, 38 healthy & diseased classes |
| `LEAF_PRESENT` | **PlantWild-v2** (`uqtwei2/PlantWild`, 65 foliar-only classes) | `1,344` | Real-world in-the-wild field/garden/orchard leaves across diverse crops & lighting |
| `LEAF_PRESENT` | **MangoLeafBD** (`Omdena-Mango-Leaf-Disease-Detection` GitHub) | `1,136` | Plain-background mango leaves (healthy + 7 diseases incl. Die Back, Anthracnose, Gall Midge) |
| `LEAF_PRESENT` | **PlantLeaves-Seg** (Zenodo `14707857`) | `191` | High-res outdoor field beet & rye leaves with Cercospora leaf spot & brown rust |
| `LEAF_PRESENT` | **COCO-val2017** (`nl_01156` relabelled) | `1` | Carrots with clearly identifiable green carrot-top leaves |
| `NO_LEAF_PRESENT` | **COCO-val2017** (excluding `potted plant`, `broccoli`, `vase`) | `2,102` | People, animals, vehicles, buildings, indoor rooms, furniture, food, everyday objects |
| `NO_LEAF_PRESENT` | **Imagewoof2-320** (`fastai`) | `894` | Indoor/outdoor dog photos across varied rooms, grass, soil, and pavements |
| `NO_LEAF_PRESENT` | **Caltech-101-Objects** (safe non-plant object classes) | `156` | Everyday objects including plain/white/grey studio backgrounds |
| `NO_LEAF_PRESENT` | **DTD-NaturalTextures** (`Voxel51/Describable-Textures-Dataset`) | `126` | Cracked dirt/soil, fibrous bark, pitted/porous/crystalline rock & natural surfaces |

---

## 4. Quality & Independence Checks

- Corrupted, unreadable, and low-resolution (`min(width, height) < 64`) images were excluded.
- Exact duplicates (`SHA-256`) and near-duplicates (`64-bit dHash`, Hamming distance $\le 6$) were removed.
- Checked against all `2,237` images in `backend/ml_evaluation/datasets/` (`SHA-256` + `dHash`) to prevent overlap with the existing evaluation benchmark.
- Train/validation/test splitting is deferred to the model-training batch so grouped/source-aware splits can be applied.
