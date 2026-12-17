# 🌸 FLORINA 🌸


![Florina Demo](./assets/florina_demo.gif)


## WHAT IT DOES

**Florina** is a Digital Florist and Botanical Safety Guide that turns a flower photo or filter search into a clean, verified care card.

### Core Features
1. **Identify a Flower Photo:** Upload a flower photo to identify it across 102 species.
2. **Instant Florist & Safety Card:** Displays verified records for:
   - Safety, Toxicity & Edibility ✿ Uses, Pollinators & Season ✿ Origin & Conservation ✿ 1884 Flower Meaning
3. **Ask the Florist (Search & Filter):** Filter all 102 flowers by safety, bees/pollinators, uses, color, bloom season, or meaning.
4. **Botanical Directory (A-Z):** Browse the full alphabetical catalog of 102 flowers.
5. **Read More Section:** Available at the footer of each care card if you want to read more about the flower.


## HOW WE BUILT IT

1. **Verified Botanical Database (`data/flowers_102_verified.json`):** Built a Python data pipeline (`scripts/build_flower_db.py`) that cross-references all 102 Oxford flower species against four external sources:
   - **GBIF REST API** & **IUCN Red List** (`102/102` taxonomy, native regions, and conservation status)
   - **NC State University Extension Plant Toolbox** (`90/102` toxicity, edibility, pollinators, and uses)
   - **Project Gutenberg** (`83/102` historical meanings from Kate Greenaway's 1884 *Language of Flowers*)
2. **Transfer Learning & Model Comparison (Kaggle T4 GPUs):** Trained on `7,169` balanced Oxford 102 images (`1,020` held out for unseen testing) with phone-camera augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`, `RandomContrast`, `RandomBrightness`):

| Model | Input Resolution | Fine-Tuning Setup | Unseen Test Accuracy (`1,020` images) | Multi-Crop Test Accuracy |
| :--- | :---: | :--- | :---: | :---: |
| **MobileNetV2** | `224 × 224` | 20 Fine-Tune Epochs (`lr=2e-5`) | `87.55%` | - |
| **MobileNetV3Large** | `224 × 224` | 35 Fine-Tune Epochs (`CosineDecay`, `label_smoothing=0.1`) | `93.04%` | - |
| **MobileNetV3Large** *(Final)* | **`320 × 320`** | 35 Fine-Tune Epochs (`CosineDecay`, `label_smoothing=0.1`) | **`95.39%`** | **`95.78%`** |

3. **Web App & Inference Engine (app.py, model_engine.py, templates/index.html)**: Built a Flask web app. Because official TensorFlow pip wheels are not yet available for **Python 3.14**, model_engine.py unpacks the trained .keras model (config.json + model.weights.h5) and runs the 202-layer MobileNetV3Large graph directly in **NumPy + PyTables**..



## LIMITATIONS

- **Limited to 102 Species:** The classifier only knows the **102 flower species in the Oxford 102 Flower Dataset** (listed in the Botanical Directory). Uploading any flower outside those 102 species will either fall below the confidence cutoff or get matched to the closest-looking species among the 102.
- **Not Perfect on Partial or Distant Photos:** The model works best on clear close-ups of 1 or 2 blooms where the whole bloom (including the center stamens or disc) is visible, and can still misclassify photos that only show outer petals or distant whole bushes. Some close ups with blurry or not-so-good angles still struggle to classify correctly.
- **Source Coverage:** While all `102/102` species have GBIF and IUCN records, `12` species are not indexed in NC State Extension toxicity records and `19` modern tropical species do not appear in the 1884 *Language of Flowers* book.
- **Color Varieties & Life Stages:** Some flowers look completely different across life stages or color varieties (for example, a Common Dandelion can be a bright yellow bloom or a white fluffy seed head). If the Oxford 102 training set only captured one color or stage, the model can struggle to recognize the others which is why expanding to a larger, more varied dataset is needed.




## HOW TO RUN

```bash
git clone https://github.com/S3R4-H/LaunchPad-Hacks-Hackathon.git
cd LaunchPad-Hacks-Hackathon
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt 
python3 app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## SUPPORTED 102 FLOWER SPECIES (A-Z)

<details>
<summary>Click to view all 102 supported flower species</summary>

Alpine Sea Holly ✿ Anthurium ✿ Artichoke ✿ Azalea ✿ Ball Moss ✿ Balloon Flower ✿ Barberton Daisy ✿ Bearded Iris ✿ Bee Balm ✿ Bird Of Paradise ✿ Bishop Of Llandaff ✿ Black-Eyed Susan ✿ Blackberry Lily ✿ Blanket Flower ✿ Bolero Deep Blue ✿ Bougainvillea ✿ Bromeliad ✿ Buttercup ✿ Californian Poppy ✿ Camellia ✿ Canna Lily ✿ Canterbury Bells ✿ Cape Flower ✿ Carnation ✿ Cautleya Spicata ✿ Clematis ✿ Colt's Foot ✿ Columbine ✿ Common Dandelion ✿ Corn Poppy ✿ Cyclamen ✿ Daffodil ✿ Desert-Rose ✿ English Marigold ✿ Fire Lily ✿ Foxglove ✿ Frangipani ✿ Fritillary ✿ Garden Phlox ✿ Gaura ✿ Gazania ✿ Geranium ✿ Giant White Arum Lily ✿ Globe Thistle ✿ Globe-Flower ✿ Grape Hyacinth ✿ Great Masterwort ✿ Hard-Leaved Pocket Orchid ✿ Hibiscus ✿ Hippeastrum ✿ Japanese Anemone ✿ King Protea ✿ Lenten Rose ✿ Lotus ✿ Love In The Mist ✿ Magnolia ✿ Mallow ✿ Marigold ✿ Mexican Aster ✿ Mexican Petunia ✿ Monkshood ✿ Moon Orchid ✿ Morning Glory ✿ Orange Dahlia ✿ Osteospermum ✿ Oxeye Daisy ✿ Passion Flower ✿ Pelargonium ✿ Peruvian Lily ✿ Petunia ✿ Pincushion Flower ✿ Pink Primrose ✿ Pink-Yellow Dahlia ✿ Poinsettia ✿ Primula ✿ Prince Of Wales Feathers ✿ Purple Coneflower ✿ Red Ginger ✿ Rose ✿ Ruby-Lipped Cattleya ✿ Siam Tulip ✿ Silverbush ✿ Snapdragon ✿ Spear Thistle ✿ Spring Crocus ✿ Stemless Gentian ✿ Sunflower ✿ Sweet Pea ✿ Sweet William ✿ Sword Lily ✿ Thorn Apple ✿ Tiger Lily ✿ Toad Lily ✿ Tree Mallow ✿ Tree Poppy ✿ Trumpet Creeper ✿ Wallflower ✿ Water Lily ✿ Watercress ✿ Wild Pansy ✿ Windflower ✿ Yellow Iris

</details>

## CREDITS

Python ✿ TensorFlow ✿ Keras ✿ MobileNetV2 ✿ MobileNetV3 ✿ TensorFlow Datasets ✿ Flask ✿ NumPy ✿ Pillow ✿ PyTables ✿ Matplotlib ✿ Oxford 102 Flowers Dataset ✿ GBIF API ✿ IUCN Red List ✿ NC State Extension Plant Toolbox ✿ Project Gutenberg (*Language of Flowers*, 1884) ✿ Google Fonts ✿ Google Antigravity



