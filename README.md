The current zone 1/2/4 experiment uses a 32-pixel Sentinel halo around
non-overlapping 256-pixel targets. See [HALO_EXPERIMENT.md](HALO_EXPERIMENT.md)
for the code configuration and future data contract. Original experiments remain
available with `input_halo=0`. Halo data collection is deferred.

<div align="center">
  
## Depth Any Canopy: Leveraging Depth Foundation Models for Canopy Height Estimation

[**Daniele Rege Cambrin**](https://darthreca.github.io/)<sup>1</sup> · [**Isaac Corley**](https://isaacc.dev/)<sup>2</sup> · [**Paolo Garza**](https://dbdmg.polito.it/dbdmg_web/people/paolo-garza/)<sup>1</sup>

<sup>1</sup>Politecnico di Torino, Italy&emsp;&emsp;&emsp;&emsp;<sup>2</sup>University of Texas at San Antonio, USA

**[ECCV 2024 CV4E Workshop](https://cv4e.netlify.app/)**

<a href="https://arxiv.org/abs/2408.04523"><img src='https://img.shields.io/badge/arXiv-Depth%20Any%20Canopy-red' alt='Paper PDF'></a>
<a href='https://huggingface.co/DarthReca/depth-any-canopy-small'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Small%20Version-yellow'></a>
</div>

**In this paper, we propose transferring the representations learned by recent depth estimation foundation models to the remote sensing domain for measuring canopy height.** Our findings suggest that our proposed Depth Any Canopy, the result of fine-tuning the Depth Anything v2 model for canopy height estimation, provides a performant and efficient solution, surpassing the current state-of-the-art with superior or comparable performance using only a fraction of the computational resources and parameters. Furthermore, our approach requires less than \$1.30 in compute and results in an estimated carbon footprint of 0.14 kgCO2.

### Getting Started

Install the dependencies of the *requirements.txt* file. Make sure to edit the config files in the `configs/` folder. Then simply run *main.py*

### Pre-Trained Models

Pre-trained checkpoints are available on HuggingFace.

| Model | Parameters | Checkpoint | 
|:---|:---:|:---:|
| Depth-Any-Canopy-Small | 24.8M | [Download](https://huggingface.co/DarthReca/depth-any-canopy-small) |
| Depth-Any-Canopy-Base  | 97.5M | [Download](https://huggingface.co/DarthReca/depth-any-canopy-base) |

You can easily load them with *pipelines* or *AutoModel*:

```python
# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("depth-estimation", model="DarthReca/depth-any-canopy-base")

# Load model directly
from transformers import AutoModelForDepthEstimation

model = AutoModelForDepthEstimation.from_pretrained("DarthReca/depth-any-canopy-base")
```

## License

This project is licensed under the **Apache 2.0 license**. See [LICENSE](LICENSE) for more information.

## Citation

If you find this project useful, please consider citing:

```bibtex
@inbook{RegeCambrin2025,
  title = {Depth Any Canopy: Leveraging Depth Foundation Models for Canopy Height Estimation},
  ISBN = {9783031923876},
  ISSN = {1611-3349},
  url = {http://dx.doi.org/10.1007/978-3-031-92387-6_5},
  DOI = {10.1007/978-3-031-92387-6_5},
  booktitle = {Computer Vision – ECCV 2024 Workshops},
  publisher = {Springer Nature Switzerland},
  author = {Rege Cambrin,  Daniele and Corley,  Isaac and Garza,  Paolo},
  year = {2025},
  pages = {71–86}
}
```


## Training one model across zones

By default, `python main.py` trains, validates, and tests on zones 1, 2, and 4.
It also predicts for those zones and for Dong Rui, Hai Ha–Mong Cai, Can Gio,
Ca Mau, and Red River Reserve. The study-area exports
are used only for prediction and comparison. The two input configurations are
`dataset` for the three zones and `study_areas` for the additional areas. Override
`gedi_folder` and `sentinel_folder` under the appropriate configuration when the
files live elsewhere. Each folder value points to the parent of the region
subdirectory, and GEDI and Sentinel patch filenames must match.

To run a different training experiment, remove the study-area configuration and
select the training dataset explicitly as shown below.

```bash
python main.py '~dataset@study_areas' dataset=earthview \
  model.encoder=vits model.pretrained_from=depth-anycanopy model.pretrained=true \
  trainer.max_epochs=100 model.lr=5e-6 dataset.all_train_data=false \
  'dataset.regions=[zone3,zone4]' dataset.ratio_train=0.8 \
  'dataset.gedi_folder={zone3:/kaggle/input/datasets/khanhtq2101/gedi-canopy-height-hoanglien/zone3/zone3/GEDI_zone3,zone4:/kaggle/input/datasets/khanhtq2101/gedi-canopy-height-hoanglien/zone4/zone4/GEDI_zone4}' \
  'dataset.sentinel_folder={zone3:/kaggle/input/datasets/khanhtq2101/gedi-canopy-height-hoanglien/zone3/zone3/Sentinel_zone3_duplicated,zone4:/kaggle/input/datasets/khanhtq2101/gedi-canopy-height-hoanglien/zone4/zone4/Sentinel_zone4_duplicated}' \
  dataset.max_height=30 trainer.devices=2 \
  +trainer.strategy=ddp_find_unused_parameters_true model.use_huggingface=false
```

Use your actual zone paths. In a notebook, prefix `python` with `!`.
If zones share parent directories, the existing string folder settings also work.
The legacy `dataset.regions=zone3-zone4` spelling remains supported.

Splits use seed 42 independently within each zone after excluding patches with no
finite GEDI labels. Each zone contributes `floor(ratio_train * valid_patches)`
training patches and the remaining patches for evaluation. This preserves the
same ratio (up to integer rounding), not the same number of samples per zone.
Validation and testing share the held-out partition, as in the original workflow;
a separate untouched test set is not created. Keep `all_train_data=false` for
disjoint training and evaluation samples.

Output paths are relative to the run's working directory.

- `evaluation_results/best.json` and `last.json`: per-zone and overall MAE (m),
  MSE (m?), RMSE (m), valid pixel counts, and patch counts. Metrics weight each
  valid GEDI pixel equally and remove duplicate patches from DDP sampler padding.
- `evaluation_results/testset/<run_id>/{best,last}/` has one RH98 row each for
  zones 1, 2, and 4 and an Overall row for their pooled test pixels. It includes
  metrics, 5 m height-band errors, linear and log density heatmaps, boxplots,
  and residual histograms.
- `evaluation_results/study_area_comparison/<run_id>/{best,last}/` has the
  same tables and plots for the five study areas. It compares the merged
  canopy map against GEDI at every pixel with both values, without a data
  split. Overall pools those five study areas.
- `inference_predictions/<run_id>/{best,last}/<region>/` contains patch
  figures and arrays, `rgb.png`, the normalized canopy mosaic `map.npy`,
  the `YlGn` canopy heatmap `map.png`, and GeoTIFFs for canopy height, AGB,
  and carbon stock. Missing and masked pixels in the mosaic are NaN. Multiply
  normalized heights by `dataset.max_height` to convert them to metres.
  The checkpoint folder also contains `region_statistics.csv` for all regions.

RGB and heatmap visualizations use previews with a maximum side length of 4096
pixels to keep rendering large regions within RAM limits. `map.npy` retains
every predicted pixel at the original patch resolution.

The preprocessing notebook numbers patches left to right, then top to bottom,
starting at zero (`id = row * columns + column`). Reconstruction preserves
these positions even when patch IDs are missing. Only complete patches were
exported by preprocessing, so discarded source-image edges cannot be recovered.
The notebook's source sizes supply defaults for BaBe, HoangLien, CucPhuong
(10980 × 10980), and CaMau (2609 × 6033). Override these for a different crop.
Region metadata also supplies these defaults (dimensions are height x width):

| Region | Source pixels | Patch grid (rows x columns, 256-pixel patches) | Merged pixels |
|:---|:---|:---|:---|
| zone1 | 13359 x 19482 | 52 x 76 | 13312 x 19456 |
| zone2 | 13360 x 13915 | 52 x 54 | 13312 x 13824 |
| zone4 | 32283 x 42302 | 126 x 165 | 32256 x 42240 |

No layout settings are needed for these regions. Grids are calculated using the
actual patch size. To override a default or supply an unknown region's layout:

```bash
python main.py ... 'dataset.prediction_layouts={zone3:{rows:42,columns:42}}'
```

Replace the example dimensions with the actual number of patch rows and columns.
Each layout also accepts `first_id` (default 0) and `order` (default `row-major`,
or `column-major`). Unknown regions without a layout fail before prediction.
Automatic candidate-grid search has been removed. Previously generated candidate
files are left on disk; new runs save `map.npy`, `map.png`, and `rgb.png` directly
in each region's output directory.

If the metadata's dimension order is uncertain, rebuild an explicit alternative
from already saved predictions without retraining or running inference again:

```bash
python prediction_map.py --zone zone1 --rows 52 --columns 76 \
  --sentinel-dir /path/to/Sentinel_duplicated/zone1
```

This saves `map.npy`, `map.png`, `rgb.png`, and `layout.json` in the separate
`inference_predictions/zone1/remerge_52x76_row-major/` folder. Original predictions
and maps are preserved. Use `--patch-dir` for predictions saved elsewhere and
`--order column-major` to check column-first patch numbering. Swapping grid
dimensions changes where patches are placed; it does not rotate the individual
patches. Inspect the original raster's `height` and `width` when available before
changing the default layout. Sparse white areas can also reflect masked pixels
or missing patches, so the screenshot alone cannot establish the correct grid.

For single-node multi-GPU DDP runs, `python main.py` automatically starts one
set of workers using `torch.distributed.run` (torchrun). The same workers execute
training, both evaluations, and prediction without relaunching the script between
stages. Keep `trainer.devices=2` and
`+trainer.strategy=ddp_find_unused_parameters_true` to use both Kaggle GPUs.
The driver waits for all workers to exit successfully, then merges their saved
patches on the CPU. This keeps map rendering out of distributed teardown.
Comet console capture is disabled, while metric and figure logging stay enabled.
Worker exceptions are recorded by TorchElastic with full Hydra tracebacks.

Single-GPU runs and directly launched `torchrun` jobs merge on rank zero after
the patches are saved. The output directory must be shared across ranks.

Prediction uses both the best and last checkpoints and includes all patches in
each configured region, including patches without GEDI labels. Test evaluation
uses only held-out labeled patches. Detailed outputs are grouped by run ID.
