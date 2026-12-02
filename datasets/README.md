# Real datasets (M4)

Data lives outside the repo (default `~/datasets/`); only loaders and download notes are versioned.

## LAUT: Austrian forest inventory plots (primary choice)

- Record: <https://zenodo.org/records/3698956> (data paper: <https://www.mdpi.com/2306-5729/5/4/103>)
- License: CC BY 4.0, so results and derived figures can be published with attribution.
- Content: 20 inventory plots of 20 m radius, about 2,500 field-measured trees (position, species, DBH in cm,
  some heights). Two scanner types:
  - personal laser scanning (GeoSLAM ZEB Horizon, a handheld SLAM scanner, so the closest match to a robot
    map): all 20 plots, `PLS_clouds.zip`, 12.7 GB;
  - terrestrial laser scanning (FARO Focus3D, multi-station): 17 plots, `TLS_clouds.zip`, 2.7 GB.
- Coordinates: local metres per plot. The PLS origin is the walk start at the plot centre; the TLS origin is
  the first scan position at the plot centre.

Download in a browser (Zenodo refuses scripted downloads without a session) into `~/datasets/laut/`:
`reference_data.csv`, `PLS_plotwise.csv`, `TLS_plotwise.csv`, `PLS_TLS_overall.csv`, `TLS_clouds.zip`,
`PLS_clouds.zip`. Then unzip the clouds:

```bash
cd ~/datasets/laut && mkdir -p PLS TLS && unzip -q PLS_clouds.zip -d PLS && unzip -q TLS_clouds.zip -d TLS
.venv/bin/pip install 'laspy[lazrs]'   # the clouds are LAZ
```

What the files turned out to hold (checked 2026-12-02):

- Clouds: LAZ, one per plot (`PLS/<plot>.laz`, `TLS/<plot>.laz`; TLS has no plots 2, 19, 20), cropped to a
  42 m square around the plot centre, about 55 M points each (6-35 M after a 2 cm voxel filter).
- `reference_data.csv`: one row per tree with `plot_id, slope, tree_id, X, Y, tree_spec, dbh` (cm), `h`, `cb`,
  `scanner`, and the paper's per-tree results `detection_PLS/TLS` (correct / non / false) and DBH estimates
  `d_circ_*`, `d_circ2_*`, `d_ell_*`, `d_gam_*`, `d_tegam_*` per scanner.
  - `X, Y` are in the clouds' frame: reference stems overlay the breast-height slice without registration.
  - Rows with `dbh = NA` are the paper's false detections.
  - 741 trees have `dbh = 4.0` exactly: small trees whose DBH was not measured. The paper's numbers are for
    DBH >= 5 cm (its overall PLS detection rate, 93.3 %, is reproduced only with that cut).
  - `scanner` says which scanner's assessment a tree belongs to (`PLS/TLS`, `PLS`, `TLS`).
- Plot-wise files: `dr` = detection rate = TP / n_ref, `c` = commission = FP / (TP + FP),
  `acc` = (TP - FP) / n_ref (all in %), and DBH RMSE / bias per estimator.
- Measured stem-surface noise (robust sigma of residuals around stems >= 20 cm, plots 1-4): PLS 3.0 cm
  (the ZEB Horizon spec says +-3 cm), TLS 0.9 cm. The simulated XT32 maps are close to the TLS figure.

Evaluation: `eval/eval_laut.py` (results in `experiments/results/m4/`).

## Other candidates

- DigiForests (<https://www.ipb.uni-bonn.de/data/digiforest-dataset/>): backpack Hesai XT32 and QT64 data
  from the same research line as the reference papers. CC BY-NC-SA 4.0 (non-commercial, share-alike).
  Whether field DBH is included still needs checking.
- FOR-instance (<https://zenodo.org/records/8287792>): drone laser scanning with segmented trees and DBH for
  some trees. Stems are poorly sampled from the air, so it is a weak test for ground-robot DBH.
