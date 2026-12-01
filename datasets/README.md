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

Download in a browser (Zenodo refuses scripted downloads without a session). Save into `~/datasets/laut/`:

1. `reference_data.csv` (0.4 MB): the field reference
2. `PLS_plotwise.csv`, `TLS_plotwise.csv`, `PLS_TLS_overall.csv`: the dataset authors' own per-plot results
   (a published baseline to compare against)
3. `TLS_clouds.zip` (2.7 GB) first; `PLS_clouds.zip` (12.7 GB) once there is disk space

Check once downloaded, before trusting a loader:

- the column names in `reference_data.csv` (expected: `plot_id`, `tree_id`, `X`, `Y`, `dbh` in cm, ...);
- whether reference `X, Y` share the point clouds' local frame (overlay a plot's reference trees on its
  cloud's 1.3 m slice);
- whether the clouds are LAS or LAZ (LAZ needs `pip install 'laspy[lazrs]'` in the venv).

## Other candidates

- DigiForests (<https://www.ipb.uni-bonn.de/data/digiforest-dataset/>): backpack Hesai XT32 and QT64 data
  from the same research line as the reference papers. CC BY-NC-SA 4.0 (non-commercial, share-alike).
  Whether field DBH is included still needs checking.
- FOR-instance (<https://zenodo.org/records/8287792>): drone laser scanning with segmented trees and DBH for
  some trees. Stems are poorly sampled from the air, so it is a weak test for ground-robot DBH.
