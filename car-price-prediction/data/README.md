# Data

The raw files are **not** stored in this repository.

The notebook uses the nine brand files of the Kaggle dataset "100,000 UK Used Car" (`audi.csv`, `bmw.csv`, `ford.csv`, `hyundi.csv`, `merc.csv`, `skoda.csv`, `toyota.csv`, `vauxhall.csv`, `vw.csv`). The file name `hyundi.csv` is misspelled in the source dataset.

Put them in this folder (or any folder) and set `DATA_DIR` in cell 2.2 of the notebook (for example `DATA_DIR = "../data"`).

Files of the same download that are deliberately **not** used: `cclass.csv` and `focus.csv` (extracts that are largely contained in `merc.csv` and `ford.csv`) and `unclean_cclass.csv` / `unclean_focus.csv` (raw scrapes with a different layout).
