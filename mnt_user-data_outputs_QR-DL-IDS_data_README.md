# Data

CICIDS2018 is distributed by the Canadian Institute for Cybersecurity at the University of New Brunswick. It is not stored in this repository.

The experiments use the Kaggle copy `primus11/cic-ids-2018-dataset`, file `cic.csv`, which holds the 14 February 2018 capture day (1,048,575 flows). Only the first 300,000 rows are read.

Download the file, put it anywhere and set:

```
export QRIDS_DATA=/path/to/cic.csv
```

Every run stores the SHA-256 of the file in `results/logs/run_metadata.json` under `data_sha256`. To compare your copy with the one used in the paper:

```
sha256sum cic.csv
```

The script drops `Timestamp`, `Flow ID`, `Src IP`, `Dst IP` and `Src Port`. The label column is `Label`, and 78 numeric features remain.
