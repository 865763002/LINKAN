# Paper split manifests

All five CSV files follow the pool counts and internal validation rule in [paper_protocol.json](paper_protocol.json). Together they contain 9,811 image/mask pairs.

| File | Training pool | Training | Validation | Test |
|---|---:|---:|---:|---:|
| [cvc.csv](cvc.csv) | 490 | 392 | 98 | 122 |
| [busi.csv](busi.csv) | 518 | 414 | 104 | 129 |
| [glas.csv](glas.csv) | 85 | 68 | 17 | 80 |
| [brisc.csv](brisc.csv) | 3,933 | 3,146 | 787 | 860 |
| [isic.csv](isic.csv) | 2,594 | 2,075 | 519 | 1,000 |

Columns identify source sample ID, final role, data-root-relative image/mask paths and file SHA-256. Training-pool membership equals `train` plus `validation`. Model initialization seeds do not change validation membership.

BUSI manifests were generated from the original dataset archive, not the existing reduced cache: only the 647 benign/malignant cases are selected, with multiple lesion masks OR-merged. GlaS comes from the complete original archive with the official train/testA/testB IDs. CVC, BRISC and ISIC manifests were checked against the supplied prepared pools. These files document the newly published protocol; they do not establish retrospective membership for every historical checkpoint.

[content_audit.json](content_audit.json) records seven byte-identical training/test image overlaps found in the supplied BRISC pools. They are reported explicitly and retained to preserve the requested 3,933/860 membership counts. Their presence is not evidence of patient-level independence, and no conclusion about the original provider archive is inferred from this prepared-cache check. The other supplied pools have no detected byte-identical train/test overlap. Use `--require-content-disjoint` to reject overlapping prepared pools when defining a separate experiment.
