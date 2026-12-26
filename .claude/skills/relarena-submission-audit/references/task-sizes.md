# RelBench v1 task sizes

Labelled rows per RelBench split, sorted by train rows. The inner phase fits on `train` and
scores `val`; the final fit uses `train`, plus `val` when
`refit_on_full_data` is on (the default). Types: 12 binary, 9 regression.

| Task | Type | Train | Val | Test | Train + val |
|---|---|---:|---:|---:|---:|
| rel-f1/driver-top3 | binary | 1,353 | 588 | 726 | 1,941 |
| rel-event/user-repeat | binary | 3,842 | 268 | 246 | 4,110 |
| rel-avito/ad-ctr | regression | 5,100 | 1,766 | 1,816 | 6,866 |
| rel-f1/driver-position | regression | 7,453 | 499 | 760 | 7,952 |
| rel-f1/driver-dnf | binary | 11,411 | 566 | 702 | 11,977 |
| rel-trial/study-outcome | binary | 11,994 | 960 | 825 | 12,954 |
| rel-event/user-ignore | binary | 19,239 | 2,013 | 1,958 | 21,252 |
| rel-event/user-attendance | regression | 19,239 | 2,013 | 1,958 | 21,252 |
| rel-trial/study-adverse | regression | 43,335 | 3,596 | 3,098 | 46,931 |
| rel-avito/user-clicks | binary | 59,454 | 21,183 | 47,996 | 80,637 |
| rel-avito/user-visits | binary | 86,619 | 29,979 | 36,129 | 116,598 |
| rel-trial/site-success | regression | 151,407 | 19,740 | 22,617 | 171,147 |
| rel-stack/user-engagement | binary | 1,360,850 | 85,838 | 88,137 | 1,446,688 |
| rel-stack/post-votes | regression | 2,453,921 | 156,216 | 160,903 | 2,610,137 |
| rel-amazon/item-churn | binary | 2,536,014 | 177,689 | 166,842 | 2,713,703 |
| rel-amazon/item-ltv | regression | 2,707,679 | 166,978 | 178,334 | 2,874,657 |
| rel-stack/user-badge | binary | 3,386,276 | 247,398 | 255,360 | 3,633,674 |
| rel-hm/user-churn | binary | 3,832,692 | 76,556 | 74,575 | 3,909,248 |
| rel-amazon/user-churn | binary | 4,708,383 | 409,792 | 351,885 | 5,118,175 |
| rel-amazon/user-ltv | regression | 4,708,383 | 409,792 | 351,885 | 5,118,175 |
| rel-hm/item-sales | regression | 5,488,184 | 105,542 | 105,542 | 5,593,726 |

Three tiers of equal width on a log scale of train rows have cut-offs near 22k and 340k.

The largest tasks for runtime questions: rel-hm/item-sales, rel-amazon/user-churn,
rel-amazon/user-ltv, rel-hm/user-churn and rel-stack/user-badge.

Regenerate with RelBench:

```python
from relbench.tasks import get_task

task = get_task("rel-f1", "driver-top3", download=True)
sizes = {s: len(task.get_table(s, mask_input_cols=False).df) for s in ("train", "val", "test")}
```
