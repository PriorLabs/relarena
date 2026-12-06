# History Ensemble

`history-ensemble` is a RelArena system for the 21 RelBench v1 entity tasks. Each task has a small candidate portfolio screened on its official validation table. The registered system fits those candidates again on the inner split, selects their blend on validation, then rebuilds the selected features and estimators on the outer split. The outer fit uses the union of the train and validation labels.

## Run

Install the `history-ensemble` extra in a CUDA environment and make the seven RelBench v1 databases available to the standard RelArena loader. For one task, run the following command.

```sh
relarena --model history-ensemble --datasets rel-f1 --tasks driver-dnf --output results.csv
```

TabPFN loads the September 2026 standard and fast weights from the pinned public model revision. `ARENA_MODEL_DIR` can point to an existing directory containing the same `.safetensors` files. [TabPFN 3.5 checkpoints](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)

## Historical features

| Database | Examples of information available to a prediction |
| --- | --- |
| Amazon | Review recency, purchase occasions, unit prices, and prior demand for related products |
| Avito | Recent ad impressions, historical click rates, ad visits, device cohorts, and search activity |
| Event | Attendance and invitation counts, completed active weeks, and earlier behavior among connected users |
| Formula One | Driver and constructor ratings, teammate comparisons, career experience, and historical race frequency |
| H&M | Basket timing, sales by merchandise family, unit prices, and demand in previous seasons |
| Stack Exchange | Contribution history, thread readership, reputation earned from votes, and badge progress |
| Trial | Registration text, completed studies with similar interventions or sponsors, and the probability that a site's active studies will report |

Dated event-window aggregates use the earlier of the query anchor and the phase cutoff. Static graph embeddings and vocabularies use the phase database. A previous task label enters a history only after its full forecast horizon has elapsed. Some candidates generate extra completed windows from the phase's censored database. The monthly Formula One models simulate the benchmark's multi-year freeze by varying the distance between a historical information cutoff and the forecast date. The clinical-site model first forecasts reports for eligible studies and then combines them at every site in the censored database.

## Selection and inference

The primary metric determines candidate weights. Classification blends use log odds centered and scaled on validation. Regression blends can take account of an integer outcome or an observed unit price. The calibration and output transformation are fixed before outer prediction.

For clinical text, each historical anchor uses a text-outcome model trained on labels whose observation windows have closed by that date. Earliest origins without an eligible outcome have missing supervised text features. For sites with too few reports to estimate a hazard, the system uses a smoothed site rate from mature labels.

Feature ranking, context partitions, supervised text models, and boosted trees use fitting examples. A TabPFN context contains at most 98,304 training rows. Query batches have a fixed tensor shape of 1,024 rows and use a historical row as padding. The implementation checks the combined context and query size against a one-million-row limit. Group prediction pooling and query-group aggregates are disabled.

## Runtime

The system constructs features in memory on a task-by-task basis. The harness timing includes inner fitting, blend selection, outer refitting, and prediction. A GPU is required for the local TabPFN components. On large datasets, feature extraction also requires sufficient host memory to hold the censored relational tables and the current task's dense features. The procedure runs the whole selected portfolio because an arbitrary interruption can leave an incomplete blend. No precomputed feature matrices are required.
