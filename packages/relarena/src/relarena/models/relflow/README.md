# Schema derivation

Set `config["schema_version"] = 3` to use Ordinal targets with the original
input schema. The adapter accepts these versions for every size tier.

| Version | Input fields | Regression target |
|---|---|---|
| 1 (default) | Calendar parts and numeric ages from the relational profiler | Number |
| 2 | V1 inputs with the Duration changes described below | Ordinal for integral fitting labels, otherwise Number |
| 3 | V1 inputs, including all numeric ages | Ordinal for integral fitting labels, otherwise Number |

## Target inference in V2 and V3

The adapter selects the target kind once from the task type and the labels
supplied to `fit`. Binary tasks produce Boolean probabilities. A regression
target uses Ordinal when every fitting label is present, finite, exactly
integral, and within `[-2**53, 2**53]`. Other regression targets use Number.
The fitted structure stores that choice. Ordinal labels use Arrow Int64,
preserving gaps and supporting unseen integer ranks. Ordinal uses the recipe's
numeric objective and rounds at prediction time.

## Duration fields in V2

Temporal fields use each branch's declared ordering clock,
each numeric age's corresponding datetime, and the actual branch ancestry.
Joined datetimes never turn an untimed relationship into a timed collection.
All Duration fields use days and remain signed.

| Tier | Existing anchor ages | Additional Duration fields |
|---|---|---|
| SMALL / MEDIUM | Replace with datetime-to-anchor Duration under the existing name | Each other local datetime to the row clock; row clock to the nearest timed ancestor (root fallback); one row-clock delta per timed collection |
| LARGE | Keep numeric ages unchanged | Each other local datetime to the row clock; one row-clock delta per timed collection; no ancestor queries |

Endpoint pairs are deduplicated without reverse copies. Generated names reserve
all existing leaves and branches. Existing fields, branch options and calendar
parts are preserved. Recency metadata is explicit rather than inferred from an
`_age_days` suffix. Delta uses the preceding materialized record before relflow
Branch cropping; the existing SQL candidate-pool limit still applies.

V2 requires a relflow SDK supporting `Duration(delta=True)`. V3 requires
`Ordinal`. Either version also requires ensemble support when the recipe
requests ensemble heads.

The temporal and target tests cover inference, Arrow materialization, null and
ancestor geometry, original predecessors across cropping, recipe propagation,
and a tiny real CPU fit followed by target-free prediction.
