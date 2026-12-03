# Ma et al. comparison

Source: Ma et al., *Multi-objective performance optimization for picker-to-parts*
(the supplied PDF), and the authors' [published instance archive](https://github.com/mzq11302/Multiobj_pick-to-parts_Optimiz_EJOR).

The instance loader lives in `ware_ops_pipes.data_loaders.ma`. `run.py` uses
the normal CoSy synthesis, pipeline, and ranking flow. The Ma feasibility
checks live in this experiment's `MaRankingEvaluator`; the shared result
aggregation computes only generally useful schedule KPIs. The algorithms
remain ordinary item assignment, batching, routing, and scheduling algorithms.

## Objective and assumptions

The paper's comprehensive objective (equation 2, weights all one in the
experiments) is **total picking time + makespan + total tardiness**. The first
term is the sum of batch processing times; makespan is the last picker finish;
and each order's tardiness is `max(0, its batch finish - due date)`. The
pipeline's `comprehensive` metric implements this expression. The general
summary also exposes distance, total time, makespan, total tardiness, mean
tardiness, and on-time percentage. The reference audit exposes the same KPIs.

The archive provides demands, per-location stock, due dates, distances, and
four MAT route records per configuration. It omits the per-picker speeds and
pick times, setup time, and explicit cart capacity. The loader therefore
requires these inputs. The audit uses a **provisional** 120-second setup,
picker speeds evenly spaced over 0.4–1.2 m/s, pick times evenly spaced over
12–5 seconds/unit, and the smallest cart capacity that can hold the stated
number of orders in the stated number of batches. The paper's Table 4 gives
the picker ranges and cart-capacity options; its 120-second setup occurs in an
introductory example and does not establish the archived instances' setup.
None of these choices is asserted to be the authors' configuration.

## Released solution audit

Run `python -m experiments.ma.audit_archive ARCHIVE_ROOT --output
experiments/output/ma/archive_audit.csv` from this repository. The audit
checks batch count, exact order coverage, assumed cart capacity, picker IDs,
contiguous per-picker sequence, depot start/end, distinct route locations,
and the existence of an **integer** pick allocation that exactly meets each
batch's demand, respects shared location stock, and picks at least one unit
at each visited location (paper constraints 7–20). It then recomputes KPIs
under the explicitly assumed picker profiles. Since the MAT records contain
no pick quantities, the allocation is an existence proof, not a reconstruction
of the authors' choices.

On the published archive, 128 records across 32 configurations yielded 77
feasible records, 26 whose visited stock cannot meet batch demand, 21 with a
route stop at which no positive pick can be assigned, two with noncontiguous
picker sequences, and two missing batch membership in their MAT structures.
The last two cannot be audited for feasibility. These counts use the minimal
capacity assumption; a larger actual cart cannot cure a stock, route, or
sequence failure. The detailed row-level evidence is in the generated CSV.

For example, the general-demand, 5-location/15-order/15-SKU case with three
batches and three pickers has four structurally feasible released records.
With the provisional profile, their respective objective-specific results
are 820.83 s picking time, 364.00 s makespan, 1470.00 s tardiness, and
2734.33 s comprehensive. The paper's Tables K.1–K.4 report 934.38, 324.00,
1711.14, and 3075.90 as the minimum over ten runs for those four objectives.
These are not a like-for-like numerical reproduction: the archived picker
parameters are absent, and a released record is not guaranteed to be the
paper's minimum run. A single shared change to setup cannot align even the
first two numbers: raising setup to increase picking time would also increase
makespan, whereas the audited makespan already exceeds the published one.
The paper's tables are benchmarks to investigate, not ground truth for
reverse-engineering missing inputs from one score.

As a parameter-identifiability probe for that valid three-picker case, fitting
the four released records to the four K.1–K.4 minima gives multiple different
parameter sets within Table 4's picker ranges. For example, picker speeds
`(0.401, 0.550, 0.769)` m/s, pick times `(9.901, 8.363, 8.622)` s/unit, and
setup `113.525` s fit all four rounded targets; so do speeds
`(0.436, 0.670, 0.686)`, pick times `(10.598, 9.600, 8.830)`, and setup
`105.130` s. The optimization has seven unknowns but only four target scores;
both fits are **post hoc**, not recovered experimental parameters. The paper
reports minima over ten runs, so there is also no assurance that these MAT
records are the exact runs underlying those minima. This probe demonstrates
why matching a score cannot establish reproduction of the published setup.

## Pipeline comparison

Pass the same explicit picker profiles, setup, and capacity to `run.py`, then
compare its valid ranked summaries to the feasible released rows in the
archive audit CSV. All KPI comparisons must use that common profile; invalid
or incomplete released records are excluded. The route validator rejects
pipeline candidates that omit picks, repeat locations, exceed stock, overlap
picker jobs, or violate the paper's batch/order constraints. The normal
pipeline retains its algorithm identities and stage artifacts.

For the general-demand, 5-location/10-order/10-SKU case with five batches and
two pickers, the released comprehensive record passes the feasibility audit.
Under the provisional setup of 120 s, capacity of two orders, and profiles
`(0.4 m/s, 12 s/unit)` and `(1.2 m/s, 5 s/unit)`, it has distance 76,
total time 1032.33 s, makespan 579.00 s, tardiness 1553.67 s, on-time rate
20%, and comprehensive score 3165.00. A clean CoSy run synthesizes 16
pipelines, of which 12 pass Ma validation. Its best valid pipeline
(`GIA + DueDateBatching + NearestNeighbourhoodRouting + EDDScheduling`) has
distance 78, total time 974.33 s, makespan 498.33 s, tardiness 1411.67 s,
on-time rate 10%, and score 2884.33. This compares two feasible solutions
under the same assumed inputs. It does not imply a comparison to the paper's
published minimum, which used undisclosed inputs.

The runner's instance ID includes the demand family and source-path digest.
The published unit and general instances reuse directory names, so this
prevents their pipeline artifacts and cache entries from colliding.

