# Enlarging the pipeline search space and instance base for BO

Research note, 2026-12-10. Scope: (1) what `ware_ops_algos` offers vs. what `ware_ops_pipes` exposes, (2) literature on algorithms worth adding, (3) public instance sets, (4) ranked recommendations.

Basis: the installed package `ware_ops_algos 0.2.0` (git `4e697c4`, in `.venv`), the newer sibling checkout `../ware_ops_algos` (`57fada7`, adds online/stochastic components), the legacy `../warehouse_algos`, `experiments/evaluation/benchmark-results.parquet`, and web search. Citations marked **(nv)** are from memory and were not web-verified this session.

---

## 0. Two findings from the existing results

- **Many winners are ties, so the winner counts overstate heterogeneity.** Share of instances where more than one pipeline reaches the best distance (within 1e-6 relative):

  | Set | Instances | Orders | Instances with >1 best pipeline | Median # best pipelines | CPU s per instance (all pipelines) |
  |---|---|---|---|---|---|
  | HennWaescherUniform | 197 | 20-100 | 50% | 2 | 31 |
  | HennWaescherClassBased | 199 | 20-100 | 51% | 2 | 25 |
  | MuterOencan | 163 | 20-100 | 56% | 2 | 15 |
  | BahceciOencan | 192 | **8-12** | **80%** | **4** | 0.3 |
  | SPRP-SS | 198 | 1 | 78% | 2 | <0.1 |
  | SPRP | 194 | 1 | 68% | 2 | <0.1 |
  | FoodmartData (2 blocks) | 125 | 5-100 | 27% | 1 | 5 |
  | KrisSmallDataCorrected | 163 | 6-18 | 77% | 6 | 0.2 |

  The "17 distinct winners" on SPRP-SS and "16" on Bahceci come partly from tie-breaking. Bahceci (8-12 orders) and SPRP (one order each, where RR is exact) are too easy to show BO's value. FoodmartData is the most genuinely heterogeneous set today, because RR cannot run there (n_blocks = 2) and the winner switches between LS-NN, CW-NN and seed batching.
- **`configured_routing_constraint`** (`templates/cosy_template.py:729`) forces the outer router to match the router a savings or LS batcher evaluates with internally. That is why CW and LS add only 3 + 2 pipelines instead of a 6x6 cross product. It is also the cheapest place to grow the space (see R1).

---

## 1. Algorithm inventory (`ware_ops_algos` -> `ware_ops_pipes`)

Legend: **Reg** = registered in `component_registry.py` (static, or generated from a card via `CARD_COMPONENTS`). **Card** = has a YAML algorithm card. **Unreg** = the class exists but has no card and/or no component.

### 1.1 Item assignment

| Class (card name) | Tunable ctor params | Storage / layout | Status |
|---|---|---|---|
| `GreedyItemAssignment` (GreedyIA) | none | any | Reg |
| `NearestNeighborItemAssignment` (NNIA) | `start_node` | scattered | Reg |
| `MinMinItemAssignment` (MinMinIA), `MinMaxItemAssignment` (MinMaxIA) (Weidinger 2018) | `start_node` | scattered, n_blocks = 1 | Reg |
| `SinglePositionItemAssignment` (SinglePosIA) | `routing_class` (**hard-wired to RR** in `assigners.py`) | scattered, n_blocks = 1 | Reg. Inner router is a free parameter but is not exposed |

### 1.2 Batching

| Class (card) | Tunable params | Status / exposure |
|---|---|---|
| `FifoBatching`, `OrderNrFifoBatching`, `DueDateBatching` | none (next-fit by key) | Reg |
| `RandomBatching` | `seed` (default 44) | Reg, seed not exposed |
| `ClarkAndWrightBatching` (ClarkAndWright + configs CW-NN/RR/SShape) | `routing_class` (+kwargs), `time_limit` | Card-generated (`SavingsBatchingComponent`); `time_limit` = global `PipelineParams.time_limit_sec` |
| `SeedBatching` (SeedBatching + 2 configs) | `seed_criterion` in {RANDOM(seed), MOST_POSITIONS, FEWEST_POSITIONS, CLOSEST_TO_DEPOT}; `similarity_measure` in {SHARED_ARTICLES, MIN_DISTANCE} | Card-generated; **only 2 of 8 combos configured**. The card declares only CLOSEST_TO_DEPOT; the component passes `distance_matrix, start_node` to every criterion, which would break the RANDOM/MOST/FEWEST constructors |
| `LocalSearchBatching` (LSBatching + 9 configs) | `routing_class`, `start_batching_class` (+kwargs), `neighborhood_classes` (SHIFT, SWAP; the order matters), `time_limit` (default 120) | Card-generated; neighbourhoods **hard-coded** `[SHIFT, SWAP]`; time limit global. First-improvement VND descent, no perturbation. Only NN-based LS configs appear in the results; `LSBatchingNNRand` (Random start) is in old results but not in the current `configs.yaml` |
| `ExactCombinedBatchingRouting` (CombinedBatchingRoutingAssigning) | `time_limit` (Gurobi) | Reg; card requires `dimensions_type = items`, `n_boxes = 1`; no results in the parquet |
| sibling only: `FirstFitFifoBatching`, `IncumbentStartBatching(router)` | `routing_class` | Card in sibling, not in the installed version |
| legacy `warehouse_algos`: **`IteratedLocalSearchBatching`** (Henn et al. 2010 style), `LocalSearchBatchingFast` | `rearrangement_parameter` (0.3), `threshold_parameter` (0.01), `time_limit`, `start_batching_class`, `routing_class` | Not ported (old `capacity` API) |

### 1.3 Routing

| Class (card) | Tunable params | Layout assumption | Status |
|---|---|---|---|
| `SShapeRouting`, `ReturnRouting`, `MidpointRouting`, `LargestGapRouting` | `fixed_depot` | Card `conventional`. Single-block logic based on `min/max_aisle_position`; on 2-block Foodmart they run, apparently by walking shortest paths, but they are not real multi-block variants (Midpoint and LG are only defined for 2 cross aisles) | Reg |
| `NearestNeighbourhoodRouting` | `fixed_depot` | any graph (distance matrix) | Reg |
| `RatliffRosenthalRouting` (Heßler & Irnich state graph) | none | single block, `n_blocks == 1`, exact | Reg |
| `RatliffRosenthalScatteredRouting` (RatliffRosenthalNF) | none (Gurobi, 1 thread) | single block, scattered, exact; joint IA + routing (`CombinedIAR`) | Card + component class (`rr_ss.py`), **not registered** |
| `ExactTSPRoutingDistance` (ExactSolving) | `big_m`, `set_time_limit` (300) | any graph (Gurobi MIP) | Card + component (`exact_algo.py`), **not registered** |
| `ExactTSPRoutingTime`, `...WithWeightPrecedence`, `...MaxCompletionTime` | `big_m`, time limit, `articles` | any graph | Unreg, no card |
| `UShapeRouting` | — | ladder layouts only | Unreg |
| `PickListRouting` | — | visits picks in list order (baseline) | Unreg |
| `ExactTSPBatchingAndRoutingDistance` / `...MaxCompletionTime`, `ExactBatchingAndRouting(objective=distance/makespan/delay/tardiness)` | `big_m`, `objective`, time limit | any graph (Gurobi) | Unreg; small instances only |
| sibling only: `WalkOrWaitSShape`, `ReroutableSShape`, patrol/positioning | — | online / dynamic | out of scope for static BO |

### 1.4 Scheduling (1..m pickers, earliest-free assignment)

| Class | Params | Status |
|---|---|---|
| `EDDScheduling`, `SPTScheduling`, `LPTScheduling` | none | Reg (cards; the SPT card's `component_name` reads `SPTScheduling`, which is harmless) |
| **`ERDScheduling`, `FIFOScheduling`, `MSScheduling` (min slack), `MDDScheduling` (modified due date), `EDDThenSPTScheduling`** | none | **Implemented in the installed package, no cards, not registered.** Cost to add: one card each and a 3-line component |
| sibling only: `SAVScheduling(router)` (Henn), `FIFOScheduler` card | `routing_class` | sibling |

### 1.5 How cards express parameters, and the cost of exposing a grid

- A card declares `configuration:` options of two kinds: **component options** (`problem_type: routing`, resolved to another card's `class_name`) and **value options** (`values: {V: {requirements: ...}}`, each value can carry extra requirements). `configs.yaml` lists named configurations `{name, base, configuration}`, and `resolve_configuration` turns each into a fully specified card. `build_component_registry` maps a card whose `class_name` is in `CARD_COMPONENTS` to a generated subclass named after the card (`make_card_component`).
- The sibling repo already uses **string-valued numeric grids** (`OrderCountWaiting{1..4}: {min_orders: "1"}`), so numeric parameters (time limits, ILS rearrangement) fit the same mechanism.
- Exposing a grid needs (i) the value option in the base card, (ii) configurations in `configs.yaml`, and (iii) the component reading `self.implementation[...]` instead of a hard-coded value, plus the option in `config_fingerprint_payload`. `LocalSearchBatchingComponent` already fingerprints the whole `implementation` dict; Savings and Seed list their keys explicitly.
- Pain point: `configs.yaml` is enumerated by hand. For grids above about 20 entries, add a small cartesian-product expansion (`grid:` key) in `load_configurations`, or generate the YAML.
- A new algorithm family costs one `CARD_COMPONENTS` entry and about 30 lines of component code. Simple fixed algorithms go in `_STATIC_COMPONENTS`.
- Minor: `data_cards/muter_oencan.yaml` has `name: BahceciOencan` (copy-paste error).

---

## 2. Literature: algorithm families worth adding

Selection criteria: (a) known to win on different instance types than the current winners, (b) real tunable parameters, (c) modest implementation effort.

### 2.1 Order batching (metaheuristics with parameters)

| Family | Key refs | Why it matters | Params | Effort |
|---|---|---|---|---|
| **ILS** and **RBAS** (rank-based ant system) | Henn, Koch, Doerner, Strauss, Wäscher 2010, *BuR* 3:82-105 ([instances](https://www.mansci.ovgu.de/Forschungsmaterialien/Materialien/2012+_+II_-p-392.html)) | Ranking of ILS vs RBAS vs savings shifts with #orders and capacity. A legacy ILS port already exists in `warehouse_algos` | rearrangement %, threshold, start solution, time limit | **S** (port) |
| **Tabu search / ABHC** (attribute-based hill climber) | Henn & Wäscher 2012, *EJOR* 222(3):484-494 ([RePEc](https://ideas.repec.org/a/eee/ejores/v222y2012i3p484-494.html)) | Beat ILS/RBAS on the HW instances; ABHC has nearly no parameters and TS has a tenure | tenure, neighbourhood (swap/shift), time | S-M |
| **ALNS/TS hybrid** | Žulj, Kramer & Schneider 2018, *EJOR* 264(2):653-664 ([RePEc](https://ideas.repec.org/a/eee/ejores/v264y2018i2p653-664.html)) | State of the art for large instances (up to 600 orders); the advantage grows with size, so the winner should flip with #orders | destroy/repair set, removal %, weights, tabu tenure, time | M |
| **VNS / VND variants** | Menéndez, Pardo et al. 2017, *C&OR* 78 **(nv)**; Öncan 2015, *EJOR* 243(1), ILS with tabu thresholding **(nv)** | Many neighbourhood orderings give natural categorical parameters | shaking k, neighbourhood order | S (extends `LocalSearchBatching`) |
| **ILS with integrated (exact/advanced) routing**, multi-block | Scholz & Wäscher 2017, *CEJOR* 25(2):491-520 ([doi](https://link.springer.com/10.1007/s10100-017-0467-x)) | Shows that the batching winner depends on the inner router in multi-block layouts. This is the argument for decoupling the inner and outer router | inner router, perturbation | S, given the ILS port |
| Exact BPC (reference only) | Muter & Öncan 2015, *IIE Trans* 47(7) ([RePEc](https://ideas.repec.org/a/taf/uiiexx/v47y2015i7p728-738.html)); Wahlen & Gschwind 2023, *Transp. Sci.* 57(3) ([RePEc](https://ideas.repec.org/a/inm/ortrsc/v57y2023i3p756-777.html)); Wahlen 2025 multi-block, *EJOR* (doi 10.1016/j.ejor.2025.08.055) | Gives optimal or near-optimal references to compute gaps; not a component | — | L |
| Review | Pardo, Gil-Borrás, Alonso-Ayuso, Duarte 2024, *EJOR* 313(1) ([RePEc](https://ideas.repec.org/a/eee/ejores/v313y2024i1p1-24.html)) | Taxonomy; use it to position the space | — | — |

### 2.2 Picker routing (multi-block and general graphs, where RR does not apply)

| Family | Key refs | Why | Params | Effort |
|---|---|---|---|---|
| **LKH on the shortest-path matrix** (Steiner TSP to TSP) | Theys, Bräysy, Dullaert, Raa 2010, *EJOR* 200(3):755-763 ([RePEc](https://ideas.repec.org/a/eee/ejores/v200y2010i3p755-763.html)); Python: [`elkai`](https://github.com/fikisipi/elkai) (LKH-3, pip wheel) | Up to 47% better than construction heuristics on multi-block layouts; any graph | runs, max trials, time | **S** (the distance matrix exists) |
| **Combined / Combined+**, aisle-by-aisle, multi-block S-shape and largest gap | Roodbergen & de Koster 2001, *IJPR* 39(9):1865-1883 ([repub](https://repub.eur.nl/pub/11855)) | Combined+ is the best simple heuristic for more than 2 cross aisles. It would compete with NN on Foodmart and Kris, where NN now wins almost everything | — (rule variants are categorical) | M |
| **Exact 2-block DP, arbitrary start/end** + S*-shape | Masae, Glock & Vichitkunakorn 2020, *IJPR* 58(17):5337-5358 ([RePEc](https://ideas.repec.org/a/taf/tprsxx/v58y2020i17p5337-5358.html)); review: Masae, Glock & Grosse 2020, *IJPE* 224 ([RePEc](https://ideas.repec.org/a/eee/proeco/v224y2020ics0925527319304050.html)) | An "RR for 2 blocks" (Foodmart and the MAL files are 2-block) | — | M-L |
| General DP / MIP for any number of cross aisles | Pansart, Catusse & Cambazard 2018, *C&OR* 100:117-127 ([arXiv](https://arxiv.org/abs/1703.00699)); Scholz, Henn, Stuhlmann, Wäscher 2016, *EJOR* 253(1) ([RePEc](https://ideas.repec.org/a/eee/ejores/v253y2016i1p68-84.html)); Goeke & Schneider 2021, *IJOC* 33(2) ([arXiv](https://arxiv.org/abs/1909.13344)) | Exact references; Goeke & Schneider also cover scattered storage and decoupled picker/cart | solver time limit | L (alternative: register `ExactSolving` with a time-limit grid) |
| Scattered storage routing | Heßler & Irnich 2024, *IJOC* 36(6) ([RePEc](https://ideas.repec.org/a/inm/orijoc/v36y2024i6p1417-1435.html)); Weidinger 2018, *C&OR* 95:139-150; Weidinger, Boysen & Schneider 2019, *EJOR* 274(2) ([RePEc](https://ideas.repec.org/a/eee/ejores/v274y2019i2p501-515.html)); Wildt, Weidinger & Boysen 2025, *OR Spectrum* 47(1) (TSP transformations + LKH near-optimal in <1 s) | Registering `RatliffRosenthalNF` and adding LKH on the generalised-TSP transformation gives the SPRP-SS set real exact-vs-heuristic trade-offs | — / LKH params | S (register) / M |
| Mixed policy (midpoint + return) | Bahçeci & Öncan 2022, *IJPR* 60(19) ([RePEc](https://ideas.repec.org/a/taf/tprsxx/v60y2022i19p5892-5911.html)) | Cheap extra heuristic, matching the Bahceci set | — | S |

### 2.3 Batch sequencing / scheduling, and integrated problems with due dates

| Family | Key refs | Why | Effort |
|---|---|---|---|
| ILS / ABHC for **batching + sequencing, total tardiness** | Henn & Schmid 2013, *C&IE* 66(2):338-351 ([RePEc WP](https://ideas.repec.org/p/mag/wpaper/110011.html)) | Under tardiness the winner depends on due-date tightness and load. This is the most direct heterogeneity driver | M |
| **VND for batching + assignment + sequencing + routing, multiple pickers, due dates** | Scholz, Schubert & Wäscher 2017, *EJOR* 263(2):461-478 ([RePEc](https://ideas.repec.org/a/eee/ejores/v263y2017i2p461-478.html)) | Integrated; shows that routing choice changes tardiness | M-L |
| LNS for the integrated batching-routing-scheduling problem (IBRSP), static and dynamic | van Gils, Caris, Ramaekers, Braekers 2019, *EJOR* 277(3) **(nv)**; D'Haen, Braekers & Ramaekers 2023, *IJPR* 61(10):3205-3226 ([RePEc](https://ideas.repec.org/a/taf/tprsxx/v61y2023i10p3205-3226.html)) | Likely the provenance of the Kris/IBRSP instances (setup time, multiple pickers) | M-L |
| Priority rules (ERD, MS, MDD, EDD-then-SPT, ATC) | standard scheduling rules | **Already implemented**, just unregistered | **XS** |
| Online batching (time-window, variable time window) | Henn 2012, *C&OR* 39(11):2549-2563 ([RePEc WP](https://ideas.repec.org/p/mag/wpaper/09034.html)); Gil-Borrás et al. 2020, *J. Glob. Optim.* 78(2) ([RePEc](https://ideas.repec.org/a/spr/jglopt/v78y2020i2d10.1007_s10898-020-00910-2.html)) | Window length is a continuous parameter, but evaluation needs simulation (sibling `waiting` and admission modules) | M (later) |
| Picker blocking / narrow aisles | Hong, Johnson & Peters 2012, *EJOR* 221(3) **(nv)**; Hahn & Scholz 2017, OVGU WP ([instances](https://www.mansci.ovgu.de/Forschungsmaterialien/Materialien/2017+_+I_-p-632.html)) | Makes the evaluation simulation-based and costly. Good for BO, but a different objective | L |
| Interaction delays, returns | Schrotenboer et al. 2017, *IJPR* 55(21) ([RePEc](https://ideas.repec.org/a/taf/tprsxx/v55y2017i21p6394-6406.html)) | Niche | L |

---

## 3. Instance sets

| Set | Layout | Size | Objective | Availability | Value for BO |
|---|---|---|---|---|---|
| **MAL `instances_ord{200,500,1000,2000}_fsd10_MAL.txt`** (untracked in `data/instances/`) | Foodmart warehouse, **2 blocks** (3 cross aisles), 8 aisles, 282-289 locations, depot at (2.5, -1) | **200 / 500 / 1000 / 2000 orders**; 855 / 2151 / 4205 / 8350 order lines (about 4 lines per order); trolley K = 8 boxes x B = 40, mixed boxes allowed | distance | Local. Same `//NbBoxesTrolley` format as `FoodmartData/*_MAL.txt` (so `FoodmartLoader` should parse them). Orders very likely come from the Valle/Beasley/da Cunha large-instance archive (Δ = 10 days, "fsd10"), converted to the Briant et al. 2020 box format **(provenance inferred, not verified)** | Per-evaluation cost explodes: CW evaluates O(n²) order pairs with one routing call each (about 2e6 at n = 2000), and LS cost grows with n. At this size exhaustive search over even about 35 pipelines is no longer affordable, and metaheuristic (LS/ILS/ALNS) vs constructive winners should switch with n. **Highest-value set already on disk** |
| Valle, Beasley & da Cunha (Foodmart orders) | 1- and 2-block, 8 or 16 aisles, 1560 SKUs; Perl generator | O = 5-75 (orders.tar.gz), **50-5000** (largeInstances.tar.gz) | distance | [UFMG page](https://homepages.dcc.ufmg.br/~arbex/orderpicking.html) (verified). Some links on the page look wrong (16-aisle files point to 8-aisle paths) | Same layout family in 1-block and 2-block with 8 or 16 aisles: a controlled layout factor that flips RR availability and router winners |
| Briant et al. 2020 | as above | as above | distance | Paper: *EJOR* 285(2) ([HAL](https://hal.archives-ouvertes.fr/hal-02078547)); instance download not confirmed | Box-capacity variant |
| **Scholz 2016 "SPRP multiple blocks"** | **arbitrary #blocks** (multi-block rectangular) | routing only, single orders | distance | [OVGU zip](https://www.mansci.ovgu.de/mansci_media/forschung/2016_iii/Instances+SPRP+multiple+blocks.zip) (verified page) | RR inapplicable; separates NN / LKH / Combined+ / ExactSolving. Routing-only (as SPRP is now), but with real heuristic gaps |
| Scholz et al. 2016 SPRP (single block) | 1 block | single orders | distance | [OVGU zip](https://www.mansci.ovgu.de/mansci_media/forschung/2016/Instances+SPRP.zip) | Probably what `data/instances/SPRP` already is |
| Henn et al. 2010 / Henn & Wäscher 2012 | 1 block, 10 aisles, 2 depot positions, uniform / class-based | 20-100 orders (some up to 200 in later papers) | distance | [OVGU zip](https://www.mansci.ovgu.de/mansci_media/forschung/2012_ii/Instances+Henn+et+al+%282010%29_+Henn+_+W%C3%A4scher+%282012%29-p-1342.zip) | = current HennWaescher sets; one pipeline dominates |
| Žulj, Kramer & Schneider 2018 large OBP | 1 block (HW-like) | **up to 600 orders** | distance | Described in the paper / Žulj's thesis ([tuprints](https://tuprints.ulb.tu-darmstadt.de/11836)); public download **not verified** | Scales HW to sizes where ALNS beats savings |
| Muter & Öncan 2015; Bahçeci & Öncan 2022 | 1 block, 10 aisles; several routing policies and storage policies (Store1...) | 20-100; 8-20 | distance | Local copies; original download not verified | Bahceci too small (80% ties) |
| Kris / IBRSP (`KrisSmallDataCorrected`, `KrisLargeData`) | 2 blocks, large (about 800 locations), **4 pickers, setup 1800, pick time 100, due dates** | 6-18 orders (small); large set not yet benchmarked | distance; tardiness possible | Local; probably the UHasselt IBRSP line (van Gils et al. 2019 / D'Haen et al. 2023), **not verified** | With a **tardiness objective** and the 8 scheduling rules, scheduling becomes a real stage. Run `KrisLargeData` |
| IOPVRP (`data/instances/IOPVRP`, 16 sets x 10) | — | "LargeProblems" | picking + vehicle routing | Local; UHasselt IOPVRP line (Moons et al.) **(nv)** | Currently unused; outside the pipeline's scope |
| **Zalando batching-benchmarks** | **mixed shelves / scattered**, very large zoned grid (rows/aisles -50..50) | small/medium/large x 5; large about 155 MB `warehouse_items.json` | distance; selection + allocation + batching | [GitHub](https://github.com/zalandoresearch/batching-benchmarks), local copy `../batching-benchmarks/instances.zip` (87 MB zip, about 1 GB unzipped); paper [arXiv 2401.04563](https://arxiv.org/abs/2401.04563) | Real e-commerce scale with scattered storage: item assignment × batching interactions and expensive evaluations. Needs a loader and order-selection semantics (**L**) |
| Oxenstierna OBP instances | **arbitrary layouts with obstacles** (Conventional, NR1, NR2, SingleRack, TwelveRacks, ...) | 257 instances, modified TSPLIB | distance | [GitHub](https://github.com/johanoxenstierna/OBP_instances) (verified) | General graphs: aisle-based heuristics do not apply, so the space shifts to NN / LKH / exact. Strongly different winners |
| Pansart et al. 2018 / Goeke & Schneider 2021 / Heßler & Irnich 2024 | general rectilinear; classical + modern; scattered | routing | distance | Via arXiv papers / INFORMS JoC supplements; downloads **not verified** | Routing benchmarks |
| Gademann & van de Velde 2005; Masae et al.; Schrotenboer et al.; Weidinger | — | — | — | No public instance download found or verified | — |

---

## 4. Recommendations (ranked by value for "BO over pipelines is worth it")

Effects are given for HW-like single-block instances unless stated: (i) space size, (ii) per-evaluation cost, (iii) heterogeneity of winners.

| # | Addition | Effort | (i) space | (ii) cost / eval | (iii) heterogeneity | Supported by card machinery? |
|---|---|---|---|---|---|---|
| **R1** | **Parameter grids on the existing configurable families.** (a) Decouple the *evaluation* router from the *execution* router: allow any outer router after CW/LS (relax `configured_routing_constraint` or add an explicit `eval_routing_class` option). (b) LS: neighbourhood set/order {SHIFT+SWAP, SWAP+SHIFT, SHIFT}, start in {FiFo, OrderNr, Random, Seed×k, CW}, time limit {2, 10, 60 s} as value options. (c) Seed: full 4×2 criteria × similarity (fix ctor kwargs as already done for similarity). (d) expose SinglePosIA's inner router | **1-2 days** | 35 -> **about 400-900** (CW 6×6 = 36; LS 3 inner × 5 starts × 3 nbh × 3 TL × 6 outer = 810; Seed 8×6) | LS configs cost up to their time limit, so a full sweep takes hours per instance | Medium. Creates real cost/quality trade-offs (cheap inner S-shape + RR outer vs. CW-RR), and gives the tree kernel shared sub-structures (inner router, start solution) to exploit | **Yes.** Value options + `configs.yaml`; about 30 lines in `card_configured.py`; add a grid expander to avoid hand-written YAML |
| **R2** | **Run on the MAL ord200-2000 files (and Valle large 50-5000)** | 0.5 day (loader exists; check memory/time) | same | **10-1000×** (CW O(n²) routing calls; LS scales superlinearly) | High expected. Constructive vs. LS/metaheuristic winners should flip with n; 2-block, so NN/S-shape vs. new multi-block routers compete | n/a (data). Add a data card variant if K/B box semantics need `n_boxes` |
| **R3** | **ILS / ABHC / TS batching** (port `warehouse_algos.IteratedLocalSearchBatching`; ABHC per Henn & Wäscher 2012) as a new `CARD_COMPONENTS` family | 2-3 days | + about 300-500 (inner router × start × rearrangement {0.1, 0.3, 0.5} × threshold {0, 0.01, 0.05} × outer) | anytime: time-limit-bound | High on large instances (Henn et al. 2010, Žulj et al. 2018 show method ranking depends on n and capacity); continuous parameters justify a GP surrogate | Yes. Same pattern as `LocalSearchBatchingComponent` |
| **R4** | **General-graph / multi-block routers:** LKH via `elkai` on `distance_matrix` (params: runs, max_trials); register `ExactSolving` with a time-limit grid; then Combined+ (Roodbergen & de Koster 2001) | LKH 0.5-1 day; register 0.5 day; Combined+ 2-3 days | ×1.3-1.5 on outer router, and more again as inner routers in R1/R3 | LKH ms-s; Gurobi up to the limit | High on Foodmart / MAL / Kris / Scholz multi-block / Oxenstierna, where RR is unavailable and NN wins about 90% today | Yes (static component or value options for LKH params; layout requirement `type: any`) |
| **R5** | **Due-date setting:** register ERD/FIFO/MS/MDD/EDD-then-SPT (already implemented), use a tardiness objective (`ResultAggregationDueDate`) on Kris (small + **large**), and add due-date-aware batching (EDD-seed, slack-weighted savings; Henn & Schmid 2013) | Rules: **0.5 day**; batching: 2-3 days | ×8/3 on the scheduling stage | low | High: the scheduling winner depends on due-date tightness and load, so it varies by instance | Yes (cards + 3-line components) |
| **R6** | **Evaluation hygiene (no code in algorithms):** count winners tie-aware (best within ε); drop Bahceci/SPRP from the BO showcase; also report a cost-aware objective (distance + λ·CPU, or distance under a fixed CPU budget), which on its own makes cheap pipelines win small instances and metaheuristics win large ones | 0.5 day | — | — | Reveals true heterogeneity; prevents "reuse best-known" from winning by default | n/a |

**Suggested order:** R6 + R1 + R5 rules (about 3 days, mostly YAML and small component changes) -> R2 (expensive instances, so exhaustive search becomes unaffordable) -> R4 LKH -> R3 ILS/ABHC. Expected end state: about 10³ pipelines per instance, evaluations from seconds to minutes, and winners that vary with instance size, layout (1 vs 2 blocks vs general), storage (dedicated vs scattered) and due-date tightness. That is the regime where BO with warm start across instances is clearly better than both exhaustive search and "reuse the best-known pipeline".

**Caveats.** The space growth in R1 is mostly additive (inner/outer/start/time are close to separable). Without R2 and R6 a static-best baseline may still win on HW. The tree kernel should encode parameter values as node labels (see the root-label fix noted in the Dec 2026 BO diagnosis) so that configurations share statistical strength.
