# ForgeDB VEC-1 — Implementation Documentation

**Component:** VEC — Vector Search

**Issue:** [#85 — Vector search: find the nearest vectors](https://github.com/Q-FIS/ForgeDB/issues/85)

**Contributor:** Vedant (`vdnt12`)

**Implementation file:** `src/vec/flat_index.cpp`

**Contract:** `include/forge/vector_index.hpp`

**Contract tests:** `tests/contract/vec/flat_index_test.cpp`

**Status:** VEC-1 implementation built and tested in the contributor's Ubuntu environment; review items remain before PR submission.


---

## 1. Purpose

This document explains the implementation currently present in `src/vec/flat_index.cpp`. It describes the architecture, data representation, helper functions, insertion and search algorithms, comparator semantics, complexity, tests, and known scope limitations.

The component receives vectors generated elsewhere (for example, by the ML wing's embedding model). It does not generate embeddings. It stores those vectors and retrieves the rows with the highest cosine similarity to a supplied query.

## 2. Files and ownership boundaries

| Path | Role | VEC-1 action |
|---|---|---|
| `include/forge/vector_index.hpp` | Public abstract interface and factory declaration | Read; do not modify without lead approval |
| `include/forge/types.hpp` | Shared `Row`, `ScoredRow`, and `better()` definitions | Read; lead-owned shared contract |
| `include/forge/executor.hpp` | Executor abstraction | Read; parallel-search dependency for later work |
| `src/vec/stub_flat_index.cpp` | Placeholder that suppresses VEC contract activation | Delete as specified by VEC-1 |
| `src/vec/flat_index.cpp` | Concrete flat-index implementation | Implement here |
| `tests/contract/vec/flat_index_test.cpp` | VEC-1 acceptance tests | Run; test file is marked lead-owned |

The public API is not redesigned by this implementation. The concrete class remains private to the `.cpp` file, while callers interact through `VectorIndex` and `std::unique_ptr<VectorIndex>`.

## 3. Architecture

The source file contains three logical parts:

1. An anonymous namespace with `normalise_vector()` and `BetterComparator`.
2. The concrete `FlatIndex` class implementing `VectorIndex`.
3. The public factory function `make_flat_index()`.

The class inherits publicly from `VectorIndex` and implements `dim()`, `size()`, `add()`, and `search()`.

### 3.1 Internal state

| Member | Type | Meaning |
|---|---|---|
| `dim_` | `std::size_t` | Fixed number of dimensions per row |
| `data_` | `std::vector<float>` | All normalised embeddings stored row after row |
| `pool_` | `Executor*` | Non-owning executor pointer retained for future parallel-search integration; unused by the current VEC-1 search |

There is no separate row counter. Because every successfully inserted row contributes exactly `dim_` floats:

\[\text{size()} = \text{data\_.size()} / \text{dim\_}.\]

The constructor rejects `dim_ == 0`, so the division in `size()` is valid for every constructed object.

### 3.2 Flat storage and row addressing

For row `r`, its first float is located at:

```cpp
const std::size_t offset = r * dim_;
```

Element `i` in that row is `data_[offset + i]`. This satisfies the issue requirement to store all vectors in one `std::vector<float>`, rather than a nested vector of independent row allocations.

## 4. Helper: `normalise_vector()`

### Responsibility

Accept a read-only span of floats, validate its values, calculate the L2 magnitude using `double`, reject a zero vector, and return a new vector of normalised floats.

### Processing steps

1. Start `sum_squares` at `0.0` (`double`).
2. For each input float, check `std::isfinite(value)`. The current implementation rejects NaN and positive/negative infinity; this is an additional defensive policy beyond the explicit VEC-1 issue and should be confirmed with the lead.
3. Convert the float to `double` before multiplying it by itself.
4. Add the squared value to the double accumulator.
5. If the sum is zero, throw `std::invalid_argument` because the zero vector has no direction and cannot be normalised.
6. Calculate `sqrt(sum_squares)` in double precision.
7. Divide each original element by that magnitude in double precision, convert the result to float, and append it to a temporary vector.
8. Return the temporary normalised vector.

The temporary output means validation and normalisation do not alter the index's main `data_` storage.

### Why use `double` for the magnitude?

VEC-1 specifically warns that summing squares in float can lose precision. Converting each component to double before multiplication ensures the multiplication and accumulation take place in double precision. Persistent storage remains float to keep the embedding footprint lower.

## 5. Helper: `BetterComparator`

The shared `better(a, b)` predicate means that `a` should appear before `b` in final output:

1. A higher score is better.
2. If scores are equal, a smaller row ID is better.

`BetterComparator::operator()` delegates to this shared predicate instead of duplicating its rules.

The `std::priority_queue` comparator is intentionally used with this ordering so that the element at `top()` is the worst of the currently retained candidates. This is the desired behaviour for bounded Top-K selection: a newly seen candidate only needs to be compared with the current worst retained candidate.

After heap extraction, the result vector is explicitly sorted with `better()` to obtain best-first output.

## 6. `FlatIndex` construction and accessors

### Constructor

The constructor stores the supplied dimension and executor pointer. It throws `std::invalid_argument` when the dimension is zero.

`pool_` is non-owning. The current implementation does not dereference it. Its lifetime and exact use must be confirmed before adding parallel search.

### `dim()`

Returns `dim_`. Complexity: `O(1)`.

### `size()`

Returns `data_.size() / dim_`. Because every stored row contributes exactly `dim_` values and `dim_` cannot be zero, the calculation is constant time and avoids a second row-count field. Complexity: `O(1)`.

## 7. Insertion: `add()`

The function inserts a vector for a specific row ID.

### Validation and mutation order

1. Check that the supplied row equals the current `size()`; rows must be appended sequentially starting from row zero.
2. Check that the input span length equals `dim_`.
3. Call `normalise_vector()` to validate finite values, reject zero vectors, and prepare normalised float values in temporary storage.
4. Append the entire normalised row to `data_` using `std::vector::insert`.

### Exception behaviour

Invalid row, dimension, zero-vector, and non-finite-value errors occur before the main storage is modified. The temporary normalised vector separates preparation from insertion. With the standard allocator and `float` element type, vector insertion provides the normal vector exception guarantees; invalid-argument failures leave the prior index contents unchanged, matching the VEC-1 contract.

### Complexity

Normalisation reads each of the `D` input values once, so insertion is `O(D)` plus possible storage reallocation. Vector growth is amortised over repeated insertions.

## 8. Search: `search()`

### Inputs

- `query`: non-owning read-only span of floats.
- `k`: maximum number of results requested.
- `keep`: optional `RowFilter`; an empty function means all rows are accepted.

### Processing sequence

1. Check that the query length equals `dim_`.
2. Normalise the query using `normalise_vector()`. This also rejects zero and non-finite query values in the current implementation.
3. If `k == 0`, return an empty result. Because validation currently happens first, an invalid query still throws when `k == 0`; the contract tests exercise `k == 0` with a valid query. Confirm precedence with the lead if needed.
4. Create a priority queue of `ScoredRow` values using `BetterComparator`.
5. Visit every row index `r` from zero to `size() - 1`.
6. Convert `r` to the repository's `Row` type and call the filter if one was supplied. Skip a rejected row.
7. Calculate the flat-array offset `r * dim_`.
8. Calculate the dot product of the normalised query and the stored normalised row. The accumulator is `double`; each multiplication is promoted to double.
9. Clamp the score to `[-1, 1]` to protect against small floating-point overshoots.
10. Convert the score to the `float` field in `ScoredRow`.
11. Fill the heap until it contains `k` candidates. Once full, replace the heap's worst candidate only when the new candidate is better under `better()`.
12. Extract the heap into a result vector and sort it using `better()`.
13. Return the sorted results.

### Similarity calculation

Because both stored rows and the query are normalised:

\[\operatorname{cosine}(Q,V_r) = \widehat{Q} \cdot \widehat{V_r}.\]

The implementation performs no square-root operation for each stored row during the search.

### Top-K memory behaviour

The priority queue retains at most `min(k, eligible_rows)` candidates. It does not store a separate scored result for every row. A final result vector is allocated when the heap is extracted.

### Complexity

Let `N` be total rows, `D` be dimensions, and `E` be rows accepted by the filter. The scan/filter work is `O(N)`, similarity work is `O(ED)`, heap maintenance is bounded by `O(E log(min(k,E)+1))`, and final sorting is `O(R log R)` where `R = min(k,E)`. The usual simplified bound for small `k` and all rows eligible is `O(ND + N log k)`, plus final sorting of at most `k` results.

Additional working memory is `O(D + R)` for the normalised query and retained results, excluding the persistent index storage `O(ND)`.

## 9. Factory: `make_flat_index()`

The factory constructs `FlatIndex` and returns it as `std::unique_ptr<VectorIndex>`:

- The concrete implementation remains hidden from callers.
- The return type matches the public interface.
- Ownership is transferred to the returned unique pointer.
- A zero dimension is rejected by the constructor with `std::invalid_argument`.

## 10. Scope and Known Limitations

### Implemented in the current VEC-1 source

- Concrete `VectorIndex` implementation and factory.
- One flat `std::vector<float>` for stored embeddings.
- Sequential row validation.
- Double-precision magnitude calculation and float normalised storage.
- Exact single-threaded brute-force cosine search.
- Optional row filtering.
- Bounded Top-K heap and deterministic best-first output.
- Query and insertion dimension/zero-vector validation.
- Additional non-finite input rejection and score clamping.

### Not implemented by this VEC-1 source

The public `vector_index.hpp` comment says a supplied pool is used to split search work across executor threads, and VEC-5 defines the actual parallel-search task. The current VEC-1 source stores `pool_` but does not use it. VEC-5 specifies using `parallel_for` when an index has a pool and more than 20,000 rows, keeping per-piece Top-K results and merging them. Therefore, do not claim VEC-5 behaviour is complete. Confirm with the lead that this is the intended boundary for the VEC-1 PR.

The following also remain outside VEC-1:

- Cache-layout optimisations beyond the required flat layout (VEC-3).
- SIMD/AVX2 dot-product optimisation (VEC-4).
- Parallel search (VEC-5).
- Approximate indexes such as IVF and HNSW.
- Persistent vector-index storage.

## 11. Contract Tests and Observed Verification

The current repository test file contains these nine VEC-1 cases:

| Test | Purpose |
|---|---|
| `DimensionMustBeAtLeastOne` | Reject zero dimension and verify initial state |
| `BadAddsChangeNothing` | Sequential row, dimension and zero-vector checks |
| `FindsTheNearestByCosine` | Cosine ranking and score values |
| `NegativeSimilaritiesComeLast` | Correct negative-score ordering |
| `KLimitsTheResults` | `k == 0`, `k` larger than row count, empty index |
| `EqualScoresAreOrderedByRow` | Smaller row first on ties |
| `TheFilterDecidesWhichRowsMayAppear` | Accepted/rejected rows and empty result under reject-all filter |
| `BadQueriesThrow` | Query dimension and zero-vector validation |
| `MatchesABruteForceReferenceOnRandomData` | Compare results with a double-precision brute-force reference |

The random-reference test uses 3,000 rows, 64 dimensions, 20 queries, `K = 10`, and a fixed seed.

### Contributor-reported terminal verification

The following results were pasted from the contributor's Ubuntu terminal on 11 December 2026. They are records of the contributor's run, not an independent rebuild performed by this document's author.

Environment previously reported by the contributor:

- Ubuntu 26.04.1 LTS in OrbStack.
- `aarch64` architecture.
- GCC 15.2.0.
- CMake 4.2.3.

Build command:

```bash
cmake --build --preset debug -j2
```

Result: build reached 100%, including `forge_core`, application executables, and `contract_vec_flat_index`.

Dedicated VEC tests:

```bash
ctest --preset debug -R 'contract.vec.FlatIndex' --output-on-failure
```

Observed result: **9/9 VEC tests passed, 0 failed**.

Full Debug suite:

```bash
ctest --preset debug --output-on-failure
```

Observed result: **45 tests registered, 11 passed, 34 skipped, 0 failed**. The 11 executed tests were the nine VEC tests plus two fake black-box tests. The 34 skipped tests did not execute; the summary must not be described as all 45 tests having run.

Git checks observed before documentation files were added:

```bash
git diff --check
```

Result: no output (no whitespace errors reported).

The contributor was on branch `vec-1-flat-index`. The intended code changes were deletion of `src/vec/stub_flat_index.cpp` and addition of `src/vec/flat_index.cpp`. `git add -N src/vec/flat_index.cpp` was used to make the new file visible in the diff; this is intent-to-add, not a normal full staging operation.

## 12. Review Items Before Pull Request

1. **Executor scope:** Confirm with the component lead that executor-based parallel search is intentionally deferred to VEC-5 and that retaining the currently unused `pool_` member is acceptable for VEC-1.
2. **Non-finite input policy:** Confirm whether NaN and infinity rejection should be part of this component's input contract. Add tests only with the test owner's approval.
3. **`k == 0` precedence:** Confirm whether invalid queries must throw even when `k` is zero. Current code validates first.
4. **Dot-product accumulation:** Double accumulation is a precision-conscious implementation choice; confirm that the team accepts it.
5. **Additional tests:** Consider testing non-finite values and the invalid-query/zero-K combination if approved.
6. **Review the final diff:** Check that only intended component, test (if authorised), and documentation files are changed.
7. **Commit, push and PR:** Make small meaningful commits, push the feature branch, and open a PR linked to Issue #85. Do not merge the PR personally; follow the partner and team-lead review process.

## 13. Repository References

- [Issue #85 — VEC-1](https://github.com/Q-FIS/ForgeDB/issues/85)
- [VEC-1 task notes](https://github.com/Q-FIS/ForgeDB/blob/main/issues/VEC-1.md)
- [VectorIndex contract](https://github.com/Q-FIS/ForgeDB/blob/main/include/forge/vector_index.hpp)
- [Shared types and `better()`](https://github.com/Q-FIS/ForgeDB/blob/main/include/forge/types.hpp)
- [Executor interface](https://github.com/Q-FIS/ForgeDB/blob/main/include/forge/executor.hpp)
- [VEC-1 contract tests](https://github.com/Q-FIS/ForgeDB/blob/main/tests/contract/vec/flat_index_test.cpp)
- [VEC-5 — Search on all cores](https://github.com/Q-FIS/ForgeDB/blob/main/issues/VEC-5.md)


---

## 14. VEC-3 — Cache-Friendly Batched Search

**Issue:** [#87 — Cache-friendly search](https://github.com/Q-FIS/ForgeDB/issues/87)

**Files:** `vector_index.hpp`, `flat_index.cpp`, `flat_index_test.cpp`,
`fakes.hpp`, and `bench/flat_index.cpp`.

### Objective and API

VEC-3 adds `search_batch()` to process up to eight queries during one
traversal of the stored index. Input is flattened in query-major order:
each query occupies exactly `dim()` consecutive floats. The output
contains one independent Top-K result list per query, in input order.

The implementation validates and normalises every query, transposes each
group of up to eight queries into dimension-major layout, and maintains
an independent score accumulator and Top-K heap for each active query.

### Cache-friendly scan

For each stored row and dimension, the implementation loads the stored
component once and reuses it across the active query lanes. The transposed
query element for dimension `d` and lane `j` is at `d * 8 + j`.

Each query retains the existing exact cosine-search behaviour:
double-precision score accumulation, FP32 storage, score clamping,
`better()` ordering, and independent Top-K results.

Partial batches are supported. Ten queries are processed as batches of
eight and two. When a filter is supplied, eligibility masks are evaluated
in query-major order to preserve callback invocation order. These masks
add temporary memory proportional to the number of rows and active lanes.

### Complexity

For `N` rows, dimension `D`, `Q` queries and batch width `B = 8`, the
number of index traversals is `ceil(Q / B)`. Stored-vector traversal work
is approximately:

\[
O(\lceil Q/B\rceil ND).
\]

The total dot-product arithmetic remains `O(QND)`. Filtering adds
`O(BN)` temporary mask storage when a filter is supplied.

### Contract tests

Three tests were added:
- `BatchMatchesRepeatedSearchesAndHandlesPartialBatch`
- `BatchValidatesInputAndQueries`
- `BatchFilterCallsFollowQueryOrder`

All 12 VEC contract tests passed.

### Benchmark methodology and results

Release benchmark parameters: 384 dimensions, Top-K 10, 200 individual
searches, 200 batch calls of eight queries each, five warm-ups per path,
and dataset sizes of 10K, 100K and 1M rows.

The first 200 batch queries were checked against individual-search
results. Row IDs were compared and score differences had to be within
`1e-6`.

Batch median per query is the median batch-call latency divided by eight.
It is a normalised throughput measurement, not an independently measured
latency for every query in the batch.

Two Release runs on Ubuntu AArch64 OrbStack with GCC 15.2.0:

| Dataset | Individual median (ms) | Batch median/query (ms) | Speed-up |
|---:|---:|---:|---:|
| 10K | 1.591 / 1.496 | 0.535 / 0.526 | 2.976x / 2.841x |
| 100K | 15.927 / 14.875 | 5.315 / 5.302 | 2.997x / 2.805x |
| 1M | 160.794 / 154.423 | 52.974 / 53.032 | 3.035x / 2.912x |

The measured median improvement was approximately 2.8x–3.1x.

The individual checksum covers 200 queries and the batch checksum covers
1,600 queries; their totals are not directly comparable. Effective
bandwidth is an estimate based on index bytes per scan and batch-call
latency, not a hardware DRAM bandwidth measurement.

### Compiler and performance-counter findings

GCC's standard `-O3` build already auto-vectorised the original
dot-product loop using 8-byte vectors. A separate `-march=native`
comparison did not demonstrate a performance improvement, so this flag
was not retained.



A scalar-versus-vectorised Release comparison was performed.

| Dataset | Vectorised median | Scalar median | Speed-up |
|---:|---:|---:|---:|
| 10K | 1.547 ms | 2.722 ms | 1.76x |
| 100K | 15.824 ms | 27.104 ms | 1.71x |
| 1M | 160.935 ms | 271.008 ms | 1.68x |

The standard build used `-O3 -DNDEBUG`. The scalar build additionally
used `-fno-tree-vectorize -fno-tree-slp-vectorize`. GCC reported the
individual-search dot-product loop as vectorised using 8-byte vectors;
the scalar report contained no vectorised loops.

The scalar flags disabled vectorisation across the Release target,
not only the dot-product loop. This measures the overall effect of
disabling compiler vectorisation rather than isolating one loop.

Individual-search median latency was approximately 41–43% lower with
vectorisation enabled. Batch median-per-query timings were nearly
unchanged. The measured SIMD benefit is primarily in individual
`search()`, not a demonstrated improvement to the batch loop.

Hardware cache-miss, cache-reference, instruction and cycle events were
unsupported in the contributor's OrbStack environment. Software
task-clock, context-switch, CPU-migration and page-fault counters were
available; they do not replace hardware cache measurements.

### Validation

Contributor-reported results on 20 December 2026:
- Debug build passed.
- VEC contract tests: 12/12 passed.
- Full Debug CTest suite: 14 passed, 34 skipped, 0 failed, out of 48.
- Full Release build passed.
- `git diff --check` reported no errors.

The 34 skipped tests did not execute.

### Remaining review items

1. Review the new public API and its compatibility with other implementations.
2. Review temporary filter-mask memory overhead.
3. Complete the scalar-versus-vectorised benchmark comparison.
4. Record the hardware-counter limitation in the issue or PR.
5. Obtain component-lead review before committing.
