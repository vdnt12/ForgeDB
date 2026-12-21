#include "forge/vector_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {

constexpr std::size_t kBatchWidth = 8;

std::vector<float> normalise_vector(std::span<const float> values) {
    double sum_squares = 0.0;

    for (float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Vector values must be finite");
        }

        const double x = static_cast<double>(value);
        sum_squares += x * x;
    }

    if (sum_squares == 0.0) {
        throw std::invalid_argument("Zero vector is not allowed");
    }

    const double magnitude = std::sqrt(sum_squares);

    std::vector<float> result;
    result.reserve(values.size());

    for (float value : values) {
        result.push_back(static_cast<float>(
            static_cast<double>(value) / magnitude
        ));
    }

    return result;
}

// priority_queue keeps the worst selected result at its top.
// This lets us maintain a bounded top-K collection.
struct BetterComparator {
    bool operator()(const ScoredRow& a, const ScoredRow& b) const {
        return better(a, b);
    }
};

using CandidateHeap = std::priority_queue<
    ScoredRow,
    std::vector<ScoredRow>,
    BetterComparator
>;

void retain_candidate(
    CandidateHeap& candidates,
    const ScoredRow& candidate,
    std::size_t k
) {
    if (candidates.size() < k) {
        candidates.push(candidate);
    } else if (better(candidate, candidates.top())) {
        candidates.pop();
        candidates.push(candidate);
    }
}

std::vector<ScoredRow> finish_candidates(CandidateHeap& candidates) {
    std::vector<ScoredRow> results;
    results.reserve(candidates.size());

    while (!candidates.empty()) {
        results.push_back(candidates.top());
        candidates.pop();
    }

    std::sort(results.begin(), results.end(), better);
    return results;
}

} // namespace

class FlatIndex final : public VectorIndex {
public:
    explicit FlatIndex(std::size_t dim, Executor* pool)
        : dim_(dim), pool_(pool) {
        if (dim_ == 0) {
            throw std::invalid_argument("Dimension must be at least 1");
        }
    }

    std::size_t dim() const override {
        return dim_;
    }

    std::size_t size() const override {
        return data_.size() / dim_;
    }

    void add(Row row, std::span<const float> vector) override {
        if (static_cast<std::uintmax_t>(size()) >
            static_cast<std::uintmax_t>(std::numeric_limits<Row>::max())) {
            throw std::length_error("Row identifier range exhausted");
        }

        if (static_cast<std::uintmax_t>(row) !=
            static_cast<std::uintmax_t>(size())) {
            throw std::invalid_argument("Rows must be added in order");
        }

        if (vector.size() != dim_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }

        // Validate and normalise before modifying the index.
        const std::vector<float> normalised = normalise_vector(vector);

        data_.insert(
            data_.end(),
            normalised.begin(),
            normalised.end()
        );
    }

    std::vector<ScoredRow> search(
        std::span<const float> query,
        std::size_t k,
        const RowFilter& keep
    ) const override {
        if (query.size() != dim_) {
            throw std::invalid_argument("Query dimension mismatch");
        }

        const std::vector<float> normalised_query =
            normalise_vector(query);

        if (k == 0) {
            return {};
        }

        CandidateHeap candidates;

        for (std::size_t r = 0; r < size(); ++r) {
            const Row row = static_cast<Row>(r);

            if (keep && !keep(row)) {
                continue;
            }

            const std::size_t offset = r * dim_;
            double score = 0.0;

            for (std::size_t d = 0; d < dim_; ++d) {
                score +=
                    static_cast<double>(normalised_query[d]) *
                    static_cast<double>(data_[offset + d]);
            }

            score = std::clamp(score, -1.0, 1.0);

            retain_candidate(
                candidates,
                ScoredRow{row, static_cast<float>(score)},
                k
            );
        }

        return finish_candidates(candidates);
    }

    std::vector<std::vector<ScoredRow>> search_batch(
        std::span<const float> queries,
        std::size_t query_count,
        std::size_t k,
        const RowFilter& keep
    ) const override {
        // Validate the flattened query-major input without multiplying
        // query_count * dim_, which could overflow.
        if (query_count == 0) {
            if (!queries.empty()) {
                throw std::invalid_argument("Batch query dimension mismatch");
            }
            return {};
        }

        if (queries.size() % query_count != 0 ||
            queries.size() / query_count != dim_) {
            throw std::invalid_argument("Batch query dimension mismatch");
        }

        std::vector<std::vector<ScoredRow>> results(query_count);

        // Validate and normalise every query before searching.
        std::vector<float> normalised_queries(queries.size());

        for (std::size_t q = 0; q < query_count; ++q) {
            const std::size_t offset = q * dim_;

            const std::vector<float> normalised =
                normalise_vector(queries.subspan(offset, dim_));

            std::copy(
                normalised.begin(),
                normalised.end(),
                normalised_queries.begin() +
                    static_cast<std::ptrdiff_t>(offset)
            );
        }

        if (k == 0) {
            return results;
        }

        if (dim_ > std::numeric_limits<std::size_t>::max() / kBatchWidth) {
            throw std::length_error("Batch dimension is too large");
        }

        const std::size_t row_count = size();

        // Query layout is transposed into:
        // dimension 0: q0 q1 q2 ... q7
        // dimension 1: q0 q1 q2 ... q7
        // ...
        //
        // This keeps the eight query values for one dimension together.
        std::vector<float> transposed_queries(
            dim_ * kBatchWidth,
            0.0f
        );

        // Process at most eight queries per index scan.
        for (std::size_t batch_start = 0;
             batch_start < query_count;) {

            const std::size_t active_count = std::min(
                kBatchWidth,
                query_count - batch_start
            );

            // Transpose this batch. Inactive lanes remain zero.
            for (std::size_t d = 0; d < dim_; ++d) {
                for (std::size_t lane = 0; lane < active_count; ++lane) {
                    transposed_queries[d * kBatchWidth + lane] =
                        normalised_queries[
                            (batch_start + lane) * dim_ + d
                        ];
                }
            }

            // Keep independent top-K heaps for all active queries.
            std::array<CandidateHeap, kBatchWidth> candidates;

            // Preserve the normal search filter call order:
            // all rows for query 0, then all rows for query 1, etc.
            // This also preserves behaviour for stateful RowFilter callbacks.
            std::array<std::vector<std::uint8_t>, kBatchWidth> accepted_rows;

            if (keep) {
                for (std::size_t lane = 0; lane < active_count; ++lane) {
                    auto& accepted = accepted_rows[lane];
                    accepted.resize(row_count);

                    for (std::size_t r = 0; r < row_count; ++r) {
                        accepted[r] = static_cast<std::uint8_t>(
                            keep(static_cast<Row>(r)) ? 1 : 0
                        );
                    }
                }
            }

            // Main cache-friendly scan: each stored vector is visited once
            // for the entire batch, not once per query.
            for (std::size_t r = 0; r < row_count; ++r) {
                std::array<bool, kBatchWidth> eligible{};
                bool any_eligible = false;

                for (std::size_t lane = 0; lane < active_count; ++lane) {
                    eligible[lane] =
                        !keep || accepted_rows[lane][r] != 0;
                    any_eligible = any_eligible || eligible[lane];
                }

                if (!any_eligible) {
                    continue;
                }

                const std::size_t row_offset = r * dim_;
                std::array<double, kBatchWidth> scores{};

                for (std::size_t d = 0; d < dim_; ++d) {
                    // Load this stored value once, then reuse it for
                    // every eligible query in the current batch.
                    const double stored =
                        static_cast<double>(data_[row_offset + d]);

                    const std::size_t query_offset = d * kBatchWidth;

                    for (std::size_t lane = 0; lane < active_count; ++lane) {
                        if (eligible[lane]) {
                            scores[lane] += stored * static_cast<double>(
                                transposed_queries[query_offset + lane]
                            );
                        }
                    }
                }

                const Row row = static_cast<Row>(r);

                for (std::size_t lane = 0; lane < active_count; ++lane) {
                    if (!eligible[lane]) {
                        continue;
                    }

                    const double score = std::clamp(
                        scores[lane],
                        -1.0,
                        1.0
                    );

                    retain_candidate(
                        candidates[lane],
                        ScoredRow{row, static_cast<float>(score)},
                        k
                    );
                }
            }

            // Finish each query independently, preserving result ordering.
            for (std::size_t lane = 0; lane < active_count; ++lane) {
                results[batch_start + lane] =
                    finish_candidates(candidates[lane]);
            }

            // Advance by the number actually processed. This also
            // avoids overflowing the counter on the final partial batch.
            batch_start += active_count;
        }

        return results;
    }

private:
    std::size_t dim_;
    std::vector<float> data_;
    [[maybe_unused]] Executor* pool_;
};

std::unique_ptr<VectorIndex> make_flat_index(
    std::size_t dim,
    Executor* pool
) {
    return std::make_unique<FlatIndex>(dim, pool);
}

} // namespace forge
