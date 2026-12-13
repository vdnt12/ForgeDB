#include "forge/vector_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

namespace forge {

namespace {

// Calculate the magnitude and return a normalised copy.
// Accumulate the sum of squares using double precision.
std::vector<float> normalise_vector(
    std::span<const float> values
) {
    double sum_squares = 0.0;

    for (float value : values) {

        // Reject NaN and infinity.
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "Vector values must be finite"
            );
        }

        double x = static_cast<double>(value);
        sum_squares += x * x;
    }

    // A zero vector has no defined direction.
    if (sum_squares == 0.0) {
        throw std::invalid_argument(
            "Zero vector is not allowed"
        );
    }

    double magnitude = std::sqrt(sum_squares);

    std::vector<float> result;
    result.reserve(values.size());

    // Store normalised values as floats.
    for (float value : values) {
        double normalised =
            static_cast<double>(value) / magnitude;

        result.push_back(
            static_cast<float>(normalised)
        );
    }

    return result;
}


// The final result ordering is defined by better():
// higher score first, smaller row first on ties.
//
// priority_queue puts the last element under this
// ordering at its top. Therefore, the worst selected
// candidate remains accessible through top().
struct BetterComparator {
    bool operator()(
        const ScoredRow& a,
        const ScoredRow& b
    ) const {
        return better(a, b);
    }
};

} // anonymous namespace


// Concrete implementation of the VectorIndex interface.
class FlatIndex final : public VectorIndex {

public:

    // Constructor.
    explicit FlatIndex(
        std::size_t dim,
        Executor* pool
    )
        : dim_(dim), pool_(pool) {

        if (dim_ == 0) {
            throw std::invalid_argument(
                "Dimension must be at least 1"
            );
        }
    }


    // Return the embedding dimension.
    std::size_t dim() const override {
        return dim_;
    }


    // Every stored row contains exactly dim_ floats.
    // Therefore, row count can be derived from storage.
    std::size_t size() const override {
        return data_.size() / dim_;
    }


    // Validate, normalise and insert a new embedding.
    void add(
        Row row,
        std::span<const float> vector
    ) override {

        // Rows must be added sequentially.
        if (static_cast<std::size_t>(row) != size()) {
            throw std::invalid_argument(
                "Rows must be added in order"
            );
        }

        // Check embedding dimensionality.
        if (vector.size() != dim_) {
            throw std::invalid_argument(
                "Vector dimension mismatch"
            );
        }

        // Prepare the normalised vector separately.
        // Main storage remains unchanged if validation fails.
        std::vector<float> normalised =
            normalise_vector(vector);

        // Append the complete normalised embedding.
        data_.insert(
            data_.end(),
            normalised.begin(),
            normalised.end()
        );
    }


    // Return the K most similar eligible rows.
    std::vector<ScoredRow> search(
        std::span<const float> query,
        std::size_t k,
        const RowFilter& keep
    ) const override {

        // Validate query dimensions.
        if (query.size() != dim_) {
            throw std::invalid_argument(
                "Query dimension mismatch"
            );
        }

        // Normalise the query once.
        std::vector<float> normalised_query =
            normalise_vector(query);

        // A valid query with K = 0 needs no results.
        if (k == 0) {
            return {};
        }

        // The heap retains at most K candidates.
        using CandidateHeap = std::priority_queue<
            ScoredRow,
            std::vector<ScoredRow>,
            BetterComparator
        >;

        CandidateHeap candidates;

        // Examine every stored row.
        for (std::size_t r = 0; r < size(); ++r) {

            Row row = static_cast<Row>(r);

            // Skip rows rejected by the filter.
            if (keep && !keep(row)) {
                continue;
            }

            // Calculate the starting position of this row.
            const std::size_t offset = r * dim_;

            // Dot product of normalised vectors
            // equals cosine similarity.
            double score = 0.0;

            for (std::size_t i = 0; i < dim_; ++i) {
                score +=
                    static_cast<double>(normalised_query[i]) *
                    static_cast<double>(data_[offset + i]);
            }

            // Protect against small floating-point
            // overshoots outside the cosine range.
            score = std::clamp(score, -1.0, 1.0);

            ScoredRow candidate{
                row,
                static_cast<float>(score)
            };

            // Fill the heap until K candidates are selected.
            if (candidates.size() < k) {
                candidates.push(candidate);
            }

            // Replace the worst candidate only when
            // the incoming candidate is better.
            else if (better(candidate, candidates.top())) {
                candidates.pop();
                candidates.push(candidate);
            }
        }

        // Extract the selected candidates.
        std::vector<ScoredRow> results;
        results.reserve(candidates.size());

        while (!candidates.empty()) {
            results.push_back(candidates.top());
            candidates.pop();
        }

        // Return results in the required ForgeDB ordering.
        std::sort(
            results.begin(),
            results.end(),
            better
        );

        return results;
    }


private:

    // Number of dimensions per embedding.
    std::size_t dim_;

    // All normalised embeddings stored contiguously.
    std::vector<float> data_;

    // Non-owning executor pointer.
    // Used in a future parallel-search integration (VEC-5).
    [[maybe_unused]] Executor* pool_;
};


// Factory function.
std::unique_ptr<VectorIndex> make_flat_index(
    std::size_t dim,
    Executor* pool
) {
    return std::make_unique<FlatIndex>(dim, pool);
}

} // namespace forge
