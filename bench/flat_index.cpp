#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "forge/vector_index.hpp"

namespace {

constexpr std::size_t DIMENSION = 384;
constexpr std::size_t QUERY_COUNT = 200;
constexpr std::size_t BATCH_WIDTH = 8;
constexpr std::size_t BATCH_COUNT = 200;
constexpr std::size_t WARMUP_COUNT = 5;
constexpr std::size_t K = 10;

constexpr std::uint32_t DATA_SEED = 12345;
constexpr std::uint32_t QUERY_SEED = 67890;

using Clock = std::chrono::steady_clock;

std::vector<float> make_random_vectors(
    std::size_t count,
    std::mt19937& rng
) {
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    std::vector<float> data(count * DIMENSION);

    for (float& value : data) {
        value = distribution(rng);
    }

    return data;
}

bool same_results(
    const std::vector<forge::ScoredRow>& a,
    const std::vector<forge::ScoredRow>& b
) {
    if (a.size() != b.size()) {
        return false;
    }

    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].row != b[i].row ||
            std::abs(a[i].score - b[i].score) > 1e-6f) {
            return false;
        }
    }

    return true;
}

bool benchmark(std::size_t n) {
    // Generate the dataset outside the insertion timer.
    std::mt19937 data_rng(DATA_SEED);
    const auto data = make_random_vectors(n, data_rng);

    auto index = forge::make_flat_index(DIMENSION);

    const auto insert_start = Clock::now();

    for (std::size_t row = 0; row < n; ++row) {
        const std::span<const float> vector(
            data.data() + row * DIMENSION,
            DIMENSION
        );

        index->add(static_cast<forge::Row>(row), vector);
    }

    const auto insert_end = Clock::now();

    const double insertion_ms =
        std::chrono::duration<double, std::milli>(
            insert_end - insert_start
        ).count();

    if (index->size() != n) {
        std::cerr << "Insertion count mismatch!\n";
        return false;
    }

    // Preserve the VEC-2 query sequence for the first 200 queries.
    std::mt19937 query_rng(QUERY_SEED);

    const auto warmup_queries =
        make_random_vectors(WARMUP_COUNT, query_rng);

    // 200 batches * 8 queries = 1,600 measured batch queries.
    const auto queries =
        make_random_vectors(BATCH_COUNT * BATCH_WIDTH, query_rng);

    // ------------------------------------------------------------
    // Individual-search baseline
    // ------------------------------------------------------------

    double single_checksum = 0.0;
    std::vector<double> single_latencies_us;
    std::vector<std::vector<forge::ScoredRow>> single_results;

    single_latencies_us.reserve(QUERY_COUNT);
    single_results.reserve(QUERY_COUNT);

    for (std::size_t i = 0; i < WARMUP_COUNT; ++i) {
        const std::span<const float> query(
            warmup_queries.data() + i * DIMENSION,
            DIMENSION
        );

        const auto results = index->search(query, K);

        if (results.size() != K) {
            std::cerr << "Unexpected single-search warm-up result count!\n";
            return false;
        }
    }

    for (std::size_t i = 0; i < QUERY_COUNT; ++i) {
        const std::span<const float> query(
            queries.data() + i * DIMENSION,
            DIMENSION
        );

        const auto start = Clock::now();
        auto results = index->search(query, K);
        const auto end = Clock::now();

        const double latency_us =
            std::chrono::duration<double, std::micro>(end - start).count();

        single_latencies_us.push_back(latency_us);

        if (results.size() != K) {
            std::cerr << "Unexpected single-search result count!\n";
            return false;
        }

        for (const auto& result : results) {
            single_checksum += result.score;
        }

        single_results.push_back(std::move(results));
    }

    // ------------------------------------------------------------
    // Eight-query batch benchmark
    // ------------------------------------------------------------

    double batch_checksum = 0.0;
    std::vector<double> batch_latencies_us;
    batch_latencies_us.reserve(BATCH_COUNT);

    // Warm up the batch implementation using the first eight queries.
    const std::span<const float> first_batch(
        queries.data(),
        BATCH_WIDTH * DIMENSION
    );

    for (std::size_t i = 0; i < WARMUP_COUNT; ++i) {
        const auto results = index->search_batch(
            first_batch,
            BATCH_WIDTH,
            K
        );

        if (results.size() != BATCH_WIDTH) {
            std::cerr << "Unexpected batch warm-up result count!\n";
            return false;
        }
    }

    for (std::size_t batch = 0; batch < BATCH_COUNT; ++batch) {
        const std::size_t offset =
            batch * BATCH_WIDTH * DIMENSION;

        const std::span<const float> batch_queries(
            queries.data() + offset,
            BATCH_WIDTH * DIMENSION
        );

        const auto start = Clock::now();

        const auto results = index->search_batch(
            batch_queries,
            BATCH_WIDTH,
            K
        );

        const auto end = Clock::now();

        const double latency_us =
            std::chrono::duration<double, std::micro>(end - start).count();

        batch_latencies_us.push_back(latency_us);

        if (results.size() != BATCH_WIDTH) {
            std::cerr << "Unexpected batch result count!\n";
            return false;
        }

        for (std::size_t lane = 0; lane < BATCH_WIDTH; ++lane) {
            if (results[lane].size() != K) {
                std::cerr << "Unexpected result count inside batch!\n";
                return false;
            }

            // The first 200 batch queries are the same queries used by
            // the individual baseline. Verify exact result agreement.
            if (batch < QUERY_COUNT / BATCH_WIDTH) {
                const std::size_t single_index =
                    batch * BATCH_WIDTH + lane;

                if (!same_results(results[lane], single_results[single_index])) {
                    std::cerr << "Batch results differ from individual search!\n";
                    return false;
                }
            }

            for (const auto& result : results[lane]) {
                batch_checksum += result.score;
            }
        }
    }

    // ------------------------------------------------------------
    // Statistics
    // ------------------------------------------------------------

    std::sort(single_latencies_us.begin(), single_latencies_us.end());
    std::sort(batch_latencies_us.begin(), batch_latencies_us.end());

    const double single_median_us =
        (single_latencies_us[99] + single_latencies_us[100]) / 2.0;

    const double single_p99_us = single_latencies_us[197];

    const double batch_median_us =
        (batch_latencies_us[99] + batch_latencies_us[100]) / 2.0;

    const double batch_p99_us = batch_latencies_us[197];

    // Batch latency is divided by eight to estimate time per query.
    const double batch_median_per_query_us =
        batch_median_us / BATCH_WIDTH;

    const double batch_p99_per_query_us =
        batch_p99_us / BATCH_WIDTH;

    const double speedup =
        single_median_us / batch_median_per_query_us;

    // Each batch scans the stored index once.
    const double bytes_scanned =
        static_cast<double>(n) * DIMENSION * sizeof(float);

    const double batch_bandwidth_gbps =
        bytes_scanned / (batch_median_us / 1'000'000.0) /
        1'000'000'000.0;

    std::cout
        << std::setw(10) << n
        << std::setw(13) << insertion_ms
        << std::setw(13) << single_median_us / 1000.0
        << std::setw(13) << single_p99_us / 1000.0
        << std::setw(15) << batch_median_per_query_us / 1000.0
        << std::setw(15) << batch_p99_per_query_us / 1000.0
        << std::setw(12) << speedup
        << std::setw(15) << batch_bandwidth_gbps
        << std::setw(14) << single_checksum
        << std::setw(14) << batch_checksum
        << '\n';

    return true;
}

} // namespace

int main() {
    const std::vector<std::size_t> dataset_sizes = {
        10000,
        100000,
        1000000
    };

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "\nFLAT INDEX: INDIVIDUAL VS BATCH SEARCH\n";
    std::cout << "Dimensions: " << DIMENSION << '\n';
    std::cout << "Individual searches: " << QUERY_COUNT << '\n';
    std::cout << "Batch width: " << BATCH_WIDTH << '\n';
    std::cout << "Measured batch calls: " << BATCH_COUNT << '\n';
    std::cout << "Total batch queries: "
              << BATCH_COUNT * BATCH_WIDTH << '\n';
    std::cout << "Warm-up individual searches: " << WARMUP_COUNT << '\n';
    std::cout << "Warm-up batch calls: " << WARMUP_COUNT << '\n';
    std::cout << "Top-K: " << K << "\n\n";

    std::cout
        << std::setw(10) << "Vectors"
        << std::setw(13) << "Insert(ms)"
        << std::setw(13) << "S-Med(ms)"
        << std::setw(13) << "S-P99(ms)"
        << std::setw(15) << "B-Med/q(ms)"
        << std::setw(15) << "B-P99/q(ms)"
        << std::setw(12) << "Speedup"
        << std::setw(15) << "BatchBW"
        << std::setw(14) << "SingleCS"
        << std::setw(14) << "BatchCS"
        << '\n';

    for (const std::size_t n : dataset_sizes) {
        if (!benchmark(n)) {
            return 1;
        }
    }

    return 0;
}
