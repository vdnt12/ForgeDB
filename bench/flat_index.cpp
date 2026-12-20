#include <algorithm>
#include <chrono>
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
constexpr std::size_t WARMUP_COUNT = 5;
constexpr std::size_t K = 10;

constexpr std::uint32_t DATA_SEED = 12345;
constexpr std::uint32_t QUERY_SEED = 67890;

// Generate random vectors stored contiguously.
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

// Benchmark one dataset size.
bool benchmark(std::size_t n) {

    // 1. Generate the dataset outside the insertion timer.
    std::mt19937 data_rng(DATA_SEED);
    auto data = make_random_vectors(n, data_rng);

    // 2. Create a single-threaded flat index.
    auto index = forge::make_flat_index(DIMENSION);

    // 3. Measure total insertion time.
    auto insert_start = std::chrono::steady_clock::now();

    for (std::size_t row = 0; row < n; row++) {

        std::span<const float> vec(
            data.data() + row * DIMENSION,
            DIMENSION
        );

        index->add(static_cast<forge::Row>(row), vec);
    }

    auto insert_end = std::chrono::steady_clock::now();

    double insertion_ms =
        std::chrono::duration<double, std::milli>(
            insert_end - insert_start
        ).count();

    // Verify that every vector was inserted.
    if (index->size() != n) {
        std::cerr << "Insertion count mismatch!\n";
        return false;
    }

    // 4. Generate warm-up and measured queries.
    // Resetting the seed ensures identical queries for every dataset.
    std::mt19937 query_rng(QUERY_SEED);

    auto warmup_queries =
        make_random_vectors(WARMUP_COUNT, query_rng);

    auto queries =
        make_random_vectors(QUERY_COUNT, query_rng);

    // Store the individual search latencies.
    std::vector<double> latencies_us;
    latencies_us.reserve(QUERY_COUNT);

    // Consume all search results.
    double checksum = 0.0;

    // 5. Perform untimed warm-up searches.
    for (std::size_t i = 0; i < WARMUP_COUNT; i++) {

        std::span<const float> query(
            warmup_queries.data() + i * DIMENSION,
            DIMENSION
        );

        auto results = index->search(query, K);

        if (results.size() != K) {
            std::cerr << "Unexpected warm-up result count!\n";
            return false;
        }

        // Consume warm-up results outside any timed section.
        for (const auto& result : results) {
            checksum += result.score;
        }
    }

    // 6. Perform 200 individually timed searches.
    for (std::size_t i = 0; i < QUERY_COUNT; i++) {

        std::span<const float> query(
            queries.data() + i * DIMENSION,
            DIMENSION
        );

        auto search_start = std::chrono::steady_clock::now();

        auto results = index->search(query, K);

        auto search_end = std::chrono::steady_clock::now();

        // Record search latency in microseconds.
        double latency_us =
            std::chrono::duration<double, std::micro>(
                search_end - search_start
            ).count();

        latencies_us.push_back(latency_us);

        if (results.size() != K) {
            std::cerr << "Unexpected search result count!\n";
            return false;
        }

        // Consume results outside the timed search interval.
        for (const auto& result : results) {
            checksum += result.score;
        }
    }

    // 7. Sort the 200 search measurements.
    std::sort(latencies_us.begin(), latencies_us.end());

    // Median: average of the two middle observations.
    double median_us =
        (latencies_us[99] + latencies_us[100]) / 2.0;

    // p99: nearest-rank 99th percentile.
    double p99_us = latencies_us[197];

    // 8. Calculate effective memory bandwidth.
    double bytes_scanned =
        static_cast<double>(n) * DIMENSION * sizeof(float);

    double median_seconds = median_us / 1'000'000.0;

    double bandwidth_gbps =
        bytes_scanned / median_seconds / 1'000'000'000.0;

    // 9. Print benchmark results.
    std::cout << std::setw(10) << n
              << std::setw(16) << insertion_ms
              << std::setw(16) << median_us / 1000.0
              << std::setw(16) << p99_us / 1000.0
              << std::setw(18) << bandwidth_gbps
              << std::setw(16) << checksum
              << '\n';

    return true;
}

} // namespace

int main() {

    // Required dataset sizes.
    const std::vector<std::size_t> dataset_sizes = {
        10000,
        100000,
        1000000
    };

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "\nFLAT INDEX BENCHMARK\n";
    std::cout << "Dimensions: " << DIMENSION << '\n';
    std::cout << "Warm-up searches: " << WARMUP_COUNT << '\n';
    std::cout << "Measured searches: " << QUERY_COUNT << '\n';
    std::cout << "Top-K: " << K << "\n\n";

    // Print result table.
    std::cout << std::setw(10) << "Vectors"
              << std::setw(16) << "Insert(ms)"
              << std::setw(16) << "Median(ms)"
              << std::setw(16) << "P99(ms)"
              << std::setw(18) << "BW(GB/s)"
              << std::setw(16) << "Checksum"
              << '\n';

    // Run the benchmark for all three dataset sizes.
    for (std::size_t n : dataset_sizes) {

        if (!benchmark(n)) {
            return 1;
        }
    }

    return 0;
}
