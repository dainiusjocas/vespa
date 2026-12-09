// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

// Benchmark for the ExactNearestNeighborIterator with an active global filter at various filter pass ratios
// (see https://github.com/vespa-engine/vespa/issues/38838). Reports the median time of evaluating the query
// over all docids for each filter layout, number of filter parts and filter pass ratio.
//
// usage: searchlib_exact_nearest_neighbor_benchmark_app [num_docs] [dims] [reps] [target_hits] [clauses] [layouts]
//        [mode] [feed] [cache] [cells]
//   clauses > 1: strict OR over that many exact NN iterators (separate query vectors and heaps), same global filter
//   layouts: "all" (default) or "uniform"
//   mode: "strict" (default) or "nonstrict" (seek every docid on a non-strict iterator, as when another term drives)
//   feed: "seq" (default, tensors stored in docid order) or "shuffled" (tensors fed in random docid order, so
//         memory order does not follow docid order, as in a real index fed over time)
//   cache: "warm" (default) or "cold" (evict CPU caches before every timed run by writing a 256 MiB buffer; with
//          warm caches the vectors of selective filters stay in L3 between repetitions)
//   cells: "float" (default, tensor<float>(x[dims]), euclidean) or "binary" (tensor<int8>(x[dims]) holding
//          dims*8 packed bits, hamming), i.e. binarized embeddings

#include <vespa/eval/eval/value.h>
#include <vespa/eval/eval/value_type.h>
#include <vespa/searchcommon/attribute/config.h>
#include <vespa/searchlib/common/bitvector.h>
#include <vespa/searchlib/fef/matchdata.h>
#include <vespa/searchlib/queryeval/exact_nearest_neighbor_iterator.h>
#include <vespa/searchlib/queryeval/global_filter.h>
#include <vespa/searchlib/queryeval/nearest_neighbor_distance_heap.h>
#include <vespa/searchlib/queryeval/orsearch.h>
#include <vespa/searchlib/queryeval/queryeval_stats.h>
#include <vespa/searchlib/queryeval/unpackinfo.h>
#include <vespa/searchlib/tensor/dense_tensor_attribute.h>
#include <vespa/searchlib/tensor/distance_calculator.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using search::BitVector;
using search::attribute::BasicType;
using search::attribute::CollectionType;
using search::attribute::Config;
using search::attribute::DistanceMetric;
using search::fef::MatchData;
using search::queryeval::ExactNearestNeighborIterator;
using search::queryeval::GlobalFilter;
using search::queryeval::NearestNeighborDistanceHeap;
using search::queryeval::OrSearch;
using search::queryeval::QueryEvalStats;
using search::queryeval::SearchIterator;
using search::queryeval::UnpackInfo;
using search::tensor::DenseTensorAttribute;
using search::tensor::DistanceCalculator;
using vespalib::eval::DenseValueView;
using vespalib::eval::TypedCells;
using vespalib::eval::ValueType;

namespace {

struct RunResult {
    double   ms;
    uint32_t hits;
    size_t   distances;
};

std::vector<float> random_vector(std::mt19937& rng, uint32_t dims) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float>              v(dims);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

// Build a global filter the same way GlobalFilter::create(Blueprint&, ...) does:
// 'parts' partial bitvectors covering [1, docid_limit).
std::shared_ptr<GlobalFilter> make_filter(uint32_t docid_limit, uint32_t parts, double ratio, bool clustered,
                                          uint32_t seed) {
    std::mt19937                            rng(seed);
    std::uniform_real_distribution<double>  u(0.0, 1.0);
    std::vector<std::unique_ptr<BitVector>> vectors;
    uint32_t                                docid = 1;
    uint32_t                                per_part = (docid_limit - docid) / parts;
    uint32_t                                rest = (docid_limit - docid) % parts;
    constexpr uint32_t                      run_len = 4096;
    while (docid < docid_limit) {
        uint32_t part_size = per_part + (vectors.size() < rest);
        auto     bv = BitVector::create(docid, docid + part_size);
        for (uint32_t d = docid; d < docid + part_size; ++d) {
            bool set;
            if (clustered) {
                // runs of run_len docids; a run is selected with probability 'ratio'
                uint32_t run = d / run_len;
                set = (std::hash<uint64_t>()(uint64_t(run) * 0x9e3779b97f4a7c15ull ^ seed) % 1000000) <
                      uint64_t(ratio * 1000000);
            } else {
                set = u(rng) < ratio;
            }
            if (set) {
                bv->setBit(d);
            }
        }
        bv->invalidateCachedCount();
        bv->countTrueBits();
        vectors.push_back(std::move(bv));
        docid += part_size;
    }
    if (vectors.size() == 1) {
        return GlobalFilter::create(std::move(vectors[0]));
    }
    return GlobalFilter::create(std::move(vectors));
}

RunResult run_once(const DenseTensorAttribute& attr, const std::vector<std::unique_ptr<DenseValueView>>& queries,
                   const GlobalFilter& filter, uint32_t docid_limit, uint32_t target_hits, bool strict) {
    size_t                                                    n = queries.size();
    auto                                                      md = MatchData::makeTestInstance(n, n);
    std::vector<std::unique_ptr<NearestNeighborDistanceHeap>> heaps;
    auto                                                      stats = QueryEvalStats::create();
    auto                                                      start = std::chrono::steady_clock::now();
    uint32_t                                                  hits = 0;
    {
        std::vector<SearchIterator::UP> children;
        for (size_t i = 0; i < n; ++i) {
            heaps.push_back(std::make_unique<NearestNeighborDistanceHeap>(target_hits));
            children.push_back(ExactNearestNeighborIterator::create(
                stats, strict, *md->resolveTermField(i), std::make_unique<DistanceCalculator>(attr, *queries[i]),
                *heaps.back(), filter, false));
        }
        SearchIterator::UP it;
        if (n == 1) {
            it = std::move(children[0]);
        } else {
            UnpackInfo unpack;
            unpack.forceAll();
            it = OrSearch::create(std::move(children), strict, unpack);
        }
        it->initRange(1, docid_limit);
        if (strict) {
            for (uint32_t docid = it->seekFirst(1); !it->isAtEnd(docid); docid = it->seekNext(docid + 1)) {
                it->unpack(docid);
                ++hits;
            }
        } else {
            for (uint32_t docid = 1; docid < docid_limit; ++docid) {
                if (it->seek(docid)) {
                    it->unpack(docid);
                    ++hits;
                }
            }
        }
    }
    auto end = std::chrono::steady_clock::now();
    return {std::chrono::duration<double, std::milli>(end - start).count(), hits,
            stats->exact_nns_distances_computed()};
}

} // namespace

int main(int argc, char** argv) {
    uint32_t              num_docs = (argc > 1) ? std::atoi(argv[1]) : 2'300'000;
    uint32_t              dims = (argc > 2) ? std::atoi(argv[2]) : 128;
    uint32_t              reps = (argc > 3) ? std::atoi(argv[3]) : 15;
    uint32_t              target_hits = (argc > 4) ? std::atoi(argv[4]) : 100;
    uint32_t              clauses = (argc > 5) ? std::atoi(argv[5]) : 1;
    bool                  only_uniform = (argc > 6) && (std::string(argv[6]) == "uniform");
    bool                  strict = !((argc > 7) && (std::string(argv[7]) == "nonstrict"));
    bool                  shuffled = (argc > 8) && (std::string(argv[8]) == "shuffled");
    bool                  cold = (argc > 9) && (std::string(argv[9]) == "cold");
    bool                  binary = (argc > 10) && (std::string(argv[10]) == "binary");
    std::vector<uint64_t> evict_buf(cold ? (256u << 20) / sizeof(uint64_t) : 0);
    uint64_t              evict_round = 0;
    auto                  evict = [&]() {
        if (cold) {
            ++evict_round;
            for (size_t i = 0; i < evict_buf.size(); i += 8) {
                evict_buf[i] += evict_round;
            }
        }
    };
    uint32_t docid_limit = num_docs + 1;

    std::string type_spec =
        std::string(binary ? "tensor<int8>" : "tensor<float>") + "(x[" + std::to_string(dims) + "])";
    Config cfg(BasicType::TENSOR, CollectionType::SINGLE);
    cfg.setTensorType(ValueType::from_spec(type_spec));
    cfg.set_distance_metric(binary ? DistanceMetric::Hamming : DistanceMetric::Euclidean);
    auto attr = std::make_shared<DenseTensorAttribute>("vec", cfg);
    attr->addReservedDoc();
    attr->addDocs(num_docs);
    attr->commit();
    std::mt19937 rng(42);
    const auto&  type = attr->getConfig().tensorType();
    const auto   cell_type = binary ? vespalib::eval::CellType::INT8 : vespalib::eval::CellType::FLOAT;
    const size_t vec_bytes = size_t(dims) * (binary ? 1 : sizeof(float));
    auto         make_vector = [&](std::mt19937& r) {
        std::vector<char> bytes(vec_bytes);
        if (binary) {
            for (auto& b : bytes) {
                b = char(r() & 0xff);
            }
        } else {
            auto v = random_vector(r, dims);
            memcpy(bytes.data(), v.data(), vec_bytes);
        }
        return bytes;
    };
    std::vector<uint32_t> feed_order(num_docs);
    for (uint32_t i = 0; i < num_docs; ++i) {
        feed_order[i] = i + 1;
    }
    if (shuffled) {
        std::mt19937 feed_rng(4711);
        std::shuffle(feed_order.begin(), feed_order.end(), feed_rng);
    }
    // Vectors are generated in docid order, so the data is identical for both feed orders.
    std::vector<char> all_vectors(size_t(num_docs) * vec_bytes);
    for (uint32_t i = 0; i < num_docs; ++i) {
        auto v = make_vector(rng);
        memcpy(all_vectors.data() + size_t(i) * vec_bytes, v.data(), vec_bytes);
    }
    for (uint32_t i = 0; i < num_docs; ++i) {
        uint32_t docid = feed_order[i];
        TypedCells cells(all_vectors.data() + size_t(docid - 1) * vec_bytes, cell_type, dims);
        attr->setTensor(docid, DenseValueView(type, cells));
        if (((i + 1) % 65536) == 0) {
            attr->commit();
        }
    }
    attr->commit();
    all_vectors = std::vector<char>();
    std::vector<std::vector<char>>               qvs;
    std::vector<std::unique_ptr<DenseValueView>> queries;
    for (uint32_t i = 0; i < clauses; ++i) {
        qvs.push_back(make_vector(rng));
    }
    for (const auto& qv : qvs) {
        queries.push_back(std::make_unique<DenseValueView>(type, TypedCells(qv.data(), cell_type, dims)));
    }

    fprintf(stderr, "cells=%s docs=%u dims=%u reps=%u target_hits=%u clauses=%u mode=%s feed=%s cache=%s\n",
            binary ? "binary(int8,hamming)" : "float(euclidean)", num_docs, dims, reps, target_hits, clauses,
            strict ? "strict" : "nonstrict", shuffled ? "shuffled" : "seq", cold ? "cold" : "warm");
    printf("%-9s %-5s %8s %10s %10s %10s %10s\n", "layout", "parts", "ratio", "filter_cnt", "hits", "distances",
           "median_ms");
    std::vector<double> ratios = {0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0};
    for (bool clustered : {false, true}) {
        if (clustered && only_uniform) {
            continue;
        }
        for (uint32_t parts : {1u, 4u}) {
            for (double ratio : ratios) {
                auto                filter = make_filter(docid_limit, parts, ratio, clustered, 1234);
                std::vector<double> times;
                RunResult           r{};
                run_once(*attr, queries, *filter, docid_limit, target_hits, strict); // warmup
                for (uint32_t i = 0; i < reps; ++i) {
                    evict();
                    r = run_once(*attr, queries, *filter, docid_limit, target_hits, strict);
                    times.push_back(r.ms);
                }
                std::sort(times.begin(), times.end());
                printf("%-9s %-5u %8.3f %10u %10u %10zu %10.3f\n", clustered ? "clustered" : "uniform", parts, ratio,
                       filter->count(), r.hits, r.distances, times[times.size() / 2]);
                fflush(stdout);
            }
        }
    }
    return 0;
}
