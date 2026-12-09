// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include "exact_nearest_neighbor_iterator.h"

#include "blueprint.h"
#include "global_filter.h"
#include "queryeval_stats.h"

#include <vespa/searchlib/common/bitvector.h>
#include <vespa/searchlib/tensor/distance_calculator.h>
#include <vespa/searchlib/tensor/distance_function.h>

using search::tensor::ITensorAttribute;
using vespalib::eval::CellType;
using vespalib::eval::TypedCells;

namespace search::queryeval {

ExactNearestNeighborIterator::Params::Params(std::shared_ptr<QueryEvalStats>                     stats_in,
                                             fef::TermFieldMatchData&                            tfmd_in,
                                             std::unique_ptr<search::tensor::DistanceCalculator> distance_calc_in,
                                             NearestNeighborDistanceHeap&                        distanceHeap_in,
                                             const GlobalFilter&                                 filter_in)
    : stats(std::move(stats_in)),
      tfmd(tfmd_in),
      distance_calc(std::move(distance_calc_in)),
      distanceHeap(distanceHeap_in),
      filter(filter_in) {
}

ExactNearestNeighborIterator::Params::Params(Params&& rhs) = default;

ExactNearestNeighborIterator::Params::~Params() = default;

bool ExactNearestNeighborIterator::should_skip_with_filter(const GlobalFilter& filter) {
    // Decided once per iterator. count() is cached by the bitvector based filters, so this is cheap.
    return filter.is_active() && (filter.count() < filter_skip_max_pass_ratio * filter.size());
}

/**
 * Search iterator for K nearest neighbor matching.
 * Uses unpack() as feedback mechanism to track which matches actually became hits.
 * Keeps a heap of the K best hit distances.
 * Currently always does brute-force scanning, which is very expensive.
 **/
template <bool strict, bool has_filter, bool has_single_subspace>
class ExactNearestNeighborImpl final : public ExactNearestNeighborIterator {
public:
    explicit ExactNearestNeighborImpl(bool readonly_distance_heap, Params params_in)
        : ExactNearestNeighborIterator(std::move(params_in)),
          _lastScore(0.0),
          _readonly_distance_heap(readonly_distance_heap),
          _skip_with_filter(strict && has_filter && should_skip_with_filter(params().filter)),
          _distance_offset(params().distance_calc->distances_computed()) {}

    ~ExactNearestNeighborImpl() override;

    void doSeek(uint32_t docId) override {
        double distanceLimit = params().distanceHeap.distanceLimit();
        if (strict && has_filter && _skip_with_filter) {
            // Let the filter skip directly to the next candidate instead of checking every docid.
            const GlobalFilter& filter = params().filter;
            const uint32_t      end = getEndId();
            for (docId = filter.next_passing(docId, end); docId < end; docId = filter.next_passing(docId + 1, end)) {
                double d = computeDistance(docId, distanceLimit);
                if (d <= distanceLimit) {
                    _lastScore = d;
                    setDocId(docId);
                    return;
                }
            }
            setAtEnd();
            return;
        }
        while (__builtin_expect((docId < getEndId()), true)) {
            if ((!has_filter) || params().filter.check(docId)) {
                double d = computeDistance(docId, distanceLimit);
                if (d <= distanceLimit) {
                    _lastScore = d;
                    setDocId(docId);
                    return;
                }
            }
            if (strict) {
                ++docId;
            } else {
                return;
            }
        }
        setAtEnd();
    }

    void doUnpack(uint32_t docId) override {
        double score = params().distance_calc->function().to_rawscore(_lastScore);
        params().tfmd.setRawScore(docId, score);
        if (!_readonly_distance_heap) {
            params().distanceHeap.used(_lastScore);
        }
    }

    Trinary is_strict() const override { return strict ? Trinary::True : Trinary::False; }

private:
    double computeDistance(uint32_t docId, double limit) {
        return params().distance_calc->template calc_with_limit<has_single_subspace>(docId, limit);
    }

    double     _lastScore;
    const bool _readonly_distance_heap;
    const bool _skip_with_filter;
    size_t     _distance_offset;
};

template <bool strict, bool has_filter, bool has_single_subspace>
ExactNearestNeighborImpl<strict, has_filter, has_single_subspace>::~ExactNearestNeighborImpl() {
    if (params().stats) {
        params().stats->add_to_exact_nns_distances_computed(params().distance_calc->distances_computed() -
                                                            _distance_offset);
    }
}

namespace {

template <bool strict, bool has_filter>
std::unique_ptr<ExactNearestNeighborIterator> resolve_single_subspace(bool readonly_distance_heap,
                                                                      ExactNearestNeighborIterator::Params params) {
    if (params.distance_calc->has_single_subspace()) {
        using NNI = ExactNearestNeighborImpl<strict, has_filter, true>;
        return std::make_unique<NNI>(readonly_distance_heap, std::move(params));
    } else {
        using NNI = ExactNearestNeighborImpl<strict, has_filter, false>;
        return std::make_unique<NNI>(readonly_distance_heap, std::move(params));
    }
}

template <bool has_filter>
std::unique_ptr<ExactNearestNeighborIterator> resolve_strict(bool strict, bool readonly_distance_heap,
                                                             ExactNearestNeighborIterator::Params params) {
    if (strict) {
        return resolve_single_subspace<true, has_filter>(readonly_distance_heap, std::move(params));
    } else {
        return resolve_single_subspace<false, has_filter>(readonly_distance_heap, std::move(params));
    }
}

} // namespace

std::unique_ptr<ExactNearestNeighborIterator> ExactNearestNeighborIterator::create(
    std::shared_ptr<QueryEvalStats> stats, bool strict, fef::TermFieldMatchData& tfmd,
    std::unique_ptr<search::tensor::DistanceCalculator> distance_calc, NearestNeighborDistanceHeap& distanceHeap,
    const GlobalFilter& filter, bool readonly_distance_heap) {
    Params params(std::move(stats), tfmd, std::move(distance_calc), distanceHeap, filter);
    if (filter.is_active()) {
        return resolve_strict<true>(strict, readonly_distance_heap, std::move(params));
    } else {
        return resolve_strict<false>(strict, readonly_distance_heap, std::move(params));
    }
}

} // namespace search::queryeval
