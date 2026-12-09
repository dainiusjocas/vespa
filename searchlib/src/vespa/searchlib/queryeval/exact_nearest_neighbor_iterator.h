// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#pragma once

#include "nearest_neighbor_distance_heap.h"
#include "searchiterator.h"

#include <vespa/eval/eval/value.h>
#include <vespa/searchlib/fef/termfieldmatchdata.h>
#include <vespa/searchlib/tensor/i_tensor_attribute.h>
#include <vespa/vespalib/util/priority_queue.h>

#include <cmath>

namespace search::tensor {
class DistanceCalculator;
}

namespace search::queryeval {

class QueryEvalStats;
class GlobalFilter;

class ExactNearestNeighborIterator : public SearchIterator {
public:
    using ITensorAttribute = search::tensor::ITensorAttribute;
    using Value = vespalib::eval::Value;

    struct Params {
        std::shared_ptr<QueryEvalStats>                     stats;
        fef::TermFieldMatchData&                            tfmd;
        std::unique_ptr<search::tensor::DistanceCalculator> distance_calc;
        NearestNeighborDistanceHeap&                        distanceHeap;
        const GlobalFilter&                                 filter;

        Params(std::shared_ptr<QueryEvalStats> stats, fef::TermFieldMatchData& tfmd_in,
               std::unique_ptr<search::tensor::DistanceCalculator> distance_calc_in,
               NearestNeighborDistanceHeap& distanceHeap_in, const GlobalFilter& filter_in);
        Params(Params&& rhs);
        ~Params();
    };

    explicit ExactNearestNeighborIterator(Params params_in) : _params(std::move(params_in)) {}

    /**
     * A strict iterator with an active filter skips directly between documents passing the
     * filter when the filter pass ratio is below this limit. For denser filters, testing
     * each docid is cheaper.
     **/
    static constexpr double filter_skip_max_pass_ratio = 0.75;
    static bool should_skip_with_filter(const GlobalFilter& filter);

    /**
     * When tensor prefetching is enabled (rank property 'vespa.matching.nns.prefetch_tensors'), a strict
     * iterator prefetches the tensor of the candidate this many candidates ahead of the one for which
     * the distance is computed. This hides memory latency when the tensors are not in cache, which is
     * the common case for large attributes and for documents spread out by a selective filter.
     **/
    static constexpr uint32_t prefetch_distance = 16;

    static std::unique_ptr<ExactNearestNeighborIterator>
    create(std::shared_ptr<QueryEvalStats> stats, bool strict, fef::TermFieldMatchData& tfmd,
           std::unique_ptr<search::tensor::DistanceCalculator> distance_calc,
           NearestNeighborDistanceHeap& distanceHeap, const GlobalFilter& filter, bool readonly_distance_heap,
           bool prefetch_tensors = false);

    const Params& params() const { return _params; }

private:
    Params _params;
};

} // namespace search::queryeval
