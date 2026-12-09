// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include "exact_nearest_neighbor_iterator.h"

#include "blueprint.h"
#include "global_filter.h"
#include "queryeval_stats.h"

#include <vespa/searchlib/common/bitvector.h>
#include <vespa/searchlib/tensor/distance_calculator.h>
#include <vespa/searchlib/tensor/distance_function.h>

#include <algorithm>
#include <array>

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
    // count() is cached by the bitvector based filters, so this is cheap.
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
    ExactNearestNeighborImpl(bool readonly_distance_heap, bool prefetch_tensors, Params params_in)
        : ExactNearestNeighborIterator(std::move(params_in)),
          _lastScore(0.0),
          _readonly_distance_heap(readonly_distance_heap),
          _skip_with_filter(strict && has_filter && should_skip_with_filter(params().filter)),
          _prefetch_tensors(strict && prefetch_tensors),
          _vectors(params().distance_calc->attribute_tensor()),
          _head(0),
          _tail(0),
          _next_candidate(0),
          _distance_offset(params().distance_calc->distances_computed()) {}

    ~ExactNearestNeighborImpl() override;

    void initRange(uint32_t begin_id, uint32_t end_id) override {
        ExactNearestNeighborIterator::initRange(begin_id, end_id);
        _head = _tail = 0;
        _next_candidate = begin_id;
    }

    void doSeek(uint32_t docId) override {
        double distanceLimit = params().distanceHeap.distanceLimit();
        if (strict && _prefetch_tensors) {
            seek_with_prefetch(docId, distanceLimit);
            return;
        }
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

    /**
     * Strict seek with software prefetching of tensor data, similar to what the HNSW index does for
     * graph neighbors. Upcoming candidates (documents passing the filter) are kept in a small ring
     * buffer. When a candidate enters the ring, its docid -> tensor reference is prefetched. When it
     * is 'prefetch_distance' positions from the front, its tensor cells are prefetched. The distance
     * is computed for the candidate at the front. The ring survives between seeks, so unconsumed
     * candidates (and their prefetches) are reused by the next seek. initRange() resets it.
     **/
    void seek_with_prefetch(uint32_t docId, double distanceLimit) {
        const uint32_t end = getEndId();
        while (_head != _tail && _ring[_head & ring_mask] < docId) {
            ++_head;
        }
        if (_head == _tail) {
            _next_candidate = std::max(_next_candidate, docId);
        }
        while ((_tail - _head) < ring_size && _next_candidate < end) {
            push_candidate(end);
        }
        while (_head != _tail) {
            uint32_t candidate = _ring[_head++ & ring_mask];
            if (_next_candidate < end) {
                push_candidate(end);
            }
            double d = computeDistance(candidate, distanceLimit);
            if (d <= distanceLimit) {
                _lastScore = d;
                setDocId(candidate);
                return;
            }
        }
        setAtEnd();
    }

    // Returns the first docid in [docid, end) passing the filter, or 'end'.
    uint32_t next_candidate(uint32_t docid, uint32_t end) const {
        if constexpr (has_filter) {
            const GlobalFilter& filter = params().filter;
            if (_skip_with_filter) {
                return filter.next_passing(docid, end);
            }
            while (docid < end && !filter.check(docid)) {
                ++docid;
            }
        }
        return docid;
    }

    void push_candidate(uint32_t end) {
        uint32_t docid = next_candidate(_next_candidate, end);
        if (docid >= end) {
            _next_candidate = end;
            return;
        }
        _next_candidate = docid + 1;
        _vectors.prefetch_docid(docid);
        _ring[_tail++ & ring_mask] = docid;
        if (_tail - _head > prefetch_distance) {
            _vectors.prefetch_vector(_ring[(_tail - 1 - prefetch_distance) & ring_mask]);
        }
    }

    static constexpr uint32_t ring_size = 2 * prefetch_distance;
    static constexpr uint32_t ring_mask = ring_size - 1;
    static_assert((ring_size & ring_mask) == 0);

    double                                  _lastScore;
    const bool                              _readonly_distance_heap;
    const bool                              _skip_with_filter;
    const bool                              _prefetch_tensors;
    const search::tensor::ITensorAttribute& _vectors;
    uint32_t                                _head;
    uint32_t                                _tail;
    uint32_t                                _next_candidate;
    std::array<uint32_t, ring_size>         _ring;
    size_t                                  _distance_offset;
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
                                                                      bool prefetch_tensors,
                                                                      ExactNearestNeighborIterator::Params params) {
    if (params.distance_calc->has_single_subspace()) {
        using NNI = ExactNearestNeighborImpl<strict, has_filter, true>;
        return std::make_unique<NNI>(readonly_distance_heap, prefetch_tensors, std::move(params));
    } else {
        using NNI = ExactNearestNeighborImpl<strict, has_filter, false>;
        return std::make_unique<NNI>(readonly_distance_heap, prefetch_tensors, std::move(params));
    }
}

template <bool has_filter>
std::unique_ptr<ExactNearestNeighborIterator> resolve_strict(bool strict, bool readonly_distance_heap,
                                                             bool                                 prefetch_tensors,
                                                             ExactNearestNeighborIterator::Params params) {
    if (strict) {
        return resolve_single_subspace<true, has_filter>(readonly_distance_heap, prefetch_tensors, std::move(params));
    } else {
        return resolve_single_subspace<false, has_filter>(readonly_distance_heap, prefetch_tensors,
                                                          std::move(params));
    }
}

} // namespace

std::unique_ptr<ExactNearestNeighborIterator> ExactNearestNeighborIterator::create(
    std::shared_ptr<QueryEvalStats> stats, bool strict, fef::TermFieldMatchData& tfmd,
    std::unique_ptr<search::tensor::DistanceCalculator> distance_calc, NearestNeighborDistanceHeap& distanceHeap,
    const GlobalFilter& filter, bool readonly_distance_heap, bool prefetch_tensors) {
    Params params(std::move(stats), tfmd, std::move(distance_calc), distanceHeap, filter);
    if (filter.is_active()) {
        return resolve_strict<true>(strict, readonly_distance_heap, prefetch_tensors, std::move(params));
    } else {
        return resolve_strict<false>(strict, readonly_distance_heap, prefetch_tensors, std::move(params));
    }
}

} // namespace search::queryeval
