// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#pragma once

#include <cstddef>

namespace search::diskindex {

/**
 * Prototype: settings for prefetching memory mapped disk index posting lists and bitvectors.
 *
 * When enabled, the caller of Blueprint::fetchPostings() passes a vespalib::alloc::WillNeedAdvisor
 * in ExecuteInfo. Each DiskTermBlueprint adds the memory range of its posting list or bitvector
 * to the advisor, and the caller calls advise() once afterwards. The kernel then starts reading
 * all ranges concurrently (MADV_WILLNEED), instead of the reads being serialized as page faults
 * during iterator setup and matching.
 *
 * Configured at startup from the environment:
 *   VESPA_MMAP_PREFETCH_POSTINGS=1          enable prefetch (default off)
 *   VESPA_MMAP_PREFETCH_MAX_BYTES=<bytes>   max bytes prefetched per posting list or bitvector
 *                                           (default 0 = no limit)
 */
class PostingListPrefetch {
public:
    static bool enabled() noexcept;
    static void set_enabled(bool enabled) noexcept;
    static size_t max_bytes() noexcept;
    static void set_max_bytes(size_t max_bytes) noexcept; // 0 means no limit

    // Returns size limited by max_bytes().
    static size_t limit(size_t size) noexcept;
};

} // namespace search::diskindex
