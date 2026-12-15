// Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

#include "posting_list_prefetch.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string_view>

namespace search::diskindex {

namespace {

bool enabled_from_env() noexcept {
    const char* value = std::getenv("VESPA_MMAP_PREFETCH_POSTINGS");
    return (value != nullptr) && (std::string_view(value) == "1" || std::string_view(value) == "true");
}

size_t max_bytes_from_env() noexcept {
    const char* value = std::getenv("VESPA_MMAP_PREFETCH_MAX_BYTES");
    return (value != nullptr) ? std::strtoull(value, nullptr, 10) : 0;
}

std::atomic<bool>   prefetch_enabled(enabled_from_env());
std::atomic<size_t> prefetch_max_bytes(max_bytes_from_env());

} // namespace

bool PostingListPrefetch::enabled() noexcept {
    return prefetch_enabled.load(std::memory_order_relaxed);
}

void PostingListPrefetch::set_enabled(bool enabled) noexcept {
    prefetch_enabled.store(enabled, std::memory_order_relaxed);
}

size_t PostingListPrefetch::max_bytes() noexcept {
    return prefetch_max_bytes.load(std::memory_order_relaxed);
}

void PostingListPrefetch::set_max_bytes(size_t max_bytes) noexcept {
    prefetch_max_bytes.store(max_bytes, std::memory_order_relaxed);
}

size_t PostingListPrefetch::limit(size_t size) noexcept {
    size_t max = max_bytes();
    return (max != 0) ? std::min(size, max) : size;
}

} // namespace search::diskindex
