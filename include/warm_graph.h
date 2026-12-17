#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace pipeann {

  struct alignas(16) WarmBlock16 {
    uint32_t ids[16];
  };

  static_assert(sizeof(WarmBlock16) == 64, "WarmBlock16 must be 64 bytes");

  struct WarmEntry {
    std::atomic<uint32_t> seq{0};
    std::atomic<uint16_t> published{0};
    std::atomic<uint16_t> pending{0};
    std::atomic<uint16_t> flush_queued{0};
  };

  class WarmGraph {
   public:
    static constexpr uint32_t kMaxCapacity = 16;

    WarmGraph() = default;
    WarmGraph(const WarmGraph &) = delete;
    WarmGraph &operator=(const WarmGraph &) = delete;
    WarmGraph(WarmGraph &&) noexcept = default;
    WarmGraph &operator=(WarmGraph &&) noexcept = default;

    void init(uint64_t num_nodes, uint32_t capacity, uint32_t base_k, uint32_t flush_threshold);
    void swap(WarmGraph &other) noexcept;

    bool valid_node(uint32_t node_id) const {
      return node_id < num_nodes_;
    }

    uint64_t size() const {
      return num_nodes_;
    }

    uint32_t capacity() const {
      return capacity_;
    }

    uint32_t base_k() const {
      return base_k_;
    }

    uint32_t flush_threshold() const {
      return flush_threshold_;
    }

    uint16_t append_neighbor(uint32_t src, uint32_t dst);

    void snapshot_neighbors(uint32_t node_id, std::vector<uint32_t> &neighbors) const;

    void snapshot_delta_neighbors(uint32_t node_id, std::vector<uint32_t> &delta_neighbors) const;

    void reset_base_neighbors(uint32_t node_id, const std::vector<uint32_t> &neighbors);

    bool try_set_flush_queued(uint32_t node_id);

    void clear_flush_queued(uint32_t node_id);

   private:
    bool try_begin_write(WarmEntry &entry, uint32_t &seq_before);

    void end_write(WarmEntry &entry, uint32_t seq_before);

    uint64_t num_nodes_ = 0;
    uint32_t capacity_ = 16;
    uint32_t base_k_ = 6;
    uint32_t flush_threshold_ = 6;

    std::unique_ptr<WarmBlock16[]> blocks_;
    std::unique_ptr<WarmEntry[]> entries_;
  };

}  // namespace pipeann
