#include "warm_graph.h"

#include <cstring>
#include <limits>

namespace pipeann {

  void WarmGraph::init(uint64_t num_nodes, uint32_t capacity, uint32_t base_k, uint32_t flush_threshold) {
    num_nodes_ = num_nodes;
    capacity_ = std::max<uint32_t>(1, std::min<uint32_t>(capacity, kMaxCapacity));
    base_k_ = std::min<uint32_t>(base_k, capacity_);

    const uint32_t delta_slots = capacity_ > base_k_ ? (capacity_ - base_k_) : 1;
    flush_threshold_ = std::max<uint32_t>(1, std::min<uint32_t>(flush_threshold, delta_slots));

    blocks_.reset(new WarmBlock16[num_nodes_]);
    entries_.reset(new WarmEntry[num_nodes_]);

    for (uint64_t i = 0; i < num_nodes_; ++i) {
      std::memset(blocks_[i].ids, 0, sizeof(blocks_[i].ids));
      entries_[i].seq.store(0, std::memory_order_relaxed);
      entries_[i].published.store(0, std::memory_order_relaxed);
      entries_[i].pending.store(0, std::memory_order_relaxed);
      entries_[i].flush_queued.store(0, std::memory_order_relaxed);
    }
  }

  void WarmGraph::swap(WarmGraph &other) noexcept {
    std::swap(num_nodes_, other.num_nodes_);
    std::swap(capacity_, other.capacity_);
    std::swap(base_k_, other.base_k_);
    std::swap(flush_threshold_, other.flush_threshold_);
    blocks_.swap(other.blocks_);
    entries_.swap(other.entries_);
  }

  bool WarmGraph::try_begin_write(WarmEntry &entry, uint32_t &seq_before) {
    seq_before = entry.seq.load(std::memory_order_relaxed);
    if ((seq_before & 1U) != 0U) {
      return false;
    }
    return entry.seq.compare_exchange_weak(seq_before, seq_before + 1, std::memory_order_acq_rel,
                                           std::memory_order_relaxed);
  }

  void WarmGraph::end_write(WarmEntry &entry, uint32_t seq_before) {
    entry.seq.store(seq_before + 2, std::memory_order_release);
  }

  uint16_t WarmGraph::append_neighbor(uint32_t src, uint32_t dst) {
    if (!valid_node(src)) {
      return 0;
    }

    auto &entry = entries_[src];
    auto &block = blocks_[src];

    uint32_t seq_before = 0;
    while (!try_begin_write(entry, seq_before)) {
    }

    uint16_t published = entry.published.load(std::memory_order_relaxed);
    published = static_cast<uint16_t>(std::min<uint32_t>(published, capacity_));

    bool duplicate = false;
    for (uint16_t i = 0; i < published; ++i) {
      if (block.ids[i] == dst) {
        duplicate = true;
        break;
      }
    }

    if (!duplicate) {
      if (published < capacity_) {
        block.ids[published] = dst;
        ++published;
      } else {
        const uint32_t delta_slots = capacity_ > base_k_ ? (capacity_ - base_k_) : 1;
        uint16_t pending = entry.pending.load(std::memory_order_relaxed);
        const uint32_t repl_idx = base_k_ + (pending % delta_slots);
        block.ids[repl_idx] = dst;
      }

      uint16_t pending = entry.pending.load(std::memory_order_relaxed);
      if (pending < std::numeric_limits<uint16_t>::max()) {
        ++pending;
      }
      entry.pending.store(pending, std::memory_order_relaxed);
      entry.published.store(published, std::memory_order_relaxed);
    }

    uint16_t pending_out = entry.pending.load(std::memory_order_relaxed);
    end_write(entry, seq_before);
    return pending_out;
  }

  void WarmGraph::snapshot_neighbors(uint32_t node_id, std::vector<uint32_t> &neighbors) const {
    neighbors.clear();
    if (!valid_node(node_id)) {
      return;
    }

    const auto &entry = entries_[node_id];
    const auto &block = blocks_[node_id];

    while (true) {
      const uint32_t s1 = entry.seq.load(std::memory_order_acquire);
      if ((s1 & 1U) != 0U) {
        continue;
      }

      uint16_t published = entry.published.load(std::memory_order_relaxed);
      published = static_cast<uint16_t>(std::min<uint32_t>(published, capacity_));
      neighbors.assign(block.ids, block.ids + published);

      const uint32_t s2 = entry.seq.load(std::memory_order_acquire);
      if (s1 == s2) {
        return;
      }
    }
  }

  void WarmGraph::snapshot_delta_neighbors(uint32_t node_id, std::vector<uint32_t> &delta_neighbors) const {
    delta_neighbors.clear();
    if (!valid_node(node_id)) {
      return;
    }

    std::vector<uint32_t> snapshot;
    snapshot_neighbors(node_id, snapshot);
    if (snapshot.size() <= base_k_) {
      return;
    }

    delta_neighbors.assign(snapshot.begin() + static_cast<int64_t>(base_k_), snapshot.end());
  }

  void WarmGraph::reset_base_neighbors(uint32_t node_id, const std::vector<uint32_t> &neighbors) {
    if (!valid_node(node_id)) {
      return;
    }

    auto &entry = entries_[node_id];
    auto &block = blocks_[node_id];

    uint32_t seq_before = 0;
    while (!try_begin_write(entry, seq_before)) {
    }

    uint32_t write_count = std::min<uint32_t>(base_k_, static_cast<uint32_t>(neighbors.size()));
    for (uint32_t i = 0; i < write_count; ++i) {
      block.ids[i] = neighbors[i];
    }
    for (uint32_t i = write_count; i < capacity_; ++i) {
      block.ids[i] = 0;
    }

    entry.published.store(static_cast<uint16_t>(write_count), std::memory_order_relaxed);
    entry.pending.store(0, std::memory_order_relaxed);
    entry.flush_queued.store(0, std::memory_order_relaxed);
    end_write(entry, seq_before);
  }

  bool WarmGraph::try_set_flush_queued(uint32_t node_id) {
    if (!valid_node(node_id)) {
      return false;
    }

    uint16_t expected = 0;
    return entries_[node_id].flush_queued.compare_exchange_strong(expected, 1, std::memory_order_acq_rel,
                                                                   std::memory_order_relaxed);
  }

  void WarmGraph::clear_flush_queued(uint32_t node_id) {
    if (!valid_node(node_id)) {
      return;
    }
    entries_[node_id].flush_queued.store(0, std::memory_order_release);
  }

}  // namespace pipeann
