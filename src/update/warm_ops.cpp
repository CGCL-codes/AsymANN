#include "ssd_index.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <unordered_set>

namespace pipeann {

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_start_recovery_log(const std::string &index_prefix) {
    const char *enable_env = std::getenv("WARM_RECOVERY_LOG_ENABLE");
    const bool env_enabled = enable_env != nullptr && std::atoi(enable_env) != 0;
    if (!warm_recovery_log_enable && !env_enabled) {
      return;
    }
    if (!warm_enable || warm_max_nodes == 0) {
      LOG(WARNING) << "Warm recovery log requested but WarmGraph is not initialized.";
      return;
    }

    const char *dir_env = std::getenv("WARM_RECOVERY_LOG_DIR");
    const std::string log_dir =
        dir_env != nullptr ? std::string(dir_env)
                           : (warm_recovery_log_dir.empty() ? std::string("/home/WarmANN_Crash_Recovery_Log")
                                                            : warm_recovery_log_dir);
    const char *fsync_env = std::getenv("WARM_RECOVERY_LOG_FSYNC");
    const bool fsync_blocks = fsync_env != nullptr ? (std::atoi(fsync_env) != 0) : warm_recovery_log_fsync;
    const char *block_env = std::getenv("WARM_RECOVERY_LOG_BLOCK_MB");
    const uint32_t block_mb =
        block_env != nullptr ? static_cast<uint32_t>(std::max(1, std::atoi(block_env))) : warm_recovery_log_block_mb;
    const char *queue_env = std::getenv("WARM_RECOVERY_LOG_QUEUE_LIMIT_MB");
    const uint64_t queue_limit_mb =
        queue_env != nullptr ? static_cast<uint64_t>(std::max(1, std::atoi(queue_env)))
                             : warm_recovery_log_queue_limit_mb;

    warm_recovery_log_enable =
        warm_recovery_logger.start(log_dir, index_prefix, warm_recovery_log_epoch, cur_id.load(), warm_block_capacity,
                                   warm_block_base_k, warm_flush_threshold, range, block_mb, queue_limit_mb,
                                   fsync_blocks);
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_drain_recovery_log() {
    warm_recovery_logger.drain();
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_drop_graph_for_test() {
    if (!warm_enable || warm_max_nodes == 0) {
      return;
    }
    WarmGraph empty;
    empty.init(warm_max_nodes, warm_block_capacity, warm_block_base_k, warm_flush_threshold);
    warm_graph.swap(empty);
    LOG(INFO) << "WarmGraph dropped for recovery test.";
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_rebuild_base_from_disk_sequential(WarmGraph &new_warm_graph) {
    const uint64_t existing_nodes = static_cast<uint64_t>(this->cur_id.load());
    if (!warm_enable || existing_nodes == 0) {
      return;
    }

    const double cap_factor = std::max(1.0, static_cast<double>(warm_capacity_factor));
    warm_max_nodes = static_cast<uint64_t>(std::ceil(existing_nodes * cap_factor));
    warm_max_nodes = std::max<uint64_t>(warm_max_nodes, existing_nodes + 1);
    new_warm_graph.init(warm_max_nodes, warm_block_capacity, warm_block_base_k, warm_flush_threshold);
    warm_block_capacity = new_warm_graph.capacity();
    warm_block_base_k = new_warm_graph.base_k();
    warm_flush_threshold = new_warm_graph.flush_threshold();

    void *ctx = reader->get_ctx();
    char *sector_buf = nullptr;
    pipeann::alloc_aligned((void **) &sector_buf, size_per_io, SECTOR_LEN);

    std::vector<IORequest> read_reqs;
    read_reqs.reserve(1);
    std::vector<uint64_t> page_ref;
    std::vector<uint32_t> base_neighbors;
    base_neighbors.reserve(warm_block_base_k);

    auto rebuild_one_node = [&](uint32_t node_id, uint64_t loc, char *buf) {
      char *node_disk_buf = offset_to_loc(buf, loc);
      unsigned *node_nhood = offset_to_node_nhood(node_disk_buf);
      const uint32_t nnbrs = *node_nhood;
      const uint32_t keep = std::min<uint32_t>(nnbrs, warm_block_base_k);
      base_neighbors.assign(node_nhood + 1, node_nhood + 1 + keep);
      new_warm_graph.reset_base_neighbors(node_id, base_neighbors);
    };

    if (nnodes_per_sector == 0) {
      LOG(WARNING) << "nnodes_per_sector is 0; falling back to node-id order WarmGraph base rebuild.";
      for (uint64_t id64 = 0; id64 < existing_nodes; ++id64) {
        const uint32_t node_id = static_cast<uint32_t>(id64);
        const uint32_t loc = id2loc(node_id);
        read_reqs.clear();
        page_ref.clear();
        read_reqs.emplace_back(loc_sector_no(loc) * SECTOR_LEN, size_per_io, sector_buf, u_loc_offset(loc),
                               max_node_len);
        reader->read_alloc(read_reqs, ctx, &page_ref);
        rebuild_one_node(node_id, loc, sector_buf);
        reader->deref(&page_ref, ctx);
      }
      pipeann::aligned_free(sector_buf);
      return;
    }

    const uint64_t cur_loc_snapshot = cur_loc.load();
    const uint64_t n_sectors = (cur_loc_snapshot + nnodes_per_sector - 1) / nnodes_per_sector;
    uint64_t rebuilt_nodes = 0;
    for (uint64_t sector_idx = 0; sector_idx < n_sectors; ++sector_idx) {
      const uint64_t loc_begin = sector_idx * nnodes_per_sector;
      const uint64_t loc_end = std::min<uint64_t>(cur_loc_snapshot, loc_begin + nnodes_per_sector);
      read_reqs.clear();
      page_ref.clear();
      read_reqs.emplace_back(loc_sector_no(loc_begin) * SECTOR_LEN, size_per_io, sector_buf, 0, 0);
      reader->read_alloc(read_reqs, ctx, &page_ref);

      for (uint64_t loc = loc_begin; loc < loc_end; ++loc) {
        const uint32_t node_id = loc2id(static_cast<uint32_t>(loc));
        if (node_id == kInvalidID || node_id == kAllocatedID || node_id >= existing_nodes ||
            !new_warm_graph.valid_node(node_id)) {
          continue;
        }
        rebuild_one_node(node_id, loc, sector_buf);
        ++rebuilt_nodes;
      }

      reader->deref(&page_ref, ctx);
    }

    pipeann::aligned_free(sector_buf);
    LOG(INFO) << "WarmGraph base sequential rebuild finished, rebuilt_nodes=" << rebuilt_nodes
              << ", cur_id=" << existing_nodes << ", cur_loc=" << cur_loc_snapshot;
  }

  template<typename T, typename TagT>
  bool SSDIndex<T, TagT>::warm_recover_graph_exact_from_log(const std::string &log_path) {
    if (!warm_enable) {
      return false;
    }

    warm_drain_recovery_log();
    wait_for_bg_io_tasks();

    const std::string path = log_path.empty() ? warm_recovery_logger.path() : log_path;
    if (path.empty()) {
      LOG(ERROR) << "WarmGraph exact recovery requested but log path is empty.";
      return false;
    }

    const auto start = std::chrono::high_resolution_clock::now();
    WarmGraph recovered_graph;

    const auto base_start = std::chrono::high_resolution_clock::now();
    warm_rebuild_base_from_disk_sequential(recovered_graph);
    const auto base_end = std::chrono::high_resolution_clock::now();

    const uint64_t existing_nodes = static_cast<uint64_t>(cur_id.load());
    std::vector<uint8_t> closed(existing_nodes, 0);
    const uint32_t recovery_threshold = recovered_graph.flush_threshold();
    uint64_t scanned_records = 0;
    uint64_t recovered_delta_edges = 0;
    uint64_t closed_nodes = 0;
    uint64_t closed_by_target = 0;
    uint64_t closed_by_log_flush = 0;
    uint64_t closed_by_threshold = 0;
    uint64_t skipped_edges_closed = 0;
    uint64_t skipped_edges_flush_marker = 0;
    uint16_t max_recovered_pending = 0;

    auto close_node = [&](uint32_t node_id, uint64_t &reason_counter) {
      if (node_id >= existing_nodes || closed[node_id] != 0) {
        return false;
      }
      closed[node_id] = 1;
      ++closed_nodes;
      ++reason_counter;
      return true;
    };

    const auto log_start = std::chrono::high_resolution_clock::now();
    const bool ok = WarmRecoveryLogger::read_records_reverse(path, [&](WarmRecoveryRecord &&record) {
      ++scanned_records;
      if (record.target_id >= existing_nodes) {
        return true;
      }

      std::vector<uint8_t> flushed(record.new_nhood.size(), 0);
      for (const uint8_t idx : record.flush_indices) {
        if (idx >= record.new_nhood.size()) {
          continue;
        }
        flushed[idx] = 1;
        const uint32_t src = record.new_nhood[idx];
        close_node(src, closed_by_log_flush);
      }

      for (size_t i = 0; i < record.new_nhood.size(); ++i) {
        if (flushed[i] != 0) {
          ++skipped_edges_flush_marker;
          continue;
        }
        const uint32_t src = record.new_nhood[i];
        if (src >= existing_nodes || !recovered_graph.valid_node(src)) {
          continue;
        }
        if (closed[src] != 0) {
          ++skipped_edges_closed;
          continue;
        }
        const uint16_t pending = recovered_graph.append_neighbor(src, record.target_id);
        ++recovered_delta_edges;
        max_recovered_pending = std::max(max_recovered_pending, pending);
        if (pending >= recovery_threshold) {
          close_node(src, closed_by_threshold);
        }
      }

      close_node(record.target_id, closed_by_target);
      return true;
    });
    const auto log_end = std::chrono::high_resolution_clock::now();
    if (!ok) {
      return false;
    }

    warm_graph.swap(recovered_graph);
    const auto end = std::chrono::high_resolution_clock::now();
    LOG(INFO) << "WarmGraph exact recovery finished from " << path << ": scanned_records=" << scanned_records
              << ", recovered_delta_edges=" << recovered_delta_edges << ", closed_nodes=" << closed_nodes
              << ", closed_by_target=" << closed_by_target << ", closed_by_log_flush=" << closed_by_log_flush
              << ", closed_by_threshold=" << closed_by_threshold << ", skipped_edges_closed=" << skipped_edges_closed
              << ", skipped_edges_flush_marker=" << skipped_edges_flush_marker
              << ", max_recovered_pending=" << max_recovered_pending
              << ", base_ms="
              << std::chrono::duration_cast<std::chrono::milliseconds>(base_end - base_start).count()
              << ", log_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(log_end - log_start).count()
              << ", total_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    return true;
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_initialize_graph_from_disk() {
    if (!warm_enable) {
      return;
    }

    const uint64_t existing_nodes = static_cast<uint64_t>(this->cur_id.load());
    if (existing_nodes == 0) {
      return;
    }

    const double cap_factor = std::max(1.0, static_cast<double>(warm_capacity_factor));
    warm_max_nodes = static_cast<uint64_t>(std::ceil(existing_nodes * cap_factor));
    warm_max_nodes = std::max<uint64_t>(warm_max_nodes, existing_nodes + 1);

    warm_graph.init(warm_max_nodes, warm_block_capacity, warm_block_base_k, warm_flush_threshold);
    warm_block_capacity = warm_graph.capacity();
    warm_block_base_k = warm_graph.base_k();
    warm_flush_threshold = warm_graph.flush_threshold();

    LOG(INFO) << "WarmANN graph init: existing=" << existing_nodes << ", reserved=" << warm_max_nodes
              << ", C=" << warm_block_capacity << ", base_k=" << warm_block_base_k
              << ", threshold=" << warm_flush_threshold;

#pragma omp parallel
    {
      void *ctx = reader->get_ctx();
      char *sector_buf = nullptr;
      pipeann::alloc_aligned((void **) &sector_buf, size_per_io, SECTOR_LEN);

      std::vector<IORequest> read_reqs;
      read_reqs.reserve(1);
      std::vector<uint64_t> page_ref;
      std::vector<uint32_t> base_neighbors;

#pragma omp for schedule(dynamic, 1024)
      for (int64_t i = 0; i < static_cast<int64_t>(existing_nodes); ++i) {
        const uint32_t node_id = static_cast<uint32_t>(i);
        const uint32_t loc = id2loc(node_id);

        read_reqs.clear();
        read_reqs.emplace_back(loc_sector_no(loc) * SECTOR_LEN, size_per_io, sector_buf, u_loc_offset(loc), max_node_len);
        reader->read_alloc(read_reqs, ctx, &page_ref);

        char *node_disk_buf = offset_to_loc(sector_buf, loc);
        unsigned *node_nhood = offset_to_node_nhood(node_disk_buf);
        const uint32_t nnbrs = *node_nhood;
        const uint32_t keep = std::min<uint32_t>(nnbrs, warm_block_base_k);

        base_neighbors.assign(node_nhood + 1, node_nhood + 1 + keep);
        warm_graph.reset_base_neighbors(node_id, base_neighbors);

        reader->deref(&page_ref, ctx);
        page_ref.clear();
      }

      pipeann::aligned_free(sector_buf);
    }

    LOG(INFO) << "WarmANN warm graph bootstrap finished.";
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_collect_flush_nodes(const std::vector<uint32_t> &new_nhood, uint32_t target_id,
                                                   std::vector<uint32_t> &flush_nodes) {
    flush_nodes.clear();

    if (!warm_enable) {
      flush_nodes = new_nhood;
      std::sort(flush_nodes.begin(), flush_nodes.end());
      flush_nodes.erase(std::unique(flush_nodes.begin(), flush_nodes.end()), flush_nodes.end());
      return;
    }

    if (target_id < warm_max_nodes) {
      warm_graph.reset_base_neighbors(target_id, new_nhood);
    } else {
      bool expected = false;
      if (warm_capacity_warned.compare_exchange_strong(expected, true, std::memory_order_acq_rel,
                                                       std::memory_order_relaxed)) {
      LOG(WARNING) << "WarmANN capacity exceeded at target_id=" << target_id
                   << ". Falling back to disk-only updates for overflowing nodes.";
      }
    }

    std::unordered_set<uint32_t> flush_set;
    for (const uint32_t nbr : new_nhood) {
      if (!warm_graph.valid_node(nbr)) {
        continue;
      }

      const uint16_t pending = warm_graph.append_neighbor(nbr, target_id);
      if (pending >= warm_graph.flush_threshold() && warm_graph.try_set_flush_queued(nbr)) {
        flush_set.insert(nbr);
      }
    }

    flush_nodes.reserve(flush_set.size());
    for (const uint32_t id : flush_set) {
      flush_nodes.push_back(id);
    }
    std::sort(flush_nodes.begin(), flush_nodes.end());
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_build_flushed_nhood(uint32_t node_id, const uint32_t *disk_nbrs, uint32_t disk_degree,
                                                   uint32_t appended_id, QueryBuffer<T> *thread_data,
                                                   std::vector<uint32_t> &out_nhood) {
    out_nhood.clear();

    auto push_unique = [](std::vector<uint32_t> &dest, uint32_t id) {
      if (std::find(dest.begin(), dest.end(), id) == dest.end()) {
        dest.push_back(id);
      }
    };

    if (!warm_enable || !warm_graph.valid_node(node_id)) {
      for (uint32_t i = 0; i < disk_degree; ++i) {
        push_unique(out_nhood, disk_nbrs[i]);
      }
      push_unique(out_nhood, appended_id);

      if (out_nhood.size() > this->range) {
        std::vector<float> dists(out_nhood.size(), 0.0f);
        auto *scratch = thread_data->aligned_pq_coord_scratch;
        compute_pq_dists(node_id, out_nhood.data(), dists.data(), (_u32) out_nhood.size(), scratch);

        std::vector<Neighbor> pool(out_nhood.size());
        for (uint32_t i = 0; i < out_nhood.size(); ++i) {
          pool[i].id = out_nhood[i];
          pool[i].distance = dists[i];
        }
        std::sort(pool.begin(), pool.end());
        this->prune_neighbors_pq(pool, out_nhood, scratch);
      }
      return;
    }

    if (warm_flush_prune_mode == 1) {
      std::vector<uint32_t> base;
      base.reserve(this->range + 1);

      for (uint32_t i = 0; i < disk_degree; ++i) {
        push_unique(base, disk_nbrs[i]);
        if (base.size() == this->range) {
          break;
        }
      }

      std::vector<uint32_t> delta_neighbors;
      warm_graph.snapshot_delta_neighbors(node_id, delta_neighbors);
      if (std::find(delta_neighbors.begin(), delta_neighbors.end(), appended_id) == delta_neighbors.end()) {
        delta_neighbors.push_back(appended_id);
      }

      auto *scratch = thread_data->aligned_pq_coord_scratch;
      for (const uint32_t delta_id : delta_neighbors) {
        if (delta_id == node_id || std::find(base.begin(), base.end(), delta_id) != base.end()) {
          continue;
        }

        if (base.size() < this->range) {
          base.push_back(delta_id);
          continue;
        }

        std::vector<uint32_t> merged = base;
        merged.push_back(delta_id);

        if (merged.size() == this->range + 1) {
          std::vector<float> delta_to_all(merged.size(), 0.0f);
          std::vector<float> node_to_all(merged.size(), 0.0f);
          compute_pq_dists(delta_id, merged.data(), delta_to_all.data(), (_u32) merged.size(), scratch);
          compute_pq_dists(node_id, merged.data(), node_to_all.data(), (_u32) merged.size(), scratch);

          std::vector<TriangleNeighbor> tri_pool(merged.size());
          for (uint32_t i = 0; i < merged.size(); ++i) {
            tri_pool[i].id = merged[i];
            tri_pool[i].tgt_dis = delta_to_all[i];
            tri_pool[i].distance = node_to_all[i];
          }
          std::sort(tri_pool.begin(), tri_pool.end());

          int tgt_idx = -1;
          for (int i = 0; i < (int) tri_pool.size(); ++i) {
            if (tri_pool[i].id == delta_id) {
              tgt_idx = i;
              break;
            }
          }

          if (tgt_idx != -1) {
            this->delta_prune_neighbors_pq(tri_pool, base, scratch, tgt_idx);
            continue;
          }
        }

        std::vector<float> dists(merged.size(), 0.0f);
        compute_pq_dists(node_id, merged.data(), dists.data(), (_u32) merged.size(), scratch);

        std::vector<Neighbor> pool(merged.size());
        for (uint32_t i = 0; i < merged.size(); ++i) {
          pool[i].id = merged[i];
          pool[i].distance = dists[i];
        }
        std::sort(pool.begin(), pool.end());
        this->prune_neighbors_pq(pool, base, scratch);
      }

      out_nhood = std::move(base);
    } else {
      std::vector<uint32_t> merged;
      merged.reserve(disk_degree + warm_block_capacity);

      for (uint32_t i = 0; i < disk_degree; ++i) {
        push_unique(merged, disk_nbrs[i]);
      }

      std::vector<uint32_t> warm_neighbors;
      warm_graph.snapshot_neighbors(node_id, warm_neighbors);
      for (const uint32_t id : warm_neighbors) {
        if (id != node_id) {
          push_unique(merged, id);
        }
      }
      push_unique(merged, appended_id);

      if (merged.size() <= this->range) {
        out_nhood = std::move(merged);
      } else {
        std::vector<float> dists(merged.size(), 0.0f);
        auto *scratch = thread_data->aligned_pq_coord_scratch;
        compute_pq_dists(node_id, merged.data(), dists.data(), (_u32) merged.size(), scratch);

        std::vector<Neighbor> pool(merged.size());
        for (uint32_t i = 0; i < merged.size(); ++i) {
          pool[i].id = merged[i];
          pool[i].distance = dists[i];
        }
        std::sort(pool.begin(), pool.end());
        this->prune_neighbors_pq(pool, out_nhood, scratch);
      }
    }

    warm_graph.reset_base_neighbors(node_id, out_nhood);
    warm_graph.clear_flush_queued(node_id);
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::warm_build_graph_after_delete_merge(
      uint64_t old_cur_id, const libcuckoo::cuckoohash_map<uint32_t, uint32_t> &id_map,
      WarmGraph &new_warm_graph) {
    if (!warm_enable || warm_max_nodes == 0) {
      return;
    }

    new_warm_graph.init(warm_max_nodes, warm_block_capacity, warm_block_base_k, warm_flush_threshold);

    std::vector<uint32_t> old_neighbors;
    std::vector<uint32_t> new_neighbors;
    old_neighbors.reserve(warm_block_capacity);
    new_neighbors.reserve(warm_block_capacity);

    const uint64_t old_limit = std::min<uint64_t>(old_cur_id, warm_graph.size());
    for (uint64_t old_id64 = 0; old_id64 < old_limit; ++old_id64) {
      const uint32_t old_id = static_cast<uint32_t>(old_id64);
      uint32_t new_id = 0;
      if (!id_map.find(old_id, new_id) || !new_warm_graph.valid_node(new_id)) {
        continue;
      }

      warm_graph.snapshot_neighbors(old_id, old_neighbors);
      new_neighbors.clear();

      for (const uint32_t old_nbr : old_neighbors) {
        uint32_t new_nbr = 0;
        if (!id_map.find(old_nbr, new_nbr) || new_nbr == new_id || !new_warm_graph.valid_node(new_nbr)) {
          continue;
        }
        if (std::find(new_neighbors.begin(), new_neighbors.end(), new_nbr) == new_neighbors.end()) {
          new_neighbors.push_back(new_nbr);
        }
      }

      new_warm_graph.reset_base_neighbors(new_id, new_neighbors);
    }
  }

  template class SSDIndex<float>;
  template class SSDIndex<_s8>;
  template class SSDIndex<_u8>;

}  // namespace pipeann
