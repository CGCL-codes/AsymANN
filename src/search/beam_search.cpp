#include "aligned_file_reader.h"
#include "libcuckoo/cuckoohash_map.hh"
#include "ssd_index.h"
#include <malloc.h>
#include <algorithm>
#include <filesystem>

#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <tuple>
#include "timer.h"
#include "tsl/robin_map.h"
#include "utils.h"
#include "v2/page_cache.h"

#include <unistd.h>
#include <sys/syscall.h>
#include "linux_aligned_file_reader.h"

namespace pipeann {
  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::do_beam_search(const T *query1, uint32_t mem_L, uint32_t l_search, const uint32_t beam_width,
                                         std::vector<Neighbor> &expanded_nodes_info,
                                         tsl::robin_map<uint32_t, T *> *coord_map, QueryStats *stats,
                                         tsl::robin_set<uint32_t> *exclude_nodes, bool dyn_search_l,
                                         std::vector<uint64_t> *passthrough_page_ref) {
    uint32_t original_l_search = l_search;
    auto diskSearchBegin = std::chrono::high_resolution_clock::now();

    auto pop_buf_start = std::chrono::high_resolution_clock::now();
    auto query_buf = pop_query_buf(query1);
    auto pop_buf_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->pop_query_buf_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(pop_buf_end - pop_buf_start).count();
    }
    void *ctx = reader->get_ctx();

    const T *query = query_buf->aligned_query_T;

    // reset query
    query_buf->reset();

    // pointers to buffers for data
    T *data_buf = query_buf->coord_scratch;
    _u64 &data_buf_idx = query_buf->coord_idx;
    _mm_prefetch((char *) data_buf, _MM_HINT_T1);

    // sector scratch
    char *sector_scratch = query_buf->sector_scratch;
    _u64 &sector_scratch_idx = query_buf->sector_idx;

    // query <-> PQ chunk centers distances
    float *pq_dists = query_buf->aligned_pqtable_dist_scratch;
    pq_table.populate_chunk_distances(query, pq_dists);

    // query <-> neighbor list
    float *dist_scratch = query_buf->aligned_dist_scratch;
    _u8 *pq_coord_scratch = query_buf->aligned_pq_coord_scratch;

    // Keep async beam disabled for passthrough search used by insertion path.
    const bool async_mode = this->async_beam_enable && (passthrough_page_ref == nullptr);

    // lambda to batch compute query<-> node distances in PQ space
    auto compute_dists = [this, pq_coord_scratch, pq_dists](const unsigned *ids, const _u64 n_ids, float *dists_out) {
      ::aggregate_coords(ids, n_ids, this->data.data(), this->n_chunks, pq_coord_scratch);
      ::pq_dist_lookup(pq_coord_scratch, n_ids, this->n_chunks, pq_dists, dists_out);
    };

    Timer query_timer, io_timer, cpu_timer;
    std::vector<Neighbor> retset;
    retset.resize(mem_L + 10 * l_search);
    tsl::robin_set<_u64> visited(4096);

    // re-naming `expanded_nodes_info` to not change rest of the code
    std::vector<Neighbor> &full_retset = expanded_nodes_info;
    full_retset.reserve(10 * l_search);
    _u32 best_medoid = medoids[0];

    unsigned cur_list_size = 0;
    auto compute_and_add_to_retset = [&](const unsigned *node_ids, const _u64 n_ids) {
      compute_dists(node_ids, n_ids, dist_scratch);
      for (_u64 i = 0; i < n_ids; ++i) {
        retset[cur_list_size].id = node_ids[i];
        retset[cur_list_size].distance = dist_scratch[i];
        retset[cur_list_size++].flag = true;
        visited.insert(node_ids[i]);
      }
    };

    if (mem_L) {
      std::vector<unsigned> mem_tags(mem_L);
      std::vector<float> mem_dists(mem_L);
      mem_index_->search_with_tags(query, mem_L, mem_L, mem_tags.data(), mem_dists.data());
      compute_and_add_to_retset(mem_tags.data(), std::min((unsigned) mem_L, (unsigned) l_search));
    } else if (warm_enable && warm_prebeam_enable) {
      auto warm_prebeam_start = std::chrono::high_resolution_clock::now();
      std::vector<uint32_t> warm_seeds = warm_prebeam_search(query, query_buf, l_search, stats, exclude_nodes);
      auto warm_prebeam_end = std::chrono::high_resolution_clock::now();
      if (stats != nullptr) {
        stats->warm_prebeam_us +=
            (double) std::chrono::duration_cast<std::chrono::microseconds>(warm_prebeam_end - warm_prebeam_start)
                .count();
      }
      if (!warm_seeds.empty()) {
        compute_and_add_to_retset(warm_seeds.data(), std::min((unsigned) warm_seeds.size(), (unsigned) l_search));
      } else {
        compute_and_add_to_retset(&best_medoid, 1);
      }
    } else {
      // Do not use optimized start point.
      compute_and_add_to_retset(&best_medoid, 1);
    }

    std::sort(retset.begin(), retset.begin() + cur_list_size);

    unsigned cmps = 0;
    unsigned hops = 0;
    unsigned num_ios = 0;
    unsigned k = 0;

    // cleared every iteration
    std::vector<unsigned> frontier;
    using fnhood_t = std::tuple<unsigned, unsigned, char *>;
    std::vector<fnhood_t> frontier_nhoods;
    std::vector<IORequest> frontier_read_reqs;
    std::vector<uint32_t> vec_rdlocks;

    std::vector<uint64_t> new_page_ref{};
    std::vector<uint64_t> &page_ref = passthrough_page_ref ? *passthrough_page_ref : new_page_ref;

    auto process_frontier_node = [&](const fnhood_t &frontier_nhood, unsigned &nk) {
      auto node_cmp_start = std::chrono::high_resolution_clock::now();

      auto [id, loc, sector_buf] = frontier_nhood;
      char *node_disk_buf = offset_to_loc(sector_buf, loc);
      unsigned *node_buf = offset_to_node_nhood(node_disk_buf);
      _u64 nnbrs = (_u64) (*node_buf);
      T *node_fp_coords = offset_to_node_coords(node_disk_buf);
      assert(data_buf_idx < MAX_N_CMPS);

      T *node_fp_coords_copy = data_buf + (data_buf_idx * aligned_dim);
      data_buf_idx++;
      memcpy(node_fp_coords_copy, node_fp_coords, data_dim * sizeof(T));
      float cur_expanded_dist = dist_cmp->compare(query, node_fp_coords_copy, (unsigned) aligned_dim);

      if (coord_map != nullptr) {
        coord_map->insert(std::make_pair(id, node_fp_coords_copy));
      }
      full_retset.push_back(Neighbor(id, cur_expanded_dist, true));

      unsigned *node_nbrs = (node_buf + 1);

      if (stats != nullptr) {
        auto node_cmp_end = std::chrono::high_resolution_clock::now();
        stats->node_cmp_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(node_cmp_end - node_cmp_start).count();
      }

      // compute node_nbrs <-> query dist in PQ space
      cpu_timer.reset();
      compute_dists(node_nbrs, nnbrs, dist_scratch);
      if (stats != nullptr) {
        stats->n_cmps += (double) nnbrs;
        stats->cpu_us += (double) cpu_timer.elapsed();
      }

      cpu_timer.reset();
      // process prefetch-ed nhood
      for (_u64 m = 0; m < nnbrs; ++m) {
        unsigned nbr_id = node_nbrs[m];
        if (unlikely(nbr_id > this->cur_id)) {
          LOG(ERROR) << "ID is larger than current ID, " << nbr_id << " vs " << this->cur_id;
          crash();
        }
        if (visited.find(nbr_id) != visited.end()) {
          continue;
        }

        visited.insert(nbr_id);
        cmps++;
        float dist = dist_scratch[m];
        if (stats != nullptr) {
          stats->n_cmps++;
        }
        if (dist >= retset[cur_list_size - 1].distance && (cur_list_size == l_search)) {
          continue;
        }
        Neighbor nn(nbr_id, dist, true);

        auto r = InsertIntoPool(retset.data(), cur_list_size, nn);

        if (cur_list_size < l_search) {
          ++cur_list_size;
          if (unlikely(cur_list_size >= retset.size())) {
            retset.resize(2 * cur_list_size);
          }
        }

        if (r < nk) {
          nk = r;  // best position updated by neighbors of this node.
        }
      }

      if (dyn_search_l && exclude_nodes != nullptr) {
        std::shared_lock deletion_guard(delete_lock);
        // l_search monotonically increases to handle deleted nodes.
        _u32 tot = 0, cur = 0;
        for (cur = 0; cur < cur_list_size; ++cur) {
          uint32_t tag = id2tag(retset[cur].id);
          if (exclude_nodes->find(tag) == exclude_nodes->end()) {
            ++tot;
            if (tot == original_l_search) {
              break;
            }
          }
        }
        // cur is the stopped index (cur + 1 is the length it should be)
        l_search = std::max(original_l_search, cur + 1);
      }

      if (stats != nullptr) {
        stats->cpu_us += (double) cpu_timer.elapsed();
      }
    };

    if (async_mode) {
      struct InflightNode {
        uint32_t id;
        uint32_t loc;
        uint32_t slot_idx;
      };

      std::vector<InflightNode> inflight_nodes;
      inflight_nodes.reserve(std::min<uint32_t>((uint32_t) MAX_N_SECTOR_READS, (uint32_t) beam_width));

      std::vector<uint32_t> free_slots;
      free_slots.reserve(MAX_N_SECTOR_READS);
      for (uint32_t i = 0; i < MAX_N_SECTOR_READS; ++i) {
        free_slots.push_back(i);
      }

      auto has_pending_flagged = [&]() {
        for (uint32_t i = 0; i < cur_list_size; ++i) {
          if (retset[i].flag) {
            return true;
          }
        }
        return false;
      };

      auto submit_candidates = [&](uint32_t submit_budget) {
        uint32_t submitted = 0;
        if (submit_budget == 0 || free_slots.empty()) {
          return submitted;
        }

        for (uint32_t marker = 0; marker < cur_list_size && submitted < submit_budget && !free_slots.empty();
             ++marker) {
          if (!retset[marker].flag) {
            continue;
          }

          uint32_t id = retset[marker].id;

          // Do not block while other async reads hold idx locks; insertions acquire lock batches in ID order.
          auto idx_lock_start = std::chrono::high_resolution_clock::now();
          int lock_result = idx_lock_table.tryrdlock(id);
          auto idx_lock_end = std::chrono::high_resolution_clock::now();
          if (stats != nullptr) {
            stats->idx_lock_wait_us +=
                (double) std::chrono::duration_cast<std::chrono::microseconds>(idx_lock_end - idx_lock_start).count();
          }
          if (lock_result != 0) {
            continue;
          }

          uint32_t loc = id;
#ifndef NO_MAPPING
          if (!this->id2loc_.find(id, loc)) {
            retset[marker].flag = false;
            idx_lock_table.unlock(id);
            continue;
          }
#endif

          retset[marker].flag = false;
          uint32_t slot_idx = free_slots.back();
          free_slots.pop_back();

          char *sector_buf = sector_scratch + slot_idx * size_per_io;
          uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;

          IORequest &req = query_buf->reqs[slot_idx];
          req = IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len);
          reader->send_read_no_alloc(req, ctx);

          inflight_nodes.push_back(InflightNode{id, loc, slot_idx});
          submitted++;

          if (stats != nullptr) {
            stats->n_4k++;
            stats->n_ios++;
          }
          num_ios++;
        }

        return submitted;
      };

      auto process_ready_nodes = [&](uint32_t &nk_tick) {
        uint32_t ready_now = 0;
        for (size_t i = 0; i < inflight_nodes.size();) {
          auto &node = inflight_nodes[i];
          IORequest &req = query_buf->reqs[node.slot_idx];
          if (!req.finished) {
            ++i;
            continue;
          }

          fnhood_t frontier_nhood = std::make_tuple(node.id, node.loc, (char *) req.buf);
          process_frontier_node(frontier_nhood, nk_tick);

          idx_lock_table.unlock(node.id);
          free_slots.push_back(node.slot_idx);

          inflight_nodes[i] = inflight_nodes.back();
          inflight_nodes.pop_back();
          ready_now++;
        }
        return ready_now;
      };

      bool stop_submit = false;
      while (true) {
        auto nk = cur_list_size;
        bool progressed = false;

        if (!stop_submit) {
          uint32_t inflight_limit = std::max<uint32_t>(
              1, std::min<uint32_t>((uint32_t) MAX_N_SECTOR_READS, (uint32_t) beam_width));
          if (inflight_nodes.size() < inflight_limit) {
            uint32_t budget = inflight_limit - (uint32_t) inflight_nodes.size();
            uint32_t submitted = submit_candidates(budget);
            if (submitted > 0) {
              progressed = true;
              hops++;
              if (stats != nullptr) {
                stats->n_hops++;
              }
            }
          }
        }

        auto poll_start = std::chrono::high_resolution_clock::now();
        reader->poll_all(ctx);
        auto poll_end = std::chrono::high_resolution_clock::now();
        double poll_us = (double) std::chrono::duration_cast<std::chrono::microseconds>(poll_end - poll_start).count();
        if (stats != nullptr) {
          stats->io_us += poll_us;
          stats->async_poll_us += poll_us;
        }

        uint32_t ready_now = process_ready_nodes(nk);
        if (ready_now > 0) {
          progressed = true;
        }

        if (stats != nullptr) {
          stats->async_inflight_max = std::max(stats->async_inflight_max, (double) inflight_nodes.size());
          stats->async_ready_max = std::max(stats->async_ready_max, (double) ready_now);
        }

        if (!progressed && !inflight_nodes.empty()) {
          auto wait_start = std::chrono::high_resolution_clock::now();
          reader->poll_wait(ctx);
          auto wait_end = std::chrono::high_resolution_clock::now();
          double wait_us =
              (double) std::chrono::duration_cast<std::chrono::microseconds>(wait_end - wait_start).count();
          if (stats != nullptr) {
            stats->io_us += wait_us;
            stats->async_poll_us += wait_us;
          }

          uint32_t ready_after_wait = process_ready_nodes(nk);
          if (ready_after_wait > 0) {
            progressed = true;
          }
          if (stats != nullptr) {
            stats->async_ready_max = std::max(stats->async_ready_max, (double) ready_after_wait);
            stats->async_inflight_max = std::max(stats->async_inflight_max, (double) inflight_nodes.size());
          }
        }

        if (nk <= k) {
          k = nk;
        } else if (progressed) {
          ++k;
        }

        if (stats != nullptr && stats->n_current_used != 0) {
          auto diskSearchEnd = std::chrono::high_resolution_clock::now();
          double elapsedSeconds =
              std::chrono::duration_cast<std::chrono::milliseconds>(diskSearchEnd - diskSearchBegin).count();
          if (elapsedSeconds >= stats->n_current_used) {
            stop_submit = true;
          }
        }

        if (stop_submit && inflight_nodes.empty()) {
          break;
        }

        auto pending_scan_start = std::chrono::high_resolution_clock::now();
        bool has_pending = has_pending_flagged();
        auto pending_scan_end = std::chrono::high_resolution_clock::now();
        if (stats != nullptr) {
          stats->pending_scan_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(pending_scan_end - pending_scan_start).count();
        }
        if (!has_pending && inflight_nodes.empty()) {
          break;
        }
        if (!progressed && inflight_nodes.empty()) {
          std::this_thread::yield();
        }
      }

      // Drain safety: ensure no lock is leaked on exceptional control flow.
      for (const auto &node : inflight_nodes) {
        idx_lock_table.unlock(node.id);
      }
      inflight_nodes.clear();
    } else {
      while (k < cur_list_size) {
        auto nk = cur_list_size;
        // clear iteration state
        frontier.clear();
        frontier_nhoods.clear();
        frontier_read_reqs.clear();
        vec_rdlocks.clear();
        sector_scratch_idx = 0;
        // find new beam
        // WAS: _u64 marker = k - 1;
        _u32 marker = k;
        _u32 num_seen = 0;
        while (marker < cur_list_size && frontier.size() < beam_width && num_seen < beam_width) {
          if (retset[marker].flag) {
            num_seen++;
            frontier.push_back(retset[marker].id);
            retset[marker].flag = false;
          }
          marker++;
        }

        // read nhoods of frontier ids
        std::vector<uint32_t> locked;
        if (!frontier.empty()) {
          std::vector<uint32_t> disk_frontier;
          disk_frontier.reserve(frontier.size());
#ifdef NO_MAPPING
          disk_frontier = frontier;
#else
          for (const auto id : frontier) {
            uint32_t loc_probe = 0;
            if (this->id2loc_.find(id, loc_probe)) {
              disk_frontier.push_back(id);
            }
          }
#endif

          if (disk_frontier.empty()) {
            ++k;
            continue;
          }

          if (stats != nullptr)
            stats->n_hops++;
          auto idx_lock_start = std::chrono::high_resolution_clock::now();
          locked = this->lock_idx(idx_lock_table, kInvalidID, disk_frontier, true);
          auto idx_lock_end = std::chrono::high_resolution_clock::now();
          if (stats != nullptr) {
            stats->idx_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(idx_lock_end - idx_lock_start).count();
          }
          for (_u64 i = 0; i < disk_frontier.size(); i++) {
            uint32_t id = disk_frontier[i];
            uint32_t loc = this->id2loc(id);
            uint64_t offset = loc_sector_no(loc) * SECTOR_LEN;
            auto sector_buf = sector_scratch + sector_scratch_idx * size_per_io;
            fnhood_t fnhood = std::make_tuple(id, loc, sector_buf);
            sector_scratch_idx++;
            frontier_nhoods.push_back(fnhood);
            frontier_read_reqs.emplace_back(IORequest(offset, size_per_io, sector_buf, u_loc_offset(loc), max_node_len));
            if (stats != nullptr) {
              stats->n_4k++;
              stats->n_ios++;
            }
            num_ios++;
          }

          io_timer.reset();
#ifdef DIRECT_READ_CC
          reader->read(frontier_read_reqs, ctx);
#else
          reader->read_alloc(frontier_read_reqs, ctx, &page_ref);
#endif

          if (stats != nullptr) {
            stats->io_us += (double) io_timer.elapsed();
          }

          this->unlock_idx(idx_lock_table, locked);
        }

        for (auto &frontier_nhood : frontier_nhoods) {
          process_frontier_node(frontier_nhood, nk);
        }

        if (nk <= k)
          k = nk;  // k is the best position in retset updated in this round.
        else
          ++k;

        hops++;
        if (stats != nullptr && stats->n_current_used != 0) {
          auto diskSearchEnd = std::chrono::high_resolution_clock::now();
          double elapsedSeconds =
              std::chrono::duration_cast<std::chrono::milliseconds>(diskSearchEnd - diskSearchBegin).count();
          if (elapsedSeconds >= stats->n_current_used)
            break;
        }
      }
    }
    // re-sort by distance
    auto resort_start = std::chrono::high_resolution_clock::now();
    std::sort(full_retset.begin(), full_retset.end(),
              [](const Neighbor &left, const Neighbor &right) { return left < right; });
    auto resort_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->final_resort_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(resort_end - resort_start).count();
    }

    auto cleanup_start = std::chrono::high_resolution_clock::now();
    if (passthrough_page_ref == nullptr) {
      reader->deref(&page_ref, ctx);
    }
    push_query_buf(query_buf);
    auto cleanup_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->cleanup_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(cleanup_end - cleanup_start).count();
    }

    if (stats != nullptr) {
      stats->total_us = (double) query_timer.elapsed();
    }
  }

  template<typename T, typename TagT>
  size_t SSDIndex<T, TagT>::beam_search(const T *query, const _u64 k_search, const _u32 mem_L, const _u64 l_search,
                                        TagT *res_tags, float *distances, const _u64 beam_width, QueryStats *stats,
                                        tsl::robin_set<uint32_t> *deleted_nodes, bool dyn_search_l) {
    // iterate to fixed point
    auto merge_lock_start = std::chrono::high_resolution_clock::now();
    std::shared_lock lk(merge_lock);
    auto merge_lock_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->merge_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(merge_lock_end - merge_lock_start).count();
    }
    std::vector<Neighbor> expanded_nodes_info;
    this->do_beam_search(query, mem_L, (_u32) l_search, (_u32) beam_width, expanded_nodes_info, nullptr, stats,
                         deleted_nodes, dyn_search_l);
    _u64 res_count = 0;
    std::shared_lock deletion_guard(delete_lock);
    const _u64 candidates_to_scan =
        deleted_nodes == nullptr ? std::min<_u64>(l_search, expanded_nodes_info.size()) : expanded_nodes_info.size();
    for (_u64 i = 0; i < candidates_to_scan && res_count < k_search; i++) {
      TagT tag = id2tag(expanded_nodes_info[i].id);
      if (deleted_nodes != nullptr && deleted_nodes->find(tag) != deleted_nodes->end()) {
        continue;
      }
      res_tags[res_count] = tag;
      distances[res_count] = expanded_nodes_info[i].distance;
      res_count++;
    }
    return res_count;
  }

  template class SSDIndex<float>;
  template class SSDIndex<_s8>;
  template class SSDIndex<_u8>;
}  // namespace pipeann
