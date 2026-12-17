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
  int SSDIndex<T, TagT>::insert_in_place(const T *point, const TagT &tag, tsl::robin_set<uint32_t> *deletion_set,
                                         InsertStats *stats) {
    auto insert_start_time = std::chrono::high_resolution_clock::now();
    auto pop_buf_start = std::chrono::high_resolution_clock::now();
    QueryBuffer<T> *read_data = this->pop_query_buf(nullptr);
    auto pop_buf_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->pop_query_buf_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(pop_buf_end - pop_buf_start).count();
    }
    void *ctx = reader->get_ctx();

    uint32_t target_id = cur_id++;
    // write PQ.

    auto pq_deflate_start = std::chrono::high_resolution_clock::now();
    std::vector<uint8_t> pq_coords = deflate_vector(point);
    auto pq_deflate_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->pq_deflate_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(pq_deflate_end - pq_deflate_start).count();
    }
    
    uint64_t pq_offset = target_id * n_chunks;
    {
      auto pq_lock_start = std::chrono::high_resolution_clock::now();
      static std::mutex pq_mu;
      std::lock_guard<std::mutex> lock(pq_mu);
      auto pq_lock_end = std::chrono::high_resolution_clock::now();
      if (stats != nullptr) {
        stats->pq_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(pq_lock_end - pq_lock_start).count();
      }
      if (this->data.size() < pq_offset + n_chunks) {
        // After compaction even a single one-byte PQ code must be able to grow.
        this->data.resize(std::max<uint64_t>(pq_offset + n_chunks, data.size() + data.size() / 2));
      }
      auto memcpy_start = std::chrono::high_resolution_clock::now();
      memcpy(this->data.data() + pq_offset, pq_coords.data(), n_chunks);
      auto memcpy_end = std::chrono::high_resolution_clock::now();
      if (stats != nullptr) {
        stats->memcpy_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(memcpy_end - memcpy_start).count();
      }
    }

    std::vector<Neighbor> exp_node_info;
    tsl::robin_map<uint32_t, T *> coord_map;
    coord_map.reserve(2 * this->l_index);

    std::vector<uint64_t> page_ref{};
    auto beam_search_start = std::chrono::high_resolution_clock::now();
    this->do_beam_search(point, 0, l_index, beam_width, exp_node_info, &coord_map, nullptr, deletion_set, false,
                         &page_ref);
    auto beam_search_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->beam_search_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(beam_search_end - beam_search_start).count();
    }
    
    // {
    //   std::vector<float> beam_dists;
    //   for (const auto &nbr : exp_node_info) {
    //     beam_dists.push_back(nbr.distance);
    //   }
    //   std::sort(beam_dists.begin(), beam_dists.end());
    //   std::stringstream ss;
    //   ss << "Target ID " << target_id << " - After beam_search (" << beam_dists.size() << " neighbors), distances: [";
    //   for (size_t i = 0; i < beam_dists.size(); ++i) {
    //     if (i > 0) ss << ", ";
    //     ss << beam_dists[i];
    //   }
    //   ss << "]";
    //   LOG(INFO) << ss.str();
    // }

    std::vector<uint32_t> new_nhood;
    auto prune_start = std::chrono::high_resolution_clock::now();
    prune_neighbors(coord_map, exp_node_info, new_nhood);
    auto prune_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->prune_neighbors_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(prune_end - prune_start).count();
    }

    std::vector<uint32_t> flush_nhood;
    warm_collect_flush_nodes(new_nhood, target_id, flush_nhood);
    if (warm_recovery_log_enable) {
      auto warm_recovery_log_start = std::chrono::high_resolution_clock::now();
      warm_recovery_logger.append_insert(target_id, new_nhood, flush_nhood);
      auto warm_recovery_log_end = std::chrono::high_resolution_clock::now();
      if (stats != nullptr) {
        stats->warm_recovery_log_us +=
            (double) std::chrono::duration_cast<std::chrono::microseconds>(warm_recovery_log_end -
                                                                            warm_recovery_log_start)
                .count();
      }
    }

    // {
    //   std::unordered_map<uint32_t, float> id_to_dist;
    //   for (const auto &nbr : exp_node_info) {
    //     id_to_dist[nbr.id] = nbr.distance;
    //   }
    //   std::vector<float> pruned_dists;
    //   for (const auto &id : new_nhood) {
    //     pruned_dists.push_back(id_to_dist[id]);
    //   }
    //   std::sort(pruned_dists.begin(), pruned_dists.end());
    //   std::stringstream ss;
    //   ss << "Target ID " << target_id << " - After prune_neighbors (" << pruned_dists.size() << " neighbors), distances: [";
    //   for (size_t i = 0; i < pruned_dists.size(); ++i) {
    //     if (i > 0) ss << ", ";
    //     ss << pruned_dists[i];
    //   }
    //   ss << "]";
    //   LOG(INFO) << ss.str();
    // }

    // locs[flush_nhood.size()] is the target, locs[0:flush_nhood.size() - 1] are flushed neighbors.
    // lock the pages to write
    std::set<uint64_t> pages_need_to_read;

#ifdef IN_PLACE_RECORD_UPDATE
    std::vector<uint64_t> locs;
    for (auto &nbr : flush_nhood) {
      locs.emplace_back(id2loc(nbr));
      pages_need_to_read.insert(node_sector_no(nbr));
    }
    locs.push_back(target_id);
    pages_need_to_read.insert(loc_sector_no(target_id));
    id2loc_.insert_or_assign(target_id, target_id);

    // update loc2id, target_id <-> target_id.
    cur_loc++;  // for target ID, atomic update.
    set_loc2id(target_id, target_id);
#else
    auto alloc_loc_start = std::chrono::high_resolution_clock::now();
    auto locs = this->alloc_loc(flush_nhood.size() + 1, page_ref, pages_need_to_read);
    auto alloc_loc_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->alloc_loc_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(alloc_loc_end - alloc_loc_start).count();
    }
#endif

    std::set<uint64_t> pages_to_rmw_set;
    for (auto &loc : locs) {
      pages_to_rmw_set.insert(loc_sector_no(loc));
    }
    std::vector<IORequest> pages_to_rmw;
    // ordered because of std::set
    for (auto &page_no : pages_to_rmw_set) {
      pages_to_rmw.push_back(IORequest(page_no * SECTOR_LEN, size_per_io, nullptr, 0, 0));
    }
    // lock the target and the neighbor ids (ensure that sector_no does not change).
    auto page_lock_start = std::chrono::high_resolution_clock::now();
    auto pages_locked = v2::lockReqs(this->page_lock_table, pages_to_rmw);
    auto page_lock_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->page_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(page_lock_end - page_lock_start).count();
    }
    
    auto vec_lock_start = std::chrono::high_resolution_clock::now();
    lock_vec(vec_lock_table, target_id, flush_nhood);
    auto vec_lock_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->vec_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(vec_lock_end - vec_lock_start).count();
    }

    // re-read the candidate pages (mostly in the cache).
    std::unordered_map<uint32_t, char *> page_buf_map;

    auto &update_buf = read_data->update_buf;
    std::vector<IORequest> reads, writes_4k, writes;
    assert(flush_nhood.size() < MAX_N_EDGES);
    for (uint32_t i = 0; i < flush_nhood.size(); ++i) {
      reads.push_back(
          IORequest(node_sector_no(flush_nhood[i]) * SECTOR_LEN, size_per_io, update_buf + i * size_per_io, 0, 0));
      page_buf_map[node_sector_no(flush_nhood[i])] = update_buf + i * size_per_io;
    }

    for (uint32_t i = flush_nhood.size(); i < flush_nhood.size() + pages_to_rmw.size(); ++i) {
      auto off = pages_to_rmw[i - flush_nhood.size()].offset;
      writes_4k.push_back(IORequest(off, size_per_io, update_buf + i * size_per_io, 0, 0));
      // LOG(INFO) << off / SECTOR_LEN;
      uint64_t page = off / SECTOR_LEN;
      if (pages_need_to_read.find(page) != pages_need_to_read.end()) {
        reads.push_back(IORequest(off, size_per_io, update_buf + i * size_per_io, 0, 0));
      }
      page_buf_map[off / SECTOR_LEN] = update_buf + i * size_per_io;
    }

    // generate continuous writes from 4k writes.
    // dummy one.
    writes_4k.push_back(IORequest(std::numeric_limits<uint64_t>::max(), 0, nullptr, 0, 0));
    uint64_t start_idx = 0;
    uint64_t cur_off = writes_4k[0].offset;
    for (uint32_t i = 1; i < writes_4k.size(); ++i) {
      if (writes_4k[i].offset != cur_off + size_per_io) {
        writes.push_back(
            IORequest(writes_4k[start_idx].offset, size_per_io * (i - start_idx), writes_4k[start_idx].buf, 0, 0));
        start_idx = i;
      }
      cur_off = writes_4k[i].offset;
    }
    writes_4k.pop_back();

    auto read_io_start = std::chrono::high_resolution_clock::now();
#ifdef DIRECT_READ_CC
    reader->read(reads, ctx);
#else
    reader->read_alloc(reads, ctx, &page_ref);
#endif
    auto read_io_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->read_io_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(read_io_end - read_io_start).count();
    }

    // update the target node.
    auto memcpy_start = std::chrono::high_resolution_clock::now();
    const uint32_t target_loc_idx = (uint32_t) flush_nhood.size();
    auto sector = loc_sector_no(locs[target_loc_idx]);
    auto node_buf = offset_to_loc(page_buf_map[sector], locs[target_loc_idx]);
    DiskNode<T> target_node(target_id, offset_to_node_coords(node_buf), offset_to_node_nhood(node_buf));
    memcpy(target_node.coords, point, data_dim * sizeof(T));
    target_node.nnbrs = new_nhood.size();
    *(target_node.nbrs - 1) = target_node.nnbrs;
    memcpy(target_node.nbrs, new_nhood.data(), new_nhood.size() * sizeof(uint32_t));
    tags.insert_or_assign(target_id, tag);
    auto memcpy_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->memcpy_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(memcpy_end - memcpy_start).count();
    }

    // update flushed neighbors only
    auto neighbor_update_start = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < flush_nhood.size(); ++i) {
      auto r_sector = node_sector_no(flush_nhood[i]);
      if (page_buf_map.find(r_sector) == page_buf_map.end()) {
        LOG(ERROR) << flush_nhood[i] << " " << "Sector " << r_sector << " not found in page_buf_map";
        exit(-1);
      }
      auto r_node_buf = offset_to_node(page_buf_map[r_sector], flush_nhood[i]);
      DiskNode<T> r_nbr_node(flush_nhood[i], offset_to_node_coords(r_node_buf), offset_to_node_nhood(r_node_buf));

      std::vector<uint32_t> nhood;
      warm_build_flushed_nhood(r_nbr_node.id, r_nbr_node.nbrs, r_nbr_node.nnbrs, target_id, read_data, nhood);

      auto w_sector = loc_sector_no(locs[i]);
      auto w_node_buf = offset_to_loc(page_buf_map[w_sector], locs[i]);
      DiskNode<T> w_nbr_node(flush_nhood[i], offset_to_node_coords(w_node_buf), offset_to_node_nhood(w_node_buf));
      w_nbr_node.nnbrs = (_u32) nhood.size();
      *(w_nbr_node.nbrs - 1) = (_u32) nhood.size();  // write to buf
      memcpy(w_nbr_node.coords, r_nbr_node.coords, data_dim * sizeof(T));
      memcpy(w_nbr_node.nbrs, nhood.data(), w_nbr_node.nnbrs * sizeof(uint32_t));
    }
    auto neighbor_update_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->neighbor_update_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(neighbor_update_end - neighbor_update_start).count();
    }

    std::vector<uint64_t> write_page_ref;
    auto write_io_start = std::chrono::high_resolution_clock::now();
    reader->wbc_write(writes, ctx, &write_page_ref);
    auto write_io_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->write_io_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(write_io_end - write_io_start).count();
    }

#ifndef IN_PLACE_RECORD_UPDATE
    // update locs
    auto loc_update_start = std::chrono::high_resolution_clock::now();
    // no concurrency issue for target_id (as it can be only inserted).
    id2loc_.insert_or_assign(target_id, locs[target_loc_idx]);
    
    auto idx_lock_start = std::chrono::high_resolution_clock::now();
    auto locked = lock_idx(idx_lock_table, target_id, flush_nhood);
    auto idx_lock_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->idx_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(idx_lock_end - idx_lock_start).count();
    }
    
    auto page_idx_lock_start = std::chrono::high_resolution_clock::now();
    auto page_locked = lock_page_idx(page_idx_lock_table, target_id, flush_nhood);
    auto page_idx_lock_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->page_idx_lock_wait_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(page_idx_lock_end - page_idx_lock_start).count();
    }
    std::vector<uint64_t> orig_locs;
    for (uint32_t i = 0; i < flush_nhood.size(); ++i) {
      orig_locs.emplace_back(id2loc(flush_nhood[i]));
      id2loc_.insert_or_assign(flush_nhood[i], locs[i]);
    }

    // with lock, for simple concurrency with alloc_loc.
    // Only for convenience, note that locs[target_loc_idx] -> target.
    std::vector<uint32_t> remapped_ids = flush_nhood;
    remapped_ids.push_back(target_id);
    erase_and_set_loc(orig_locs, locs, remapped_ids);
    unlock_page_idx(page_idx_lock_table, page_locked);
    unlock_idx(idx_lock_table, locked);
    auto loc_update_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->loc_update_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(loc_update_end - loc_update_start).count();
    }
#endif
    unlock_vec(vec_lock_table, target_id, flush_nhood);

    // LOG(INFO) << "ID " << target_id << " Target loc " << id2loc(target_id);

    // commit writes (in the background thread.)
#ifdef BG_IO_THREAD
    if (!writes.empty()) {
      auto bg_task = new BgTask{
          .thread_data = read_data,
          .writes = std::move(writes),
          .pages_to_unlock = std::move(pages_locked),
          .pages_to_deref = std::move(write_page_ref),
      };
      // Count queued and in-flight writes so a merge cannot observe a gap
      // between the worker popping a task and starting its I/O.
      bg_active_tasks.fetch_add(1, std::memory_order_relaxed);
      bg_tasks.push(bg_task);
      bg_tasks.push_notify_all();
    } else {
      v2::unlockReqs(this->page_lock_table, pages_locked);
      reader->deref(&write_page_ref, ctx);
      this->push_query_buf(read_data);
    }
    reader->deref(&page_ref, ctx);
#else
    auto disk_write_start = std::chrono::high_resolution_clock::now();
    reader->write(writes, ctx);
    auto disk_write_end = std::chrono::high_resolution_clock::now();
    if (stats != nullptr) {
      stats->disk_write_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(disk_write_end - disk_write_start).count();
    }
    v2::unlockReqs(this->page_lock_table, pages_locked);
    reader->deref(&write_page_ref, ctx);

    reader->deref(&page_ref, ctx);
    this->push_query_buf(read_data);
#endif

    if (stats != nullptr) {
      auto insert_end_time = std::chrono::high_resolution_clock::now();
      stats->total_us += (double)std::chrono::duration_cast<std::chrono::microseconds>(insert_end_time - insert_start_time).count();
    }
    
    return target_id;
  }

  // template<class T, class TagT>
  // void SSDIndex<T, TagT>::bg_io_thread() {
  //   auto ctx = reader->get_ctx();
  //   uint8_t *buf = nullptr;
  //   pipeann::alloc_aligned((void **) &buf, (MAX_N_EDGES + 1) * SECTOR_LEN, SECTOR_LEN);

  //   while (true) {
  //     auto task = bg_tasks.pop();
  //     while (task == nullptr) {
  //       this->bg_tasks.wait_for_push_notify();
  //       task = bg_tasks.pop();
  //     }

  //     reader->write(task->writes, ctx);
  //     v2::unlockReqs(this->page_lock_table, task->pages_to_unlock);
  //     reader->deref(&task->pages_to_deref, ctx);
  //     this->push_query_buf(task->thread_data);
  //     delete task;
  //   }
  // }

  template<class T, class TagT>
  void SSDIndex<T, TagT>::wait_for_bg_io_tasks() {
#ifdef BG_IO_THREAD
    std::unique_lock<std::mutex> lk(bg_idle_mu);
    bg_idle_cv.wait(lk, [&] { return bg_active_tasks.load(std::memory_order_acquire) == 0; });
#else
    while (!bg_tasks.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
#endif
  }

  template<class T, class TagT>
  void SSDIndex<T, TagT>::bg_io_thread() {
    auto ctx = reader->get_ctx();
    uint8_t *buf = nullptr;
    pipeann::alloc_aligned((void **) &buf, (MAX_N_EDGES + 1) * SECTOR_LEN, SECTOR_LEN);
    // Experimental pacing: sleep periodically instead of every task to avoid queue buildup.
    constexpr uint64_t kBgArtificialSleepUs = 200;
    constexpr uint64_t kBgArtificialSleepIntervalUs = 20000;
    constexpr uint64_t kBgSleepBacklogThreshold = 16;
    auto timer = pipeann::Timer();
    auto queue_monitor_timer = pipeann::Timer();
    auto artificial_sleep_timer = pipeann::Timer();
    uint64_t n_tasks = 0;

    while (true) {
      if (queue_monitor_timer.elapsed() >= 5000000) {
        LOG(INFO) << "bg_tasks queue size: " << bg_tasks.size();
        queue_monitor_timer.reset();
      }

      auto task = bg_tasks.pop();
      while (task == nullptr) {
        this->bg_tasks.wait_for_push_notify();
        task = bg_tasks.pop();
      }
      reader->write(task->writes, ctx);
      v2::unlockReqs(this->page_lock_table, task->pages_to_unlock);
      reader->deref(&task->pages_to_deref, ctx);
      this->push_query_buf(task->thread_data);
      delete task;
      if (bg_active_tasks.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(bg_idle_mu);
        bg_idle_cv.notify_all();
      }
      ++n_tasks;

      if (kBgArtificialSleepUs > 0 && artificial_sleep_timer.elapsed() >= kBgArtificialSleepIntervalUs) {
        if (bg_tasks.size() <= kBgSleepBacklogThreshold) {
          std::this_thread::sleep_for(std::chrono::microseconds(kBgArtificialSleepUs));
        }
        artificial_sleep_timer.reset();
      }

      if (timer.elapsed() >= 5000000) {
        LOG(INFO) << "Processed " << n_tasks << " tasks, throughput: " << (double) n_tasks * 1e6 / timer.elapsed()
                  << " tasks/sec.";
        timer.reset();
        n_tasks = 0;
      }
    }
  }

  template class SSDIndex<float>;
  template class SSDIndex<_s8>;
  template class SSDIndex<_u8>;
}  // namespace pipeann
