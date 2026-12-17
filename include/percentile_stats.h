#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace pipeann {
  struct QueryStats {
    double total_us = 0;        // total time to process query in micros
    double n_4k = 0;            // # of 4kB reads
    double n_8k = 0;            // # of 8kB reads
    double n_12k = 0;           // # of 12kB reads
    double n_ios = 0;           // total # of IOs issued
    double read_size = 0;       // total # of bytes read
    double io_us = 0;           // total time spent in IO
    double io_us1 = 0;          // total time spent in IO
    double head_us = 0;         // total time spent in in-memory index
    double cpu_us = 0;          // total time spent in CPU
    double cpu_us1 = 0;         // total time spent in CPU
    double cpu_us2 = 0;         // total time spent in CPU
    double n_cmps_saved = 0;    // # cmps saved
    double n_cmps = 0;          // # cmps
    double n_cache_hits = 0;    // # cache_hits
    double n_hops = 0;          // # search hops
    double n_current_used = 0;  // # force return for latency limit
    double idx_lock_wait_us = 0; // # idx_lock_table wait time in microseconds
    double merge_lock_wait_us = 0; // # merge_lock wait time in microseconds
    double pop_query_buf_wait_us = 0; // # pop_query_buf wait time in microseconds
    double warm_prebeam_us = 0;  // total time spent in warm_prebeam_search
    double async_poll_us = 0;  // polling and wait time in async beam path
    double async_inflight_max = 0;  // maximum inflight requests in async beam path
    double async_ready_max = 0;  // maximum ready-but-unprocessed requests in async beam path
    double final_resort_us = 0;     // re-sort full_retset by distance at end of beam search
    double node_cmp_us = 0;         // memcpy + full-precision dist_cmp->compare + coord_map insert in process_frontier_node
    double cleanup_us = 0;          // reader->deref + push_query_buf at end of beam search
    double pending_scan_us = 0;     // has_pending_flagged() linear scan time
  };

  struct InsertStats {
    double total_us = 0;        // total time to process insert in micros
    
    // Lock wait times
    double pq_lock_wait_us = 0;     // Product Quantization锁等待时间
    double page_lock_wait_us = 0;   // 页面锁等待时间
    double vec_lock_wait_us = 0;    // 向量锁等待时间
    double idx_lock_wait_us = 0;    // 索引锁等待时间
    double page_idx_lock_wait_us = 0; // 页面索引锁等待时间
    
    // Computation times
    double pq_deflate_us = 0;       // PQ向量压缩时间
    double beam_search_us = 0;      // beam search查找时间
    double prune_neighbors_us = 0;  // 初始剪枝时间
    double alloc_loc_us = 0;        // 分配位置时间
    double neighbor_update_us = 0;  // 更新邻居节点总时间
    double neighbor_prune_us = 0;   // 邻居剪枝时间（包含在neighbor_update中）
    
    // IO times
    double read_io_us = 0;          // 读IO时间
    double write_io_us = 0;         // 写IO时间（wbc_write，写入缓存/提交写）
    double disk_write_us = 0;       // 实际同步写盘时间（仅禁用BG_IO_THREAD时有效）
    
    // Memory operation times
    double memcpy_us = 0;           // 内存拷贝时间
    double loc_update_us = 0;       // 位置映射更新时间

    // Buffer wait time
    double pop_query_buf_wait_us = 0; // 获取QueryBuffer缓冲区等待时间
    double warm_recovery_log_us = 0;  // WarmGraph恢复日志编码/入队时间
  };

  inline double get_percentile_stats(QueryStats *stats, uint64_t len, float percentile,
                                     const std::function<double(const QueryStats &)> &member_fn) {
    std::vector<double> vals(len);
    for (uint64_t i = 0; i < len; i++) {
      vals[i] = member_fn(stats[i]);
    }

    std::sort(vals.begin(), vals.end(), [](const double &left, const double &right) { return left < right; });

    auto retval = vals[(uint64_t) (percentile * ((float) len))];
    vals.clear();
    return retval;
  }

  inline double get_mean_stats(QueryStats *stats, uint64_t len,
                               const std::function<double(const QueryStats &)> &member_fn) {
    double avg = 0;
    for (uint64_t i = 0; i < len; i++) {
      avg += member_fn(stats[i]);
    }
    return avg / ((double) len);
  }
}  // namespace pipeann
