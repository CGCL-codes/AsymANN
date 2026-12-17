#include "ssd_index.h"
#include "v2/dynamic_index.h"
#include "system_monitor.h"

#include <index.h>
#include <cstddef>
#include <future>
#include <numeric>
#include <omp.h>
#include <string.h>
#include <time.h>
#include <timer.h>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <dirent.h>
#include <sys/stat.h>
#include <cstdlib>

#include <atomic>
#include <vector>

#include "aux_utils.h"
#include "index.h"
#include "math_utils.h"
#include "partition_and_pq.h"
#include "utils.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int NUM_INSERT_THREADS = 10;
int NUM_SEARCH_THREADS = 32;
int ASYNC_BEAM_ENABLE = 1;
int DELTA_THRESHOLD = 6;

int search_mode = BEAM_SEARCH;

int begin_time = 0;
pipeann::Timer globalTimer;
SystemMonitor* g_iops_monitor = nullptr;

// acutually also shows disk size
void ShowMemoryStatus(const std::string &filename) {
  int current_time = globalTimer.elapsed() / 1.0e6f - begin_time;

  int tSize = 0, resident = 0, share = 0;
  std::ifstream buffer("/proc/self/statm");
  buffer >> tSize >> resident >> share;
  buffer.close();
  long page_size_kb = sysconf(_SC_PAGE_SIZE) / 1024;  // in case x86-64 is configured to use 2MB pages
  double rss = resident * page_size_kb;

  struct stat st;
  memset(&st, 0, sizeof(struct stat));
  std::string index_file_name = filename + "_disk.index";
  stat(index_file_name.c_str(), &st);

  LOG(INFO) << " memory current time: " << current_time << " RSS : " << rss << " KB " << index_file_name
            << " Index size " << (st.st_size / (1 << 20)) << " MB";
}

std::string convertFloatToString(const float value, const int precision = 0) {
  std::stringstream stream{};
  stream << std::fixed << std::setprecision(precision) << value;
  return stream.str();
}

std::string GetTruthFileName(const std::string &truthFilePrefix, int l_start) {
  std::string fileName(truthFilePrefix);
  fileName = fileName + "/gt_" + std::to_string(l_start) + ".bin";
  LOG(INFO) << "Truth file name: " << fileName;
  return fileName;
}

template<typename T>
inline uint64_t save_bin_test(const std::string &filename, T *id, float *dist, size_t npts, size_t ndims,
                              size_t offset = 0) {
  std::ofstream writer;
  open_file_to_write(writer, filename);

  LOG(INFO) << "Writing bin: " << filename.c_str();
  writer.seekp(offset, writer.beg);
  int npts_i32 = (int) npts, ndims_i32 = (int) ndims;
  size_t bytes_written = npts * ndims * sizeof(T) + 2 * sizeof(uint32_t);
  writer.write((char *) &npts_i32, sizeof(int));
  writer.write((char *) &ndims_i32, sizeof(int));
  LOG(INFO) << "bin: #pts = " << npts << ", #dims = " << ndims << ", size = " << bytes_written << "B";

  for (int i = 0; i < npts; i++) {
    for (int j = 0; j < ndims; j++) {
      writer.write((char *) (id + i * ndims + j), sizeof(T));
      writer.write((char *) (dist + i * ndims + j), sizeof(float));
    }
  }
  writer.close();
  LOG(INFO) << "Finished writing bin.";
  return bytes_written;
}

template<typename T, typename TagT>
void sync_search_kernel(T *query, size_t query_num, size_t query_dim, const int recall_at, _u32 mem_L, _u64 L,
                        uint32_t beam_width, pipeann::DynamicSSDIndex<T, TagT> &sync_index, std::string &truthset_file,
                        bool merged, bool calRecall, double &disk_io) {
  if (NUM_SEARCH_THREADS == 0) {
    return;
  }
  unsigned *gt_ids = NULL;
  float *gt_dists = NULL;
  size_t gt_num, gt_dim;

  if (!file_exists(truthset_file)) {
    calRecall = false;
  }

  if (calRecall) {
    LOG(INFO) << "current truthfile: " << truthset_file;
    pipeann::load_truthset(truthset_file, gt_ids, gt_dists, gt_num, gt_dim);
  }

  float *query_result_dists = new float[recall_at * query_num];
  TagT *query_result_tags = new TagT[recall_at * query_num];

  for (_u32 q = 0; q < query_num; q++) {
    for (_u32 r = 0; r < (_u32) recall_at; r++) {
      query_result_tags[q * recall_at + r] = std::numeric_limits<TagT>::max();
      query_result_dists[q * recall_at + r] = std::numeric_limits<float>::max();
    }
  }

  std::vector<double> latency_stats(query_num, 0);
  pipeann::QueryStats *stats = new pipeann::QueryStats[query_num];
  std::string recall_string = "Recall@" + std::to_string(recall_at);
  std::cerr << std::setw(4) << "Ls" << std::setw(12) << "QPS " << std::setw(18) << "Mean Lat" << std::setw(12)
            << "50 Lat" << std::setw(12) << "90 Lat" << std::setw(12) << "95 Lat" << std::setw(12) << "99 Lat"
            << std::setw(12) << "99.9 Lat" << std::setw(12) << recall_string << std::setw(12) << "Disk IOs"
            << std::endl;
  std::cerr << "==============================================================="
               "==============="
            << std::endl;

  auto s = std::chrono::high_resolution_clock::now();
#pragma omp parallel for num_threads(NUM_SEARCH_THREADS) schedule(dynamic)
  for (int64_t i = 0; i < (int64_t) query_num; i++) {

    sync_index.search(query + i * query_dim, recall_at, mem_L, L, beam_width, query_result_tags + i * recall_at,
                      query_result_dists + i * recall_at, stats + i, true);

    latency_stats[i] = stats[i].total_us / 1000.0;  // convert to ms
    if (search_mode == BEAM_SEARCH) {
      // Here we follow the original paper 's settings...
      // For PipeSearch, do not sleep is faster.
      // std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
  auto e = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> diff = e - s;
  float qps = (query_num / diff.count());
  float recall = 0;

  int current_time = globalTimer.elapsed() / 1.0e6f - begin_time;
  if (calRecall) {
    recall = pipeann::calculate_recall(query_num, gt_ids, gt_dists, gt_dim, query_result_tags, recall_at, recall_at);
    delete[] gt_ids;
  }

  float mean_ios =
      (float) pipeann::get_mean_stats(stats, query_num, [](const pipeann::QueryStats &stats) { return stats.n_ios; });

  double total_time_us = 0, total_io_us = 0, total_cpu_us = 0;
  double total_idx_lock_wait_us = 0, total_merge_lock_wait_us = 0, total_pop_buf_wait_us = 0;
  double total_warm_prebeam_us = 0;
  double total_async_poll_us = 0, total_async_inflight_max = 0, total_async_ready_max = 0;
  for (size_t i = 0; i < query_num; i++) {
    total_time_us += stats[i].total_us;
    total_io_us += stats[i].io_us;
    total_cpu_us += stats[i].cpu_us;
    total_idx_lock_wait_us += stats[i].idx_lock_wait_us;
    total_merge_lock_wait_us += stats[i].merge_lock_wait_us;
    total_pop_buf_wait_us += stats[i].pop_query_buf_wait_us;
    total_warm_prebeam_us += stats[i].warm_prebeam_us;
    total_async_poll_us += stats[i].async_poll_us;
    total_async_inflight_max += stats[i].async_inflight_max;
    total_async_ready_max += stats[i].async_ready_max;
  }

  std::sort(latency_stats.begin(), latency_stats.end());
  std::string comprehensive_info = "";
  if (g_iops_monitor != nullptr) {
    IOPSStats iops_stats = g_iops_monitor->getIOPSStats();

    int tSize = 0, resident = 0, share = 0;
    std::ifstream buffer("/proc/self/statm");
    if (buffer.is_open()) {
      buffer >> tSize >> resident >> share;
      buffer.close();
    }
    long page_size_kb = sysconf(_SC_PAGE_SIZE) / 1024;
    double rss = resident * page_size_kb;

    std::ostringstream oss;
    oss << " [IOPS: " << std::fixed << std::setprecision(1) << iops_stats.total_iops 
        << " (R/W: " << iops_stats.read_iops << "/" << iops_stats.write_iops << ")"
        << " BW: " << (iops_stats.read_bandwidth_mb + iops_stats.write_bandwidth_mb) << "MB/s"
        << " Util: " << iops_stats.util_percent << "%"
        << " RSS: " << (rss/1024) << "MB]";
    comprehensive_info = oss.str();
  }

  std::cerr << std::setw(4) << L << std::setw(12) << qps << std::setw(18)
            << ((float) std::accumulate(latency_stats.begin(), latency_stats.end(), 0.0f)) / (float) query_num
            << std::setw(12) << (float) latency_stats[(_u64) (0.50 * ((double) query_num))] << std::setw(12)
            << (float) latency_stats[(_u64) (0.90 * ((double) query_num))] << std::setw(12)
            << (float) latency_stats[(_u64) (0.95 * ((double) query_num))] << std::setw(12)
            << (float) latency_stats[(_u64) (0.99 * ((double) query_num))] << std::setw(12)
            << (float) latency_stats[(_u64) (0.999 * ((double) query_num))] << std::setw(12) << recall << std::setw(12)
            << mean_ios << comprehensive_info << std::endl;

  LOG(INFO) << "search current time: " << current_time << ", Total pop_buf_wait: " << (total_pop_buf_wait_us / 1000.0) << "ms";

  LOG(INFO) << "Detailed stats - Total time: " << (total_time_us / 1000.0) << "ms, "
            << "Total IO time: " << (total_io_us / 1000.0) << "ms, "
            << "Total CPU time: " << (total_cpu_us / 1000.0) << "ms, "
            << "Total warm prebeam: " << (total_warm_prebeam_us / 1000.0) << "ms, "
            << "Total idx_lock wait: " << (total_idx_lock_wait_us / 1000.0) << "ms, "
            << "Total merge_lock wait: " << (total_merge_lock_wait_us / 1000.0) << "ms";
  LOG(INFO) << "Per-query averages - Time: " << (total_time_us / query_num / 1000.0) << "ms, "
            << "IO: " << (total_io_us / query_num / 1000.0) << "ms, "
            << "CPU: " << (total_cpu_us / query_num / 1000.0) << "ms, "
            << "warm_prebeam: " << (total_warm_prebeam_us / query_num / 1000.0) << "ms, "
            << "idx_lock: " << (total_idx_lock_wait_us / query_num / 1000.0) << "ms, "
            << "merge_lock: " << (total_merge_lock_wait_us / query_num / 1000.0) << "ms";
  LOG(INFO) << "Async query stats - Total poll: " << (total_async_poll_us / 1000.0) << "ms, "
            << "Per-query poll: " << (total_async_poll_us / query_num / 1000.0) << "ms, "
            << "Avg inflight max: " << (total_async_inflight_max / query_num) << ", "
            << "Avg ready max: " << (total_async_ready_max / query_num);
  
  disk_io = mean_ios;

  delete[] query_result_dists;
  delete[] query_result_tags;
  delete[] stats;
}

template<typename T, typename TagT>
void merge_kernel(pipeann::DynamicSSDIndex<T, TagT> &sync_index) {
  sync_index.final_merge(NUM_INSERT_THREADS);
}

template<typename T, typename TagT>
void insertion_kernel(T *data_load, pipeann::DynamicSSDIndex<T, TagT> &sync_index, std::vector<TagT> &insert_vec,
                      size_t dim) {
  pipeann::Timer timer;
  size_t npts = insert_vec.size();
  std::vector<double> insert_latencies(npts, 0);
  pipeann::InsertStats *stats = new pipeann::InsertStats[npts];
  LOG(INFO) << "Begin Insert";
  std::atomic_size_t success(0);

#pragma omp parallel for num_threads(NUM_INSERT_THREADS)
  for (_s64 i = 0; i < (_s64) insert_vec.size(); i++) {
    pipeann::Timer insert_timer;
    // sync_index.insert(data_load + dim * i, insert_vec[i]);
    sync_index.insert(data_load + dim * i, insert_vec[i], stats + i);
    success++;
    insert_latencies[i] = ((double) insert_timer.elapsed());
  }

  float time_secs = timer.elapsed() / 1.0e6f;
  std::sort(insert_latencies.begin(), insert_latencies.end());

  double total_pop_buf_wait_us = 0;
  for (size_t i = 0; i < npts; i++) {
    total_pop_buf_wait_us += stats[i].pop_query_buf_wait_us;
  }

  double total_insert_time_us = 0;
  // Lock wait times
  double total_pq_lock_wait_us = 0, total_page_lock_wait_us = 0;
  double total_vec_lock_wait_us = 0, total_idx_lock_wait_us = 0, total_page_idx_lock_wait_us = 0;
  // Computation times
  double total_pq_deflate_us = 0, total_beam_search_us = 0, total_prune_neighbors_us = 0;
  double total_alloc_loc_us = 0, total_neighbor_update_us = 0, total_neighbor_prune_us = 0;
  double total_warm_recovery_log_us = 0;
  // IO times
  // double total_read_io_us = 0, total_write_io_us = 0;
  double total_read_io_us = 0, total_write_io_us = 0, total_disk_write_us = 0;
  // Memory operation times
  double total_memcpy_us = 0, total_loc_update_us = 0;
  
  for (size_t i = 0; i < npts; i++) {
    total_insert_time_us += stats[i].total_us;
    // Locks
    total_pq_lock_wait_us += stats[i].pq_lock_wait_us;
    total_page_lock_wait_us += stats[i].page_lock_wait_us;
    total_vec_lock_wait_us += stats[i].vec_lock_wait_us;
    total_idx_lock_wait_us += stats[i].idx_lock_wait_us;
    total_page_idx_lock_wait_us += stats[i].page_idx_lock_wait_us;
    // Computation
    total_pq_deflate_us += stats[i].pq_deflate_us;
    total_beam_search_us += stats[i].beam_search_us;
    total_prune_neighbors_us += stats[i].prune_neighbors_us;
    total_alloc_loc_us += stats[i].alloc_loc_us;
    total_neighbor_update_us += stats[i].neighbor_update_us;
    total_neighbor_prune_us += stats[i].neighbor_prune_us;
    total_warm_recovery_log_us += stats[i].warm_recovery_log_us;
    // IO
    total_read_io_us += stats[i].read_io_us;
    total_write_io_us += stats[i].write_io_us;
    total_disk_write_us += stats[i].disk_write_us;
    // Memory
    total_memcpy_us += stats[i].memcpy_us;
    total_loc_update_us += stats[i].loc_update_us;
  }

  LOG(INFO) << "Inserted " << insert_vec.size() << " points in " << time_secs << "s";
  LOG(INFO) << "10p insertion time : " << insert_latencies[(size_t) (0.10 * ((double) npts))] << " us";
  LOG(INFO) << "50p insertion time : " << insert_latencies[(size_t) (0.5 * ((double) npts))] << " us";
  LOG(INFO) << "90p insertion time : " << insert_latencies[(size_t) (0.90 * ((double) npts))] << " us";
  LOG(INFO) << "99p insertion time : " << insert_latencies[(size_t) (0.99 * ((double) npts))] << " us";
  LOG(INFO) << "99.9p insertion time : " << insert_latencies[(size_t) (0.999 * ((double) npts))] << " us";
  LOG(INFO) << "avg pop_buf_wait: " << (total_pop_buf_wait_us / npts) << "us";

  LOG(INFO) << "=== Insert Detailed Timing Stats ===";
  LOG(INFO) << "Total insert time: " << (total_insert_time_us / 1000.0) << "ms";
  LOG(INFO) << "--- Lock Wait Times ---";
  LOG(INFO) << "  PQ lock: " << (total_pq_lock_wait_us / 1000.0) << "ms (" 
            << (total_pq_lock_wait_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Page lock: " << (total_page_lock_wait_us / 1000.0) << "ms (" 
            << (total_page_lock_wait_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Vec lock: " << (total_vec_lock_wait_us / 1000.0) << "ms (" 
            << (total_vec_lock_wait_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Idx lock: " << (total_idx_lock_wait_us / 1000.0) << "ms (" 
            << (total_idx_lock_wait_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Page-idx lock: " << (total_page_idx_lock_wait_us / 1000.0) << "ms (" 
            << (total_page_idx_lock_wait_us / total_insert_time_us * 100) << "%)";
  double total_lock_wait = total_pq_lock_wait_us + total_page_lock_wait_us + total_vec_lock_wait_us + 
                           total_idx_lock_wait_us + total_page_idx_lock_wait_us;
  LOG(INFO) << "  Total locks: " << (total_lock_wait / 1000.0) << "ms (" 
            << (total_lock_wait / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "--- Computation Times ---";
  LOG(INFO) << "  PQ deflate: " << (total_pq_deflate_us / 1000.0) << "ms (" 
            << (total_pq_deflate_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Beam search: " << (total_beam_search_us / 1000.0) << "ms (" 
            << (total_beam_search_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Initial prune: " << (total_prune_neighbors_us / 1000.0) << "ms (" 
            << (total_prune_neighbors_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Alloc location: " << (total_alloc_loc_us / 1000.0) << "ms (" 
            << (total_alloc_loc_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Neighbor update: " << (total_neighbor_update_us / 1000.0) << "ms (" 
            << (total_neighbor_update_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Warm recovery log: " << (total_warm_recovery_log_us / 1000.0) << "ms ("
            << (total_warm_recovery_log_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "--- IO Times ---";
  LOG(INFO) << "  Read IO: " << (total_read_io_us / 1000.0) << "ms (" 
            << (total_read_io_us / total_insert_time_us * 100) << "%)";
  // LOG(INFO) << "  Write IO: " << (total_write_io_us / 1000.0) << "ms (" 
  //           << (total_write_io_us / total_insert_time_us * 100) << "%)";
  // LOG(INFO) << "  Total IO: " << ((total_read_io_us + total_write_io_us) / 1000.0) << "ms (" 
  //           << ((total_read_io_us + total_write_io_us) / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Write IO (wbc): " << (total_write_io_us / 1000.0) << "ms (" 
            << (total_write_io_us / total_insert_time_us * 100) << "%)"; 
  LOG(INFO) << "  Disk Write (sync): " << (total_disk_write_us / 1000.0) << "ms (" 
            << (total_disk_write_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Total IO: " << ((total_read_io_us + total_write_io_us + total_disk_write_us) / 1000.0) << "ms (" 
            << ((total_read_io_us + total_write_io_us + total_disk_write_us) / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "--- Memory Operations ---";
  LOG(INFO) << "  Memcpy: " << (total_memcpy_us / 1000.0) << "ms (" 
            << (total_memcpy_us / total_insert_time_us * 100) << "%)";
  LOG(INFO) << "  Loc update: " << (total_loc_update_us / 1000.0) << "ms (" 
            << (total_loc_update_us / total_insert_time_us * 100) << "%)";
  
  LOG(INFO) << "Insert lock stats - Total insert time: " << (total_insert_time_us / 1000.0) << "ms";
  LOG(INFO) << "  PQ lock wait: " << (total_pq_lock_wait_us / 1000.0) << "ms"
            << ", Page lock wait: " << (total_page_lock_wait_us / 1000.0) << "ms"
            << ", Vec lock wait: " << (total_vec_lock_wait_us / 1000.0) << "ms";
  LOG(INFO) << "  Idx lock wait: " << (total_idx_lock_wait_us / 1000.0) << "ms"
            << ", Page-idx lock wait: " << (total_page_idx_lock_wait_us / 1000.0) << "ms";
  
  LOG(INFO) << "Total pop_buf_wait: " << (total_pop_buf_wait_us / 1000.0) << "ms";
  
  delete[] stats;
}

template<typename T, typename TagT = uint32_t>
void get_trace(std::string data_bin, uint64_t l_start, uint64_t r_start, uint64_t n, std::vector<TagT> &delete_tags,
               std::vector<TagT> &insert_tags, std::vector<T> &data_load) {
  LOG(INFO) << "l_start: " << l_start << " r_start: " << r_start << " n: " << n;

  for (uint64_t i = l_start; i < l_start + n; ++i) {
    delete_tags.push_back(i);
  }

  for (uint64_t i = r_start; i < r_start + n; ++i) {
    insert_tags.push_back(i);
  }

  // load data, load n vecs from r_start.
  int npts_i32, dim_i32;
  std::ifstream reader(data_bin, std::ios::binary | std::ios::ate);
  reader.seekg(0, reader.beg);
  reader.read((char *) &npts_i32, sizeof(int));
  reader.read((char *) &dim_i32, sizeof(int));

  size_t data_dim = dim_i32;
  data_load.resize(n * data_dim);
  reader.seekg(2 * sizeof(int) + r_start * data_dim * sizeof(T), reader.beg);
  reader.read((char *) data_load.data(), sizeof(T) * n * data_dim);
}

template<typename T, typename TagT>
void update(const std::string &data_bin, const unsigned L_disk, int vecs_per_step, int num_steps,
            const std::string &index_prefix, const std::string &query_file, const std::string &truthset_file,
            size_t truthset_l_offset, const int recall_at, const std::vector<_u64> &Lsearch, const unsigned beam_width,
            const uint32_t search_beam_width, const uint32_t search_mem_L, pipeann::Distance<T> *dist_cmp) {
  pipeann::Parameters paras;
  paras.Set<unsigned>("L_disk", L_disk);
  paras.Set<unsigned>("R_disk", 0);
  paras.Set<float>("alpha_disk", 1.2);
  paras.Set<unsigned>("C", 384);
  paras.Set<unsigned>("beamwidth", beam_width);
  paras.Set<unsigned>("nodes_to_cache", 0);
  paras.Set<unsigned>("num_threads", NUM_SEARCH_THREADS + NUM_INSERT_THREADS);
  paras.Set<bool>("async_beam_enable", ASYNC_BEAM_ENABLE != 0);
  paras.Set<bool>("warm_enable", true);
  paras.Set<unsigned>("warm_block_capacity", 16);
  paras.Set<unsigned>("warm_block_base_k", 6);
  paras.Set<unsigned>("warm_prebeam_enable", 1);
  paras.Set<unsigned>("warm_prebeam_L", 128);
  paras.Set<unsigned>("warm_prebeam_beamwidth", 4);
  paras.Set<unsigned>("warm_prebeam_topk_seed", 16);
  paras.Set<unsigned>("delta_threshold", DELTA_THRESHOLD);
  paras.Set<unsigned>("flush_prune_mode", 1);
  paras.Set<float>("warm_capacity_factor", 2.0f);
  std::vector<T> data_load;
  size_t dim{};

  pipeann::Timer timer;

  g_iops_monitor = new SystemMonitor("nvme1c1n1");
  if (!g_iops_monitor->initialize()) {
    LOG(INFO) << "Warning: Failed to initialize IOPS monitor for nvme1c1n1";
    delete g_iops_monitor;
    g_iops_monitor = nullptr;
  } else {
    LOG(INFO) << "IOPS monitoring initialized for device: " << g_iops_monitor->getDeviceName();
  }

  LOG(INFO) << "Loading queries";
  T *query = NULL;
  size_t query_num, query_dim;
  pipeann::load_bin<T>(query_file, query, query_num, query_dim);

  dim = query_dim;
  pipeann::Metric metric = pipeann::Metric::L2;
  pipeann::DynamicSSDIndex<T, TagT> sync_index(paras, index_prefix, index_prefix + "_merge", dist_cmp, metric,
                                               search_mode, (search_mem_L > 0));

  LOG(INFO) << "Searching before inserts: ";

  uint64_t res = 0;

  std::string currentFileName = GetTruthFileName(truthset_file, res + truthset_l_offset);
  begin_time = globalTimer.elapsed() / 1.0e6f;
  ShowMemoryStatus(sync_index._disk_index_prefix_in);

  std::vector<double> ref_diskio;
  for (size_t j = 0; j < Lsearch.size(); ++j) {
    double diskio = 0;
    sync_search_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[j], search_beam_width, sync_index,
                       currentFileName, false, true, diskio);
    ref_diskio.push_back(diskio);
  }

  int inMemorySize = 0;
  std::future<void> merge_future;
  uint64_t index_npts = sync_index._disk_index->num_points;
  for (int i = 0; i < num_steps; i++) {
    LOG(INFO) << "Batch: " << i << " Total Batch : " << num_steps;
    std::vector<unsigned> insert_vec;
    std::vector<unsigned> delete_vec;

    /**Prepare for update*/
    uint64_t st = vecs_per_step * i;
    uint64_t ed = st + index_npts;
    LOG(INFO) << "st: " << st << " ed: " << ed;
    get_trace<T, TagT>(data_bin, st, ed, vecs_per_step, delete_vec, insert_vec, data_load);

    std::future<void> insert_future = std::async(std::launch::async, insertion_kernel<T, TagT>, data_load.data(),
                                                 std::ref(sync_index), std::ref(insert_vec), dim);

    int total_queries = 0;
    std::future_status insert_status;
    do {
      insert_status = insert_future.wait_for(std::chrono::seconds(1));
      if (insert_status == std::future_status::deferred) {
        LOG(INFO) << "deferred\n";
      } else if (insert_status == std::future_status::timeout) {
        ShowMemoryStatus(sync_index._disk_index_prefix_in);
        LOG(INFO) << "Number of vectors: " << sync_index._disk_index->cur_id;
        double dummy;
        // for (uint32_t j = 0; j < Lsearch.size(); ++j) {
        sync_search_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[0], search_beam_width,
                           sync_index, currentFileName, false, false, dummy);
        // sleep(1);
        // }
        total_queries += query_num;
        LOG(INFO) << "Queries processed: " << total_queries;
      }
      if (insert_status == std::future_status::ready) {
        LOG(INFO) << "Insertions complete!\n";
      }
    } while (insert_status != std::future_status::ready);

    inMemorySize += insert_vec.size();

    LOG(INFO) << "Search after update, current vector number: " << res;

    res += vecs_per_step;
    currentFileName = GetTruthFileName(truthset_file, res + truthset_l_offset);

    std::vector<double> disk_ios;
    for (size_t j = 0; j < Lsearch.size(); ++j) {
      double diskio = 0;
      sync_search_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[j], search_beam_width,
                         sync_index, currentFileName, false, true, diskio);
      disk_ios.push_back(diskio);
    }

    if (i == num_steps - 1 && num_steps >= 10) {  // store the last index, figs 9 and 11 uses num_steps < 10.
      LOG(INFO) << "Store the last index to disk.";
      merge_future = std::async(std::launch::async, merge_kernel<T, TagT>, std::ref(sync_index));
      std::future_status merge_status;
      do {
        merge_status = merge_future.wait_for(std::chrono::seconds(10));
      } while (merge_status != std::future_status::ready);
      LOG(INFO) << "Store finished.";
      
      if (g_iops_monitor != nullptr) {
        delete g_iops_monitor;
        g_iops_monitor = nullptr;
      }
      
      exit(0);
    }
  }

  const char *recovery_test_env = std::getenv("WARM_RECOVERY_TEST_AFTER_INSERTS");
  if (recovery_test_env != nullptr && std::atoi(recovery_test_env) != 0) {
    LOG(INFO) << "WarmGraph exact recovery test starts.";
    sync_index._disk_index->warm_drain_recovery_log();
    sync_index._disk_index->wait_for_bg_io_tasks();

    sync_index._disk_index->warm_drop_graph_for_test();
    const uint32_t dropped_warm_graph_beam_width = search_beam_width > 1 ? (search_beam_width / 2) : 1;
    LOG(INFO) << "Search after WarmGraph drop before recovery, current vector number: " << res
              << ", beam_width=" << dropped_warm_graph_beam_width;
    std::vector<double> dropped_warm_graph_disk_ios;
    for (size_t j = 0; j < Lsearch.size(); ++j) {
      double diskio = 0;
      sync_search_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[j],
                         dropped_warm_graph_beam_width, sync_index, currentFileName, false, true, diskio);
      dropped_warm_graph_disk_ios.push_back(diskio);
    }

    pipeann::Timer recovery_timer;
    const bool recovered = sync_index._disk_index->warm_recover_graph_exact_from_log();
    LOG(INFO) << "WarmGraph exact recovery test recovered=" << recovered
              << ", recovery_ms=" << (recovery_timer.elapsed() / 1000.0);

    if (recovered) {
      LOG(INFO) << "Search after WarmGraph exact recovery, current vector number: " << res;
      std::vector<double> recovery_disk_ios;
      for (size_t j = 0; j < Lsearch.size(); ++j) {
        double diskio = 0;
        sync_search_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[j], search_beam_width,
                           sync_index, currentFileName, false, true, diskio);
        recovery_disk_ios.push_back(diskio);
      }
    }
  }
  
  if (g_iops_monitor != nullptr) {
    delete g_iops_monitor;
    g_iops_monitor = nullptr;
  }
}

int main(int argc, char **argv) {
  if (argc < 18) {
    LOG(INFO) << "Correct usage: " << argv[0] << " <type[int8/uint8/float]> <data_bin> <L_disk>"
              << " <vecs_per_step> <num_steps> <insert_threads> <search_threads> <search_mode>"
              << " <index_prefix> <query_file> <truthset_prefix> <truthset_l_offset> <recall@>"
              << " <#beam_width> <search_beam_width> <mem_L> <Lsearch> <L2>";
    exit(-1);
  }

  int arg_no = 2;
  std::string data_bin = std::string(argv[arg_no++]);
  unsigned L_disk = (unsigned) atoi(argv[arg_no++]);

  // 1M vectors per step.
  int vecs_per_step = (int) std::atoi(argv[arg_no++]);

  // 100 steps for 100M + 100M test, 200 steps for 800M + 200M test.
  int num_steps = (int) std::atoi(argv[arg_no++]);

  NUM_INSERT_THREADS = (int) std::atoi(argv[arg_no++]);
  NUM_SEARCH_THREADS = (int) std::atoi(argv[arg_no++]);
  LOG(INFO) << "num insert threads: " << NUM_INSERT_THREADS;
  LOG(INFO) << "num search threads: " << NUM_SEARCH_THREADS;

  search_mode = std::atoi(argv[arg_no++]);
  LOG(INFO) << "search mode: " << search_mode;

  if (const char *async_env = std::getenv("ASYNC_BEAM_ENABLE")) {
    ASYNC_BEAM_ENABLE = std::atoi(async_env);
  }
  LOG(INFO) << "async beam search: " << ASYNC_BEAM_ENABLE;
  if (const char *delta_env = std::getenv("DELTA_THRESHOLD")) {
    DELTA_THRESHOLD = std::atoi(delta_env);
  }
  LOG(INFO) << "delta threshold: " << DELTA_THRESHOLD;

  std::string index_prefix(argv[arg_no++]);

  std::string query_file(argv[arg_no++]);

  // truthsets lie in the same folder, with gt_X.bin as the truthset of [0, x + 100M) vectors.
  std::string truthset(argv[arg_no++]);

  // We generate truth files every 1M vectors, gt_X.bin is the truthset of [0, x + 100M) vectors.
  // This should be 0 for 100M + 100M test, and 700M for 800M + 200M test.
  size_t truthset_l_offset = (size_t) std::atoll(argv[arg_no++]);
  int recall_at = (int) std::atoi(argv[arg_no++]);
  unsigned beam_width = (unsigned) std::atoi(argv[arg_no++]);
  unsigned search_beam_width = (unsigned) std::atoi(argv[arg_no++]);
  unsigned search_mem_L = (unsigned) std::atoi(argv[arg_no++]);  // 0 if no mem_index is used.
  std::vector<uint64_t> Lsearch;
  for (int i = arg_no; i < argc; ++i) {
    Lsearch.push_back(std::atoi(argv[i]));
  }

  unsigned nodes_to_cache = 0;

  if (std::string(argv[1]) == std::string("int8")) {
    pipeann::DistanceL2Int8 dist_cmp;
    update<int8_t, unsigned>(data_bin, L_disk, vecs_per_step, num_steps, index_prefix, query_file, truthset,
                             truthset_l_offset, recall_at, Lsearch, beam_width, search_beam_width, search_mem_L,
                             &dist_cmp);
  } else if (std::string(argv[1]) == std::string("uint8")) {
    pipeann::DistanceL2UInt8 dist_cmp;
    update<uint8_t, unsigned>(data_bin, L_disk, vecs_per_step, num_steps, index_prefix, query_file, truthset,
                              truthset_l_offset, recall_at, Lsearch, beam_width, search_beam_width, search_mem_L,
                              &dist_cmp);
  } else if (std::string(argv[1]) == std::string("float")) {
    pipeann::DistanceL2 dist_cmp;
    update<float, unsigned>(data_bin, L_disk, vecs_per_step, num_steps, index_prefix, query_file, truthset,
                            truthset_l_offset, recall_at, Lsearch, beam_width, search_beam_width, search_mem_L,
                            &dist_cmp);
  } else
    LOG(INFO) << "Unsupported type. Use float/int8/uint8";
}
