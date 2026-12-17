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

#include "aux_utils.h"
#include "index.h"
#include "math_utils.h"
#include "partition_and_pq.h"
#include "utils.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int NUM_SEARCH_THREADS = 32;
pipeann::Timer globalTimer;
SystemMonitor* g_iops_monitor = nullptr;

void ShowMemoryStatus(const std::string &filename) {
  int tSize = 0, resident = 0, share = 0;
  std::ifstream buffer("/proc/self/statm");
  buffer >> tSize >> resident >> share;
  buffer.close();
  long page_size_kb = sysconf(_SC_PAGE_SIZE) / 1024;
  double rss = resident * page_size_kb;

  struct stat st;
  memset(&st, 0, sizeof(struct stat));
  std::string index_file_name = filename + "_disk.index";
  stat(index_file_name.c_str(), &st);

  LOG(INFO) << " RSS: " << rss/1024 << " MB, Index size: " << (st.st_size / (1 << 20)) << " MB";
}

template<typename T, typename TagT>
void query_only_kernel(T *query, size_t query_num, size_t query_dim, const int recall_at, _u32 mem_L, _u64 L,
                       uint32_t beam_width, pipeann::DynamicSSDIndex<T, TagT> &sync_index, std::string &truthset_file,
                       bool calRecall, int iteration = 1) {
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
    LOG(INFO) << "Loading truthset: " << truthset_file;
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

  if (g_iops_monitor != nullptr) {
    g_iops_monitor->reset();
  }

  auto s = std::chrono::high_resolution_clock::now();
#pragma omp parallel for num_threads(NUM_SEARCH_THREADS) schedule(dynamic)
  for (int64_t i = 0; i < (int64_t) query_num; i++) {
    sync_index.search(query + i * query_dim, recall_at, mem_L, L, beam_width, query_result_tags + i * recall_at,
                      query_result_dists + i * recall_at, stats + i, true);

    latency_stats[i] = stats[i].total_us / 1000.0;  // convert to ms
    
    // Here we follow the original paper 's settings...
    // For PipeSearch, do not sleep is faster.
    // std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  auto e = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double> diff = e - s;
  float qps = (query_num / diff.count());
  float recall = 0;

  if (calRecall) {
    recall = pipeann::calculate_recall(query_num, gt_ids, gt_dists, gt_dim, query_result_tags, recall_at, recall_at);
    delete[] gt_ids;
  }

  float mean_ios = (float) pipeann::get_mean_stats(stats, query_num, 
                   [](const pipeann::QueryStats &stats) { return stats.n_ios; });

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

  std::string recall_string = "Recall@" + std::to_string(recall_at);
  
  std::cout << std::setw(4) << NUM_SEARCH_THREADS << std::setw(4) << L << std::setw(8) << iteration << std::setw(12) << qps 
            << std::setw(12) << ((float) std::accumulate(latency_stats.begin(), latency_stats.end(), 0.0f)) / (float) query_num
            << std::setw(12) << (float) latency_stats[(_u64) (0.50 * ((double) query_num))] 
            << std::setw(12) << (float) latency_stats[(_u64) (0.90 * ((double) query_num))] 
            << std::setw(12) << (float) latency_stats[(_u64) (0.95 * ((double) query_num))] 
            << std::setw(12) << (float) latency_stats[(_u64) (0.99 * ((double) query_num))] 
            << std::setw(12) << (float) latency_stats[(_u64) (0.999 * ((double) query_num))] 
            << std::setw(12) << recall << std::setw(12) << mean_ios 
            << comprehensive_info << std::endl;

  delete[] query_result_dists;
  delete[] query_result_tags;
  delete[] stats;
}

template<typename T, typename TagT>
void test_query_scaling(const std::string &index_prefix, const std::string &query_file, 
                       const std::string &truthset_file, const int recall_at, 
                       const std::vector<_u64> &Lsearch, const uint32_t beam_width,
                       const uint32_t search_beam_width, const uint32_t search_mem_L,
                       pipeann::Distance<T> *dist_cmp) {
  
  pipeann::Parameters paras;
  paras.Set<unsigned>("L_disk", 50);
  paras.Set<unsigned>("R_disk", 0);
  paras.Set<float>("alpha_disk", 1.2);
  paras.Set<unsigned>("C", 384);
  paras.Set<unsigned>("beamwidth", beam_width);
  paras.Set<unsigned>("nodes_to_cache", 0);
  paras.Set<unsigned>("num_threads", NUM_SEARCH_THREADS);

  g_iops_monitor = new SystemMonitor("nvme1c1n1");
  if (!g_iops_monitor->initialize()) {
    LOG(INFO) << "Warning: Failed to initialize IOPS monitor for nvme1c1n1";
    delete g_iops_monitor;
    g_iops_monitor = nullptr;
  } else {
    LOG(INFO) << "IOPS monitoring initialized for device: " << g_iops_monitor->getDeviceName();
  }

  LOG(INFO) << "Loading queries from: " << query_file;
  T *query = NULL;
  size_t query_num, query_dim;
  pipeann::load_bin<T>(query_file, query, query_num, query_dim);

  LOG(INFO) << "Loaded " << query_num << " queries with dimension " << query_dim;

  pipeann::Metric metric = pipeann::Metric::L2;
  pipeann::DynamicSSDIndex<T, TagT> sync_index(paras, index_prefix, index_prefix + "_merge", 
                                               dist_cmp, metric, BEAM_SEARCH, (search_mem_L > 0));

  LOG(INFO) << "Index loaded successfully";
  ShowMemoryStatus(index_prefix);

  std::cout << "============================================================================================================" << std::endl;
  std::cout << "Query Performance Scaling Test - Pure Query Workload (No Insertions)" << std::endl;
  std::cout << "Index: " << index_prefix << std::endl;
  std::cout << "Query file: " << query_file << std::endl;
  std::cout << "Query count: " << query_num << std::endl;
  std::cout << "Search threads: " << NUM_SEARCH_THREADS << std::endl;
  std::cout << "============================================================================================================" << std::endl;

  for (size_t j = 0; j < Lsearch.size(); ++j) {
    LOG(INFO) << "Testing L=" << Lsearch[j] << " (100 iterations)";
    
    std::string recall_string = "Recall@" + std::to_string(recall_at);
    std::cout << std::setw(4) << "Threads" << std::setw(4) << "Ls" << std::setw(8) << "Iter" << std::setw(12) << "QPS " 
              << std::setw(12) << "Mean Lat" << std::setw(12) << "50p Lat" << std::setw(12) << "90p Lat" 
              << std::setw(12) << "95p Lat" << std::setw(12) << "99p Lat" << std::setw(12) << "99.9p Lat" 
              << std::setw(12) << recall_string << std::setw(12) << "Mean IOs"
              << " Comprehensive Stats" << std::endl;
    
    for (int iteration = 1; iteration <= 100; iteration++) {
      if (iteration == 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
      }
      
      query_only_kernel(query, query_num, query_dim, recall_at, search_mem_L, Lsearch[j], 
                        search_beam_width, sync_index, const_cast<std::string&>(truthset_file), 
                        true, iteration);
    }
    
    std::cout << "------------------------------------------------------------------------------------------------------------" << std::endl;
  }

  delete[] query;
  
  if (g_iops_monitor != nullptr) {
    delete g_iops_monitor;
    g_iops_monitor = nullptr;
  }
}

int main(int argc, char **argv) {
  if (argc < 10) {
    LOG(INFO) << "Usage: " << argv[0] << " <type[int8/uint8/float]> <index_prefix> <query_file> <truthset_file>"
              << " <recall@> <beam_width> <search_beam_width> <search_threads> <mem_L> <Lsearch_1> <Lsearch_2> ...";
    LOG(INFO) << "Example: " << argv[0] << " uint8 /path/to/index /path/to/queries.bbin /path/to/gt.bin 10 4 4 16 0 20 50 100";
    exit(-1);
  }

  int arg_no = 2;
  std::string index_prefix(argv[arg_no++]);
  std::string query_file(argv[arg_no++]);
  std::string truthset_file(argv[arg_no++]);
  int recall_at = std::atoi(argv[arg_no++]);
  unsigned beam_width = (unsigned) std::atoi(argv[arg_no++]);
  unsigned search_beam_width = (unsigned) std::atoi(argv[arg_no++]);
  NUM_SEARCH_THREADS = std::atoi(argv[arg_no++]);
  unsigned search_mem_L = (unsigned) std::atoi(argv[arg_no++]);

  LOG(INFO) << "Search threads: " << NUM_SEARCH_THREADS;

  std::vector<uint64_t> Lsearch;
  for (int i = arg_no; i < argc; ++i) {
    Lsearch.push_back(std::atoi(argv[i]));
  }

  LOG(INFO) << "L values to test: ";
  for (uint64_t l : Lsearch) {
    std::cout << l << " ";
  }
  std::cout << std::endl;

  if (std::string(argv[1]) == std::string("int8")) {
    pipeann::DistanceL2Int8 dist_cmp;
    test_query_scaling<int8_t, unsigned>(index_prefix, query_file, truthset_file, recall_at, 
                                        Lsearch, beam_width, search_beam_width, search_mem_L, &dist_cmp);
  } else if (std::string(argv[1]) == std::string("uint8")) {
    pipeann::DistanceL2UInt8 dist_cmp;
    test_query_scaling<uint8_t, unsigned>(index_prefix, query_file, truthset_file, recall_at, 
                                         Lsearch, beam_width, search_beam_width, search_mem_L, &dist_cmp);
  } else if (std::string(argv[1]) == std::string("float")) {
    pipeann::DistanceL2 dist_cmp;
    test_query_scaling<float, unsigned>(index_prefix, query_file, truthset_file, recall_at, 
                                       Lsearch, beam_width, search_beam_width, search_mem_L, &dist_cmp);
  } else {
    LOG(INFO) << "Unsupported type. Use float/int8/uint8";
    return -1;
  }

  return 0;
}