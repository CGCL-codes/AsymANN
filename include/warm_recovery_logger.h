#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace pipeann {

  struct WarmRecoveryRecord {
    uint64_t warm_lsn = 0;
    uint32_t target_id = 0;
    std::vector<uint32_t> new_nhood;
    std::vector<uint8_t> flush_indices;
  };

  class WarmRecoveryLogger {
   public:
    WarmRecoveryLogger() = default;
    WarmRecoveryLogger(const WarmRecoveryLogger &) = delete;
    WarmRecoveryLogger &operator=(const WarmRecoveryLogger &) = delete;
    ~WarmRecoveryLogger();

    bool start(const std::string &log_dir, const std::string &index_prefix, uint64_t epoch, uint64_t base_cur_id,
               uint32_t warm_capacity, uint32_t warm_base_k, uint32_t warm_threshold, uint32_t max_degree,
               uint32_t block_mb, uint64_t queue_limit_mb, bool fsync_blocks);

    void append_insert(uint32_t target_id, const std::vector<uint32_t> &new_nhood,
                       const std::vector<uint32_t> &flush_nhood);

    void drain();
    void stop();

    bool enabled() const {
      return enabled_.load(std::memory_order_acquire);
    }

    const std::string &path() const {
      return path_;
    }

    uint64_t bytes_written() const {
      return bytes_written_.load(std::memory_order_relaxed);
    }

    uint64_t records_written() const {
      return records_written_.load(std::memory_order_relaxed);
    }

    uint64_t queue_bytes() const {
      return queued_bytes_.load(std::memory_order_relaxed);
    }

    uint64_t missing_flush_indices() const {
      return missing_flush_indices_.load(std::memory_order_relaxed);
    }

    static bool read_records_reverse(const std::string &path, const std::function<bool(WarmRecoveryRecord &&)> &fn);

   private:
    static std::string sanitize_path_component(const std::string &value);
    static uint32_t crc32(const uint8_t *data, size_t len);

    void writer_loop();
    bool write_all(const uint8_t *data, size_t len);
    bool write_file_header(uint64_t epoch, uint64_t base_cur_id, uint32_t warm_capacity, uint32_t warm_base_k,
                           uint32_t warm_threshold, uint32_t max_degree);
    std::vector<uint8_t> encode_insert_record(uint32_t target_id, const std::vector<uint32_t> &new_nhood,
                                              const std::vector<uint32_t> &flush_nhood);

    std::atomic<bool> enabled_{false};
    std::atomic<bool> stopping_{false};
    bool fsync_blocks_ = false;
    int fd_ = -1;
    uint32_t block_bytes_ = 4u << 20;
    uint64_t queue_limit_bytes_ = 1024ull << 20;
    std::string path_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_space_;
    std::condition_variable cv_drained_;
    std::queue<std::vector<uint8_t>> queue_;
    bool writer_active_ = false;
    std::thread writer_;

    std::atomic<uint64_t> next_lsn_{1};
    std::atomic<uint64_t> queued_bytes_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> records_written_{0};
    std::atomic<uint64_t> missing_flush_indices_{0};
  };

}  // namespace pipeann
