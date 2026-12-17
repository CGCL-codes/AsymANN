#include "warm_recovery_logger.h"

#include "log.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

namespace pipeann {
namespace {
  constexpr uint32_t kFileMagic = 0x46524757;    // WGRF, little-endian.
  constexpr uint32_t kRecordMagic = 0x31524757;  // WGR1, little-endian.
  constexpr uint16_t kVersion = 1;
  constexpr uint16_t kFlagExact = 1;
  constexpr size_t kFileHeaderBytes = 40;
  constexpr size_t kRecordHeaderBytes = 28;
  constexpr uint32_t kMaxRecordBytes = 1u << 20;

  template<typename T>
  void append_le(std::vector<uint8_t> &buf, T value) {
    static_assert(std::is_integral<T>::value, "append_le requires an integer type");
    using U = typename std::make_unsigned<T>::type;
    U v = static_cast<U>(value);
    for (size_t i = 0; i < sizeof(T); ++i) {
      buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
  }

  template<typename T>
  bool read_le(const uint8_t *data, size_t len, size_t &off, T &out) {
    static_assert(std::is_integral<T>::value, "read_le requires an integer type");
    if (off + sizeof(T) > len) {
      return false;
    }
    using U = typename std::make_unsigned<T>::type;
    U value = 0;
    for (size_t i = 0; i < sizeof(T); ++i) {
      value |= static_cast<U>(data[off + i]) << (8 * i);
    }
    off += sizeof(T);
    out = static_cast<T>(value);
    return true;
  }

  bool write_all_fd(int fd, const uint8_t *data, size_t len) {
    size_t done = 0;
    while (done < len) {
      const ssize_t ret = ::write(fd, data + done, len - done);
      if (ret < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (ret == 0) {
        return false;
      }
      done += static_cast<size_t>(ret);
    }
    return true;
  }
}  // namespace

  WarmRecoveryLogger::~WarmRecoveryLogger() {
    stop();
  }

  std::string WarmRecoveryLogger::sanitize_path_component(const std::string &value) {
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '.' ||
          ch == '_' || ch == '-') {
        out.push_back(ch);
      } else {
        out.push_back('_');
      }
    }
    if (out.empty()) {
      out = "index";
    }
    return out;
  }

  uint32_t WarmRecoveryLogger::crc32(const uint8_t *data, size_t len) {
    static uint32_t table[256];
    static std::once_flag init_flag;
    std::call_once(init_flag, [] {
      for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (uint32_t j = 0; j < 8; ++j) {
          c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        table[i] = c;
      }
    });

    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
      c = table[(c ^ data[i]) & 0xffu] ^ (c >> 8);
    }
    return c ^ 0xffffffffu;
  }

  bool WarmRecoveryLogger::start(const std::string &log_dir, const std::string &index_prefix, uint64_t epoch,
                                 uint64_t base_cur_id, uint32_t warm_capacity, uint32_t warm_base_k,
                                 uint32_t warm_threshold, uint32_t max_degree, uint32_t block_mb,
                                 uint64_t queue_limit_mb, bool fsync_blocks) {
    stop();

    try {
      std::filesystem::create_directories(log_dir);
    } catch (const std::exception &e) {
      LOG(ERROR) << "Failed to create warm recovery log directory " << log_dir << ": " << e.what();
      return false;
    }

    block_bytes_ = std::max<uint32_t>(1, block_mb) << 20;
    queue_limit_bytes_ = std::max<uint64_t>(1, queue_limit_mb) << 20;
    fsync_blocks_ = fsync_blocks;
    stopping_.store(false, std::memory_order_release);
    queued_bytes_.store(0, std::memory_order_relaxed);
    bytes_written_.store(0, std::memory_order_relaxed);
    records_written_.store(0, std::memory_order_relaxed);
    missing_flush_indices_.store(0, std::memory_order_relaxed);
    next_lsn_.store(1, std::memory_order_relaxed);

    const std::string filename = sanitize_path_component(index_prefix) + ".warmrec." + std::to_string(epoch) + ".log";
    path_ = (std::filesystem::path(log_dir) / filename).string();
    fd_ = ::open(path_.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      LOG(ERROR) << "Failed to open warm recovery log " << path_ << ": " << std::strerror(errno);
      return false;
    }

    if (!write_file_header(epoch, base_cur_id, warm_capacity, warm_base_k, warm_threshold, max_degree)) {
      LOG(ERROR) << "Failed to write warm recovery log header to " << path_ << ": " << std::strerror(errno);
      ::close(fd_);
      fd_ = -1;
      return false;
    }

    enabled_.store(true, std::memory_order_release);
    writer_ = std::thread(&WarmRecoveryLogger::writer_loop, this);
    LOG(INFO) << "Warm recovery exact log enabled: " << path_ << ", block_mb=" << block_mb
              << ", queue_limit_mb=" << queue_limit_mb << ", fsync_blocks=" << fsync_blocks_;
    return true;
  }

  bool WarmRecoveryLogger::write_file_header(uint64_t epoch, uint64_t base_cur_id, uint32_t warm_capacity,
                                             uint32_t warm_base_k, uint32_t warm_threshold, uint32_t max_degree) {
    std::vector<uint8_t> header;
    header.reserve(kFileHeaderBytes);
    append_le<uint32_t>(header, kFileMagic);
    append_le<uint16_t>(header, kVersion);
    append_le<uint16_t>(header, static_cast<uint16_t>(kFileHeaderBytes));
    append_le<uint64_t>(header, epoch);
    append_le<uint64_t>(header, base_cur_id);
    append_le<uint32_t>(header, warm_capacity);
    append_le<uint32_t>(header, warm_base_k);
    append_le<uint32_t>(header, warm_threshold);
    append_le<uint32_t>(header, max_degree);
    return write_all(header.data(), header.size());
  }

  bool WarmRecoveryLogger::write_all(const uint8_t *data, size_t len) {
    return write_all_fd(fd_, data, len);
  }

  std::vector<uint8_t> WarmRecoveryLogger::encode_insert_record(uint32_t target_id,
                                                                const std::vector<uint32_t> &new_nhood,
                                                                const std::vector<uint32_t> &flush_nhood) {
    const uint16_t nhood_count =
        static_cast<uint16_t>(std::min<size_t>(new_nhood.size(), std::numeric_limits<uint16_t>::max()));
    const uint16_t flush_count =
        static_cast<uint16_t>(std::min<size_t>(flush_nhood.size(), std::numeric_limits<uint16_t>::max()));

    std::vector<uint8_t> flush_indices;
    flush_indices.reserve(flush_count);
    for (uint16_t i = 0; i < flush_count; ++i) {
      const uint32_t flush_id = flush_nhood[i];
      auto it = std::find(new_nhood.begin(), new_nhood.begin() + nhood_count, flush_id);
      if (it == new_nhood.begin() + nhood_count || std::distance(new_nhood.begin(), it) > 255) {
        missing_flush_indices_.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      flush_indices.push_back(static_cast<uint8_t>(std::distance(new_nhood.begin(), it)));
    }

    const uint16_t encoded_flush_count = static_cast<uint16_t>(flush_indices.size());
    const uint32_t payload_bytes = static_cast<uint32_t>(nhood_count * sizeof(uint32_t) + encoded_flush_count);
    const uint32_t padding = (4u - (payload_bytes % 4u)) % 4u;
    const uint32_t record_bytes =
        static_cast<uint32_t>(kRecordHeaderBytes + payload_bytes + padding + sizeof(uint32_t) + sizeof(uint32_t));

    std::vector<uint8_t> record;
    record.reserve(record_bytes);
    append_le<uint32_t>(record, kRecordMagic);
    append_le<uint16_t>(record, kVersion);
    append_le<uint16_t>(record, kFlagExact);
    append_le<uint32_t>(record, record_bytes);
    append_le<uint64_t>(record, next_lsn_.fetch_add(1, std::memory_order_relaxed));
    append_le<uint32_t>(record, target_id);
    append_le<uint16_t>(record, nhood_count);
    append_le<uint16_t>(record, encoded_flush_count);

    for (uint16_t i = 0; i < nhood_count; ++i) {
      append_le<uint32_t>(record, new_nhood[i]);
    }
    record.insert(record.end(), flush_indices.begin(), flush_indices.end());
    for (uint32_t i = 0; i < padding; ++i) {
      record.push_back(0);
    }

    const uint32_t crc = crc32(record.data(), record.size());
    append_le<uint32_t>(record, crc);
    append_le<uint32_t>(record, record_bytes);
    return record;
  }

  void WarmRecoveryLogger::append_insert(uint32_t target_id, const std::vector<uint32_t> &new_nhood,
                                         const std::vector<uint32_t> &flush_nhood) {
    if (!enabled_.load(std::memory_order_acquire)) {
      return;
    }

    std::vector<uint8_t> record = encode_insert_record(target_id, new_nhood, flush_nhood);
    const uint64_t bytes = record.size();

    std::unique_lock<std::mutex> lk(mu_);
    cv_space_.wait(lk, [&] {
      return stopping_.load(std::memory_order_acquire) ||
             queued_bytes_.load(std::memory_order_relaxed) + bytes <= queue_limit_bytes_;
    });
    if (stopping_.load(std::memory_order_acquire)) {
      return;
    }
    queued_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    queue_.push(std::move(record));
    lk.unlock();
    cv_.notify_one();
  }

  void WarmRecoveryLogger::writer_loop() {
    while (true) {
      std::vector<uint8_t> block;
      uint64_t n_records = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopping_.load(std::memory_order_acquire) || !queue_.empty(); });
        if (queue_.empty()) {
          if (stopping_.load(std::memory_order_acquire)) {
            break;
          }
          continue;
        }
        block = std::move(queue_.front());
        queue_.pop();
        n_records = 1;
        while (!queue_.empty() && block.size() + queue_.front().size() <= block_bytes_) {
          std::vector<uint8_t> next = std::move(queue_.front());
          queue_.pop();
          block.insert(block.end(), next.begin(), next.end());
          ++n_records;
        }
        writer_active_ = true;
      }

      const bool ok = write_all(block.data(), block.size());
      if (!ok) {
        LOG(ERROR) << "Failed to write warm recovery log " << path_ << ": " << std::strerror(errno);
      } else if (fsync_blocks_ && ::fdatasync(fd_) != 0) {
        LOG(ERROR) << "Failed to fdatasync warm recovery log " << path_ << ": " << std::strerror(errno);
      }

      records_written_.fetch_add(n_records, std::memory_order_relaxed);
      bytes_written_.fetch_add(block.size(), std::memory_order_relaxed);
      queued_bytes_.fetch_sub(block.size(), std::memory_order_relaxed);

      {
        std::lock_guard<std::mutex> lk(mu_);
        writer_active_ = false;
      }
      cv_space_.notify_all();
      cv_drained_.notify_all();
    }
  }

  void WarmRecoveryLogger::drain() {
    if (!enabled_.load(std::memory_order_acquire)) {
      return;
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_drained_.wait(lk, [&] { return queue_.empty() && !writer_active_; });
  }

  void WarmRecoveryLogger::stop() {
    if (!enabled_.load(std::memory_order_acquire) && fd_ < 0 && !writer_.joinable()) {
      return;
    }

    drain();
    stopping_.store(true, std::memory_order_release);
    cv_.notify_all();
    cv_space_.notify_all();
    if (writer_.joinable()) {
      writer_.join();
    }

    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }

    enabled_.store(false, std::memory_order_release);
    stopping_.store(false, std::memory_order_release);
  }

  bool WarmRecoveryLogger::read_records_reverse(const std::string &path,
                                                const std::function<bool(WarmRecoveryRecord &&)> &fn) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      LOG(ERROR) << "Failed to open warm recovery log for recovery: " << path;
      return false;
    }

    const std::streamoff file_size = in.tellg();
    if (file_size < static_cast<std::streamoff>(kFileHeaderBytes)) {
      LOG(ERROR) << "Warm recovery log is too small: " << path;
      return false;
    }

    std::vector<uint8_t> header(kFileHeaderBytes);
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(header.data()), header.size());
    size_t off = 0;
    uint32_t magic = 0;
    uint16_t version = 0, header_bytes = 0;
    if (!read_le<uint32_t>(header.data(), header.size(), off, magic) ||
        !read_le<uint16_t>(header.data(), header.size(), off, version) ||
        !read_le<uint16_t>(header.data(), header.size(), off, header_bytes) || magic != kFileMagic ||
        version != kVersion || header_bytes != kFileHeaderBytes) {
      LOG(ERROR) << "Warm recovery log header mismatch: " << path;
      return false;
    }

    std::streamoff pos = file_size;
    uint64_t recovered = 0;
    while (pos > static_cast<std::streamoff>(kFileHeaderBytes)) {
      if (pos - static_cast<std::streamoff>(sizeof(uint32_t)) < static_cast<std::streamoff>(kFileHeaderBytes)) {
        break;
      }

      uint8_t footer_buf[sizeof(uint32_t)] = {0};
      uint32_t footer_len = 0;
      in.seekg(pos - static_cast<std::streamoff>(sizeof(uint32_t)), std::ios::beg);
      in.read(reinterpret_cast<char *>(footer_buf), sizeof(uint32_t));
      size_t footer_read_off = 0;
      const bool footer_ok = read_le<uint32_t>(footer_buf, sizeof(uint32_t), footer_read_off, footer_len);
      if (!in || footer_len < kRecordHeaderBytes + 8 || footer_len > kMaxRecordBytes ||
          !footer_ok || pos - static_cast<std::streamoff>(footer_len) < static_cast<std::streamoff>(kFileHeaderBytes)) {
        LOG(WARNING) << "Stop warm log reverse scan at invalid footer, recovered_records=" << recovered;
        break;
      }

      std::vector<uint8_t> rec(footer_len);
      const std::streamoff rec_start = pos - static_cast<std::streamoff>(footer_len);
      in.seekg(rec_start, std::ios::beg);
      in.read(reinterpret_cast<char *>(rec.data()), rec.size());
      if (!in) {
        LOG(WARNING) << "Stop warm log reverse scan at short record read, recovered_records=" << recovered;
        break;
      }

      size_t rec_off = 0;
      uint32_t rec_magic = 0, record_bytes = 0;
      uint16_t rec_version = 0, flags = 0, nhood_count = 0, flush_count = 0;
      WarmRecoveryRecord record;
      if (!read_le<uint32_t>(rec.data(), rec.size(), rec_off, rec_magic) ||
          !read_le<uint16_t>(rec.data(), rec.size(), rec_off, rec_version) ||
          !read_le<uint16_t>(rec.data(), rec.size(), rec_off, flags) ||
          !read_le<uint32_t>(rec.data(), rec.size(), rec_off, record_bytes) ||
          !read_le<uint64_t>(rec.data(), rec.size(), rec_off, record.warm_lsn) ||
          !read_le<uint32_t>(rec.data(), rec.size(), rec_off, record.target_id) ||
          !read_le<uint16_t>(rec.data(), rec.size(), rec_off, nhood_count) ||
          !read_le<uint16_t>(rec.data(), rec.size(), rec_off, flush_count) || rec_magic != kRecordMagic ||
          rec_version != kVersion || (flags & kFlagExact) == 0 || record_bytes != footer_len) {
        LOG(WARNING) << "Stop warm log reverse scan at malformed record, recovered_records=" << recovered;
        break;
      }

      uint32_t stored_crc = 0, stored_footer = 0;
      size_t crc_off = rec.size() - sizeof(uint32_t) - sizeof(uint32_t);
      size_t footer_off = rec.size() - sizeof(uint32_t);
      if (!read_le<uint32_t>(rec.data(), rec.size(), crc_off, stored_crc) ||
          !read_le<uint32_t>(rec.data(), rec.size(), footer_off, stored_footer) || stored_footer != footer_len ||
          crc32(rec.data(), rec.size() - 8) != stored_crc) {
        LOG(WARNING) << "Stop warm log reverse scan at CRC mismatch, recovered_records=" << recovered;
        break;
      }

      record.new_nhood.reserve(nhood_count);
      for (uint16_t i = 0; i < nhood_count; ++i) {
        uint32_t id = 0;
        if (!read_le<uint32_t>(rec.data(), rec.size(), rec_off, id)) {
          LOG(WARNING) << "Stop warm log reverse scan at truncated nhood, recovered_records=" << recovered;
          return true;
        }
        record.new_nhood.push_back(id);
      }

      record.flush_indices.reserve(flush_count);
      if (rec_off + flush_count > rec.size() - 8) {
        LOG(WARNING) << "Stop warm log reverse scan at truncated flush list, recovered_records=" << recovered;
        break;
      }
      for (uint16_t i = 0; i < flush_count; ++i) {
        record.flush_indices.push_back(rec[rec_off++]);
      }

      ++recovered;
      if (!fn(std::move(record))) {
        break;
      }
      pos = rec_start;
    }

    LOG(INFO) << "Warm recovery log reverse scan finished, recovered_records=" << recovered;
    return true;
  }

}  // namespace pipeann
