#include "aligned_file_reader.h"
#include "libcuckoo/cuckoohash_map.hh"
#include "ssd_index.h"
#include <malloc.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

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
#define SECTORS_PER_MERGE 65536
  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::merge_deletes(const std::string &in_path_prefix, const std::string &out_path_prefix,
                                        const std::vector<TagT> & /*deleted_nodes*/,
                                        const tsl::robin_set<TagT> &deleted_nodes_set, uint32_t nthreads,
                                        const uint32_t & /*n_sampled_nbrs*/) {
    if (nthreads == 0) {
      nthreads = this->max_nthreads;
    }

    wait_for_bg_io_tasks();
    void *ctx = reader->get_ctx();
    std::string disk_index_out = out_path_prefix + "_disk.index";
    // Inserts are paused. Searches keep using the old ID space until publication.
    const uint64_t old_cur_id = cur_id.load();
    libcuckoo::cuckoohash_map<uint32_t, uint32_t> id_map;                // live old ID -> compact ID
    libcuckoo::cuckoohash_map<uint32_t, uint32_t> deleted_replacements;  // deleted ID -> live old ID
    std::atomic<uint64_t> new_npoints = 0;
    Timer delete_timer;

    uint64_t n_sectors = (cur_loc + nnodes_per_sector - 1) / nnodes_per_sector;
    const uint64_t buffer_sectors = std::min<uint64_t>(SECTORS_PER_MERGE, n_sectors);
    char *rbuf = nullptr, *wbuf = nullptr;
    alloc_aligned((void **) &rbuf, buffer_sectors * SECTOR_LEN, SECTOR_LEN);
    LOG(INFO) << "Cur loc: " << cur_loc.load() << ", cur ID: " << cur_id << ", n_sectors: " << n_sectors
              << ", nnodes_per_sector: " << nnodes_per_sector;

    constexpr int SECTORS_PER_POPULATE = 128;             // small to avoid blocking search threads.
    uint32_t populate_nthreads = std::min(nthreads, 4u);  // restrict the flow.

    for (uint64_t in_sector = 0; in_sector < n_sectors; in_sector += SECTORS_PER_POPULATE) {
      uint64_t st_sector = in_sector, ed_sector = std::min(in_sector + SECTORS_PER_POPULATE, n_sectors);
      uint64_t loc_st = st_sector * nnodes_per_sector, loc_ed = std::min(cur_loc.load(), ed_sector * nnodes_per_sector);
      uint64_t n_sectors_to_read = ed_sector - st_sector;
      std::vector<IORequest> read_reqs;
      read_reqs.push_back(IORequest(loc_sector_no(loc_st) * SECTOR_LEN, n_sectors_to_read * size_per_io, rbuf, 0, 0));
      reader->read(read_reqs, ctx, false);

#pragma omp parallel for num_threads(populate_nthreads)
      for (uint64_t loc = loc_st; loc < loc_ed; ++loc) {
        const uint32_t id = loc2id(loc);
        if (id >= old_cur_id) {  // includes empty and reserved slots
          continue;
        }

        if (deleted_nodes_set.find(id2tag(id)) == deleted_nodes_set.end()) {
          id_map.insert(id, static_cast<uint32_t>(new_npoints.fetch_add(1)));
          continue;
        }

        // Direct replacement follows the stored neighbor order. Keep just the
        // first live neighbor, even if many incoming edges point to this node.
        auto page_rbuf = rbuf + (loc / nnodes_per_sector - st_sector) * SECTOR_LEN;
        auto node_rbuf = offset_to_loc(page_rbuf, loc);
        DiskNode<T> node(id, offset_to_node_coords(node_rbuf), offset_to_node_nhood(node_rbuf));
        for (uint32_t i = 0; i < node.nnbrs; ++i) {
          const uint32_t nbr = node.nbrs[i];
          if (nbr < old_cur_id && nbr != id && deleted_nodes_set.find(id2tag(nbr)) == deleted_nodes_set.end()) {
            deleted_replacements.insert(id, nbr);
            break;
          }
        }
      }
    }
    LOG(INFO) << "Finished populating neighborhoods, totally elapsed: " << delete_timer.elapsed() / 1e3
              << "ms, new npoints: " << new_npoints.load() << ", replacements: " << deleted_replacements.size();

    if (new_npoints == 0) {
      aligned_free(rbuf);
      throw std::invalid_argument("Delete merge requires at least one live node as a search entry point");
    }

    auto map_or_replace = [&](uint32_t old_id, uint32_t &mapped) {
      uint32_t replacement;
      return id_map.find(old_id, mapped) ||
             (deleted_replacements.find(old_id, replacement) && id_map.find(replacement, mapped));
    };
    uint32_t new_medoid;
    if (!map_or_replace(medoids[0], new_medoid)) {
      new_medoid = 0;  // Compact ID zero is always live, even if the old medoid was isolated.
    }

    // Step 2: redirect incoming edges, populate PQ and tags.
    int fd = open(disk_index_out.c_str(), O_DIRECT | O_LARGEFILE | O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
      aligned_free(rbuf);
      throw std::runtime_error("Cannot open delete merge output " + disk_index_out);
    }
    alloc_aligned((void **) &wbuf, 2 * buffer_sectors * SECTOR_LEN, SECTOR_LEN);
    const uint64_t kVecInWBuf = 2 * buffer_sectors * nnodes_per_sector;
    uint64_t wb_id = 0;
    std::atomic<uint64_t> n_used_id = 0;
    auto write_back = [&]() {
      // write one buffer.
      auto b = wbuf + (wb_id % kVecInWBuf) / nnodes_per_sector * SECTOR_LEN;
      std::vector<IORequest> write_reqs;
      uint64_t id_delta = std::min<uint64_t>(buffer_sectors * nnodes_per_sector, n_used_id - wb_id);
      write_reqs.push_back(IORequest(loc_sector_no(wb_id) * SECTOR_LEN,
                                     ROUND_UP(id_delta, nnodes_per_sector) / nnodes_per_sector * size_per_io, b, 0, 0));
      reader->write_fd(fd, write_reqs, ctx);
      wb_id += id_delta;
      LOG(INFO) << "Write back " << wb_id << "/" << n_used_id << " IDs.";
    };

    std::vector<uint8_t> pq_coords(new_npoints * n_chunks, 0);
    std::vector<TagT> new_tags(new_npoints);

    for (uint64_t in_sector = 0; in_sector < n_sectors; in_sector += SECTORS_PER_MERGE) {
      uint64_t st_sector = in_sector, ed_sector = std::min(in_sector + SECTORS_PER_MERGE, n_sectors);
      uint64_t loc_st = st_sector * nnodes_per_sector, loc_ed = std::min(cur_loc.load(), ed_sector * nnodes_per_sector);
      uint64_t n_sectors_to_read = ed_sector - st_sector;
      std::vector<IORequest> read_reqs;
      read_reqs.push_back(IORequest(loc_sector_no(loc_st) * SECTOR_LEN, n_sectors_to_read * size_per_io, rbuf, 0, 0));
      reader->read(read_reqs, ctx, false);  // read in fd

#pragma omp parallel for num_threads(nthreads)
      for (uint64_t loc = loc_st; loc < loc_ed; ++loc) {
        const uint32_t id = loc2id(loc);
        uint32_t new_id;
        if (!id_map.find(id, new_id)) {
          continue;  // deleted or unused
        }

        auto page_rbuf = rbuf + (loc / nnodes_per_sector - st_sector) * SECTOR_LEN;
        auto loc_rbuf = offset_to_loc(page_rbuf, loc);
        DiskNode<T> node(id, offset_to_node_coords(loc_rbuf), offset_to_node_nhood(loc_rbuf));
        const uint64_t off = new_id % kVecInWBuf;
        auto page_wbuf = wbuf + (off / nnodes_per_sector) * SECTOR_LEN;
        auto loc_wbuf = offset_to_loc(page_wbuf, off);
        memcpy(offset_to_node_coords(loc_wbuf), node.coords, data_dim * sizeof(T));

        // Each edge produces at most one edge, so the degree cannot grow.
        // Deduplicate in place, preserving order for future delete merges.
        uint32_t *degree = offset_to_node_nhood(loc_wbuf);
        uint32_t *neighbors = degree + 1;
        uint32_t count = 0;
        for (uint32_t i = 0; i < node.nnbrs; ++i) {
          uint32_t mapped;
          if (map_or_replace(node.nbrs[i], mapped) && mapped != new_id &&
              std::find(neighbors, neighbors + count, mapped) == neighbors + count) {
            neighbors[count++] = mapped;
          }
        }
        *degree = count;
        ++n_used_id;
        // copy PQ and tags.
        memcpy(pq_coords.data() + new_id * n_chunks, this->data.data() + id * n_chunks, n_chunks);
        new_tags[new_id] = id2tag(id);
      }

      LOG(INFO) << "Processed " << ed_sector << "/" << n_sectors << " sectors, n_used_id: " << n_used_id << ".";
      if (n_used_id - wb_id >= buffer_sectors * nnodes_per_sector) {
        write_back();
      }
    }

    while (wb_id < n_used_id) {
      write_back();
    }
    LOG(INFO) << "Write nhoods finished, totally elapsed " << delete_timer.elapsed() / 1e3 << "ms.";

    close(fd);
    aligned_free(rbuf);
    aligned_free(wbuf);

    // Finish all output I/O before replacing any state visible to searches.
    write_metadata_and_pq(in_path_prefix, out_path_prefix, new_npoints, new_medoid, &new_tags, pq_coords.data());
    LOG(INFO) << "Write metadata and PQ finished, totally elapsed " << delete_timer.elapsed() / 1e3 << "ms.";

    WarmGraph new_warm_graph;
    if (warm_enable) {
      warm_build_graph_after_delete_merge(old_cur_id, id_map, new_warm_graph);
    }

    // Publish the graph, entry point and mappings together with the new disk file.
    std::unique_lock publication_guard(merge_lock);
    if (warm_enable) {
      warm_graph.swap(new_warm_graph);
    }
    this->num_points = new_npoints;
    this->medoids[0] = new_medoid;
    // PQ.
    this->data = std::move(pq_coords);
    // tags.
    tags.clear();
    id2loc_.clear();
    page_layout.clear();
#pragma omp parallel for num_threads(nthreads)
    for (size_t i = 0; i < new_tags.size(); ++i) {
      tags.insert_or_assign(i, new_tags[i]);
      // TODO(gh): use partition data to init id2loc_ and page_layout.
      id2loc_.insert_or_assign(i, i);
      set_loc2id(i, i);
    }

    publication_guard.release();  // reload() adopts the lock on the same thread.
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::write_metadata_and_pq(const std::string &in_path_prefix, const std::string &out_path_prefix,
                                                const uint64_t &new_npoints, const uint64_t &new_medoid,
                                                std::vector<TagT> *new_tags, uint8_t *new_pq) {
    uint64_t file_size = SECTOR_LEN + ROUND_UP(new_npoints, nnodes_per_sector) / nnodes_per_sector * SECTOR_LEN;
    std::vector<uint64_t> output_metadata;
    output_metadata.push_back(new_npoints);
    output_metadata.push_back((uint64_t) this->data_dim);

    output_metadata.push_back(new_medoid);  // mapped medoid
    output_metadata.push_back(this->max_node_len);
    output_metadata.push_back(nnodes_per_sector);
    output_metadata.push_back(this->num_frozen_points);
    output_metadata.push_back(this->frozen_location);
    output_metadata.push_back(file_size);
    LOG(INFO) << "New metadata: " << "num points: " << new_npoints << " data dim: " << this->data_dim
              << " medoid: " << new_medoid << " max node len: " << this->max_node_len;
    LOG(INFO) << "Nnodes per sector: " << nnodes_per_sector << " num frozen points: " << this->num_frozen_points
              << " frozen location: " << this->frozen_location << " file size: " << file_size / 1024 / 1024 << "MB";

    std::string disk_index_out = out_path_prefix + "_disk.index";
    pipeann::save_bin<uint64_t>(disk_index_out, output_metadata.data(), output_metadata.size(), 1, 0);
    std::filesystem::resize_file(disk_index_out, file_size);

    // Step 3. Write tags and PQ.
    std::vector<TagT> tags_vec;
    if (new_tags == nullptr) {
      tags_vec.resize(new_npoints);
      for (uint64_t i = 0; i < new_npoints; ++i) {
        tags_vec[i] = id2tag(i);
      }
      new_tags = &tags_vec;
    }
    // The output prefix can be reused for a smaller index on the next round.
    const std::string tags_out = disk_index_out + ".tags";
    const auto tag_bytes = pipeann::save_bin<TagT>(tags_out, new_tags->data(), new_npoints, 1);
    std::filesystem::resize_file(tags_out, tag_bytes);

    // write PQ pivots.
    std::string pq_out = out_path_prefix + "_pq_compressed.bin";
    const auto pq_bytes = pipeann::save_bin<uint8_t>(pq_out, new_pq ? new_pq : data.data(), new_npoints, n_chunks);
    std::filesystem::resize_file(pq_out, pq_bytes);

    if (in_path_prefix != out_path_prefix) {
      std::filesystem::copy(in_path_prefix + "_pq_pivots.bin", out_path_prefix + "_pq_pivots.bin",
                            std::filesystem::copy_options::overwrite_existing);
    }
  }

  template<typename T, typename TagT>
  void SSDIndex<T, TagT>::reload(const char *index_prefix, uint32_t num_threads) {
    std::unique_lock publication_guard(merge_lock, std::adopt_lock);
    std::string iprefix = std::string(index_prefix);
    std::string disk_index_file = iprefix + "_disk.index";
    this->_disk_index_file = disk_index_file;
    this->max_nthreads = num_threads;

    reader->close();
    reader->open(disk_index_file, true, false);

    LOG(INFO) << "Reloading, num_points " << this->num_points << " n_chunks: " << this->n_chunks;
    this->cur_id = this->cur_loc = this->num_points;
    if (this->num_points % nnodes_per_sector != 0) {
      this->cur_loc += nnodes_per_sector - (num_points % nnodes_per_sector);
    }

    while (!this->empty_pages.empty()) {
      this->empty_pages.pop();
    }
    if (warm_enable && warm_recovery_log_enable) {
      // Log records refer to internal IDs and cannot span a compaction.
      ++warm_recovery_log_epoch;
      warm_start_recovery_log(iprefix);
    }
  }

  template class SSDIndex<float>;
  template class SSDIndex<_s8>;
  template class SSDIndex<_u8>;
}  // namespace pipeann
