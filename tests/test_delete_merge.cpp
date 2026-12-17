#include "v2/dynamic_index.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <stdexcept>

namespace {
  constexpr unsigned dim = 128, degree = 6;
  constexpr unsigned node_bytes = sizeof(float) * dim + sizeof(uint32_t) * (1 + degree);
  constexpr unsigned per_sector = SECTOR_LEN / node_bytes;
  using IDs = std::vector<uint32_t>;

  void check(bool ok, const char *message) {
    if (!ok) {
      throw std::runtime_error(message);
    }
  }

  // Use non-identity tags, two sectors, and one PQ chunk with exact centroids.
  void make_index(const std::string &prefix) {
    const std::vector<IDs> edges = {{0, 1, 3, 5}, {0, 1}, {0, 1, 3, 4, 2, 0}, {0, 1, 2, 4},
                                    {1, 0, 2, 5}, {1},    {1, 0, 5},          {1, 0, 5, 4}};
    const std::string disk = prefix + "_disk.index";
    const size_t bytes = (1 + (edges.size() + per_sector - 1) / per_sector) * SECTOR_LEN;
    uint64_t metadata[] = {edges.size(), dim, 0, node_bytes, per_sector, 0, 0, bytes};
    pipeann::save_bin(disk, metadata, 8, 1);
    std::filesystem::resize_file(disk, bytes);
    std::fstream file(disk, std::ios::binary | std::ios::in | std::ios::out);
    IDs tags;
    std::vector<uint8_t> codes;
    for (uint32_t i = 0; i < edges.size(); ++i) {
      file.seekp((1 + i / per_sector) * SECTOR_LEN + (i % per_sector) * node_bytes);
      std::array<float, dim> coords;
      coords.fill(static_cast<float>(i));
      uint32_t count = edges[i].size();
      file.write(reinterpret_cast<const char *>(coords.data()), sizeof(coords));
      file.write(reinterpret_cast<const char *>(&count), sizeof(count));
      file.write(reinterpret_cast<const char *>(edges[i].data()), count * sizeof(uint32_t));
      tags.push_back(100 + i);
      codes.push_back(i);
    }
    check(file.good(), "writing test graph failed");
    pipeann::save_bin(disk + ".tags", tags.data(), tags.size(), 1);
    pipeann::save_bin(prefix + "_pq_compressed.bin", codes.data(), codes.size(), 1);

    const std::string pivots = prefix + "_pq_pivots.bin";
    std::vector<float> centers(256 * dim), mean(dim, 0);
    for (size_t i = 0; i < centers.size(); ++i) {
      centers[i] = static_cast<float>(i / dim);
    }
    IDs permutation(dim), chunks{0, dim};
    std::iota(permutation.begin(), permutation.end(), 0);
    uint64_t offsets[5] = {8 + 5 * sizeof(uint64_t)};
    offsets[1] = offsets[0] + pipeann::save_bin(pivots, centers.data(), 256, dim, offsets[0]);
    offsets[2] = offsets[1] + pipeann::save_bin(pivots, mean.data(), dim, 1, offsets[1]);
    offsets[3] = offsets[2] + pipeann::save_bin(pivots, permutation.data(), dim, 1, offsets[2]);
    offsets[4] = offsets[3] + pipeann::save_bin(pivots, chunks.data(), 2, 1, offsets[3]);
    pipeann::save_bin(pivots, offsets, 5, 1);
  }

  void run(const std::string &dir, bool warm) {
    const std::string prefix = dir + "/base";
    make_index(prefix);
    setenv("WARM_RECOVERY_LOG_ENABLE", warm ? "1" : "0", 1);
    setenv("WARM_RECOVERY_LOG_DIR", dir.c_str(), 1);
    pipeann::Parameters params;
    params.Set<unsigned>("num_threads", 2);
    params.Set<unsigned>("L_disk", 8);
    params.Set<unsigned>("R_disk", degree);
    params.Set<unsigned>("C", 32);
    params.Set<unsigned>("beamwidth", 2);
    params.Set<float>("alpha_disk", 1.2f);
    params.Set<bool>("warm_enable", warm);
    params.Set<unsigned>("warm_block_base_k", 4);
    params.Set<unsigned>("warm_block_capacity", 12);
    params.Set<bool>("async_beam_enable", warm);
    pipeann::DistanceL2 dist;
    pipeann::DynamicSSDIndex<float> index(params, prefix, dir + "/merged", &dist, pipeann::Metric::L2);
    auto &ssd = *index._disk_index;
    const auto old_log = ssd.warm_recovery_logger.path();
    auto nearest = [&](float value) {
      std::array<float, dim> query;
      query.fill(value);
      uint32_t tag = 0;
      float distance = 0;
      index.search(query.data(), 1, 0, 8, 2, &tag, &distance, nullptr);
      return tag;
    };
    check(nearest(0) == 100, "initial entry point is unreachable");
    index.lazy_delete(100);
    index.lazy_delete(101);
    index.lazy_delete(100);
    check(nearest(0) == 102, "lazy-deleted tags are still visible");
#ifdef BG_IO_THREAD
    // Hold the merge at the background-write barrier after the deletion sets
    // switch. This makes the overlap with search independent of disk speed.
    std::unique_lock pause(ssd.bg_idle_mu);
    const int initial_set = index.active_delete_set;
    auto merge = std::async(std::launch::async, [&] { index.final_merge(2, 20); });
    while (true) {
      std::shared_lock guard(ssd.delete_lock);
      if (index.active_delete_set != initial_set) {
        break;
      }
      guard.unlock();
      std::this_thread::yield();
    }
    const auto during_merge = nearest(0);
    index.lazy_delete(104);  // belongs to the next batch
    const auto after_delete = nearest(4);
    pause.unlock();
    merge.get();
    check(during_merge == 102 && after_delete != 104 && after_delete != 0, "deleted tag visible during merge");
    check(nearest(4) != 104, "next deletion batch was lost at publication");
#else
    index.final_merge(2, 20);
#endif
    check(ssd.cur_id == 6 && ssd.id2tag(ssd.get_init_ids()[0]) == 103, "incorrect replacement medoid");
    check(nearest(3) == 103, "search failed after reload");

    // Compare by tag because parallel compaction can assign IDs in any order.
    const std::vector<IDs> disk_expected = {{103, 104}, {102, 104}, {103, 102, 105}, {}, {103, 105}, {103, 105, 104}};
    const std::vector<IDs> warm_expected = {{103, 104}, {102, 104}, {102, 105}, {}, {105}, {105, 104}};
    std::ifstream file(ssd._disk_index_file, std::ios::binary);
    for (uint32_t id = 0; id < ssd.cur_id; ++id) {
      const uint32_t tag = ssd.id2tag(id);
      check(tag >= 102 && tag <= 107 && ssd.data[id] == tag - 100, "tag/PQ mismatch");
      file.seekg((1 + id / per_sector) * SECTOR_LEN + (id % per_sector) * node_bytes);
      std::array<float, dim> coords;
      uint32_t count;
      file.read(reinterpret_cast<char *>(coords.data()), sizeof(coords));
      file.read(reinterpret_cast<char *>(&count), sizeof(count));
      check(file.good() && coords[0] == tag - 100 && count <= degree, "invalid compacted node");
      IDs neighbors(count);
      for (auto &nbr : neighbors) {
        file.read(reinterpret_cast<char *>(&nbr), sizeof(nbr));
        check(file.good() && nbr < ssd.cur_id, "out-of-range disk neighbor");
        nbr = ssd.id2tag(nbr);
      }
      check(neighbors == disk_expected[tag - 102], "wrong direct replacement, duplicate or self edge");
      ssd.warm_graph.snapshot_neighbors(id, neighbors);
      for (auto &nbr : neighbors) {
        check(nbr < ssd.cur_id, "stale WarmGraph ID");
        nbr = ssd.id2tag(nbr);
      }
      check(neighbors == (warm ? warm_expected[tag - 102] : IDs{}), "WarmGraph remap failed");
    }
    if (warm) {
      check(ssd.warm_recovery_logger.enabled() && ssd.warm_recovery_logger.path() != old_log,
            "compaction reused the old recovery log");
    }

    // The entry point now has no surviving neighbor. Its fallback must still be live.
    for (auto tag : {102u, 103u, 104u}) {
      index.lazy_delete(tag);
    }
    index.final_merge(2);
    check(ssd.cur_id == 3 && ssd.get_init_ids()[0] < 3 && nearest(5) >= 105, "invalid fallback medoid");

    for (auto tag : {105u, 106u, 107u}) {
      index.lazy_delete(tag);
    }
    bool rejected = false;
    try {
      index.final_merge(2);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    check(rejected && ssd.cur_id == 3 && nearest(5) == 0, "empty merge lost pending deletes");
    std::array<float, dim> point;
    point.fill(8);
    index.insert(point.data(), 108);
    index.final_merge(2);
    check(ssd.cur_id == 1 && nearest(8) == 108, "insert and retry after a rejected merge failed");
    const auto &out = index._disk_index_prefix_in;
    check(std::filesystem::file_size(out + "_disk.index.tags") == 8 + sizeof(uint32_t) &&
              std::filesystem::file_size(out + "_pq_compressed.bin") == 9,
          "reused output prefix contains trailing tag or PQ records");
    point.fill(9);
    index.insert(point.data(), 109);
    index.lazy_delete(108);
    index.final_merge(2);
    check(ssd.cur_id == 1 && nearest(9) == 109, "updating a single-node index failed");
    ssd.warm_recovery_logger.stop();
  }
}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: test_delete_merge warm|disk\n";
    return 1;
  }
  auto dir = (std::filesystem::temp_directory_path() / "asymann-delete-XXXXXX").string();
  check(mkdtemp(dir.data()) != nullptr, "could not create test directory");
  try {
    run(dir, std::string(argv[1]) == "warm");
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\nTest files retained in " << dir << '\n';
    return 1;
  }
  std::filesystem::remove_all(dir);
  return 0;
}
