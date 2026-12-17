#include "ssd_index.h"

#include <algorithm>

namespace pipeann {

  template<typename T, typename TagT>
  std::vector<uint32_t> SSDIndex<T, TagT>::warm_prebeam_search(const T *query, QueryBuffer<T> *query_buf,
                                                               uint32_t l_search, QueryStats *stats,
                                                               tsl::robin_set<uint32_t> *exclude_nodes) {
    std::vector<uint32_t> seeds;
    if (!warm_enable || !warm_prebeam_enable || !warm_graph.valid_node(medoids[0])) {
      return seeds;
    }

    double warm_graph_traversal_us = 0;

    const uint32_t l_pre = std::max<uint32_t>(warm_prebeam_topk_seed, warm_prebeam_L);
    const uint32_t pre_beam = std::max<uint32_t>(1, warm_prebeam_beamwidth);

    std::vector<Neighbor> retset(l_pre + 16);
    tsl::robin_set<_u64> visited(4096);

    _u8 *pq_coord_scratch = query_buf->aligned_pq_coord_scratch;
    float *pq_dists = query_buf->aligned_pqtable_dist_scratch;
    float *dist_scratch = query_buf->aligned_dist_scratch;

    auto compute_dists = [this, pq_coord_scratch, pq_dists, dist_scratch](const uint32_t *ids, uint32_t n_ids,
                                                                           std::vector<float> &dists_out) {
      dists_out.resize(n_ids);
      uint32_t done = 0;
      while (done < n_ids) {
        const uint32_t chunk = std::min<uint32_t>(512, n_ids - done);
        ::aggregate_coords(ids + done, chunk, this->data.data(), this->n_chunks, pq_coord_scratch);
        ::pq_dist_lookup(pq_coord_scratch, chunk, this->n_chunks, pq_dists, dist_scratch);
        std::copy(dist_scratch, dist_scratch + chunk, dists_out.begin() + done);
        done += chunk;
      }
    };

    uint32_t cur_list_size = 0;
    uint32_t best_medoid = medoids[0];

    {
      std::vector<float> medoid_dist;
      compute_dists(&best_medoid, 1, medoid_dist);
      retset[cur_list_size] = Neighbor(best_medoid, medoid_dist[0], true);
      ++cur_list_size;
      visited.insert(best_medoid);
    }

    std::sort(retset.begin(), retset.begin() + cur_list_size);

    uint32_t k = 0;
    std::vector<uint32_t> frontier;
    std::vector<uint32_t> candidates;
    std::vector<uint32_t> nbrs;

    while (k < cur_list_size) {
      uint32_t nk = cur_list_size;
      frontier.clear();
      candidates.clear();

      uint32_t marker = k;
      uint32_t seen = 0;
      while (marker < cur_list_size && frontier.size() < pre_beam && seen < pre_beam) {
        if (retset[marker].flag) {
          ++seen;
          frontier.push_back(retset[marker].id);
          retset[marker].flag = false;
        }
        ++marker;
      }

      for (const uint32_t frontier_id : frontier) {
        nbrs.clear();
        warm_graph.snapshot_neighbors(frontier_id, nbrs);
        for (const uint32_t nbr_id : nbrs) {
          if (nbr_id >= this->cur_id) {
            continue;
          }
          if (visited.find(nbr_id) == visited.end()) {
            visited.insert(nbr_id);
            candidates.push_back(nbr_id);
          }
        }
      }

      if (!candidates.empty()) {
        std::vector<float> cand_dists;
        compute_dists(candidates.data(), static_cast<uint32_t>(candidates.size()), cand_dists);

        for (uint32_t i = 0; i < candidates.size(); ++i) {
          const uint32_t id = candidates[i];
          const float dist = cand_dists[i];

          if (cur_list_size == l_pre && dist >= retset[cur_list_size - 1].distance) {
            continue;
          }

          Neighbor nn(id, dist, true);
          const auto r = InsertIntoPool(retset.data(), cur_list_size, nn);

          if (cur_list_size < l_pre) {
            ++cur_list_size;
          }
          if (r < nk) {
            nk = r;
          }
        }
      }

      if (nk <= k) {
        k = nk;
      } else {
        ++k;
      }
    }

    std::sort(retset.begin(), retset.begin() + cur_list_size);

    const uint32_t seed_count = std::min<uint32_t>(warm_prebeam_topk_seed, l_search);
    
    // if (seed_count < cur_list_size) {
    //   std::nth_element(retset.begin(), retset.begin() + seed_count, retset.begin() + cur_list_size);
    // }
    // std::sort(retset.begin(), retset.begin() + seed_count);
    
    seeds.reserve(std::min<uint32_t>(seed_count, static_cast<uint32_t>(cur_list_size)));
    std::shared_lock deletion_guard(delete_lock);
    for (uint32_t i = 0; i < cur_list_size && seeds.size() < seed_count; ++i) {
      if (exclude_nodes != nullptr && exclude_nodes->find(id2tag(retset[i].id)) != exclude_nodes->end()) {
        continue;
      }
      seeds.push_back(retset[i].id);
    }
    return seeds;
  }

  template class SSDIndex<float>;
  template class SSDIndex<_s8>;
  template class SSDIndex<_u8>;

}  // namespace pipeann
