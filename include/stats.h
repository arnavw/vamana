#pragma once

#include <algorithm>
#include <queue>
#include <set>

#include "graph.h"
#include "parlay/parallel.h"
#include "parlay/primitives.h"
#include "types.h"

namespace vamana {

std::pair<double, int> graph_stats_(Graph<unsigned int>& G) {
  auto od = parlay::delayed_seq<size_t>(G.size(),
                                        [&](size_t i) { return G[i].size(); });
  size_t j = parlay::max_element(od) - od.begin();
  int maxDegree = od[j];
  size_t sum1 = parlay::reduce(od);
  double avg_deg = sum1 / ((double)G.size());
  return std::make_pair(avg_deg, maxDegree);
}

template <typename indexType>
struct stats {
  stats() {}

  stats(size_t n) {
    visited = parlay::sequence<indexType>(n, 0);
    distances = parlay::sequence<indexType>(n, 0);
  }

  parlay::sequence<indexType> visited;
  parlay::sequence<indexType> distances;

  void increment_dist(indexType i, indexType j) { distances[i] += j; }
  void increment_visited(indexType i, indexType j) { visited[i] += j; }

  parlay::sequence<indexType> visited_stats() {
    return statistics(this->visited);
  }
  parlay::sequence<indexType> dist_stats() {
    return statistics(this->distances);
  }

  void clear() {
    size_t n = visited.size();
    visited = parlay::sequence<indexType>(n, 0);
    distances = parlay::sequence<indexType>(n, 0);
  }

  parlay::sequence<indexType> statistics(parlay::sequence<indexType> s) {
    parlay::sequence<indexType> stats =
        parlay::tabulate(s.size(), [&](size_t i) { return s[i]; });
    parlay::sort_inplace(stats);
    indexType avg = (int)parlay::reduce(stats) / ((double)s.size());
    indexType tail_index = .99 * ((float)s.size());
    indexType tail = stats[tail_index];
    auto result = {avg, tail};
    return result;
  }

  void print_build_stats(Graph<unsigned int>& G, double build_time) {
    auto [avg_deg, max_deg] = graph_stats_(G);
    auto visited_stats_result = visited_stats();
    long build_num_distances =
        parlay::reduce(parlay::map(distances, [](auto x) { return (long)x; }));

    std::cout << "Build Statistics:" << std::endl;
    std::cout << "Average degree: " << avg_deg << std::endl;
    std::cout << "Maximum degree: " << max_deg << std::endl;
    std::cout << "Average visited: " << visited_stats_result[0]
              << ", Tail visited: " << visited_stats_result[1] << std::endl;
    std::cout << "Total distances computed: " << build_num_distances
              << std::endl;
    std::cout << "Build time: " << build_time << " seconds" << std::endl;
  }

  void print_query_stats() {
    auto visited_stats_result = visited_stats();
    auto dist_stats_result = dist_stats();

    std::cout << "Query Statistics:" << std::endl;
    std::cout << "Average distances computed: " << dist_stats_result[0]
              << std::endl;
    std::cout << "99th percentile distances computed: " << dist_stats_result[1]
              << std::endl;
    std::cout << "Average nodes visited: " << visited_stats_result[0]
              << std::endl;
    std::cout << "99th percentile nodes visited: " << visited_stats_result[1]
              << std::endl;
  }
};

struct Graph_ {
  std::string name;
  BuildParams params;
  long size;
  double avg_deg;
  int max_deg;
  double time;

  Graph_(std::string n, BuildParams p, Graph<unsigned int>& G, double t)
      : name(n), params(p), size(G.size()), time(t) {
    auto [ad, md] = graph_stats_(G);
    avg_deg = ad;
    max_deg = md;
  }

  void print() {
    std::cout << name << " graph built with " << size
              << " points and parameters " << params.R << ", " << params.L
              << ", " << params.alpha << ", " << params.num_passes << std::endl;
    std::cout << "Graph has average degree " << avg_deg
              << " and maximum degree " << max_deg << std::endl;
    std::cout << "Graph built in " << time << " seconds" << std::endl;
  }
};

}  // namespace vamana