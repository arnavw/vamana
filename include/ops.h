#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <parlay/random.h>

#include <algorithm>

#include "beamSearch.h"
#include "graph.h"
#include "index.h"
#include "mips_point.h"
#include "stats.h"
#include "types.h"

namespace vamana {

template <typename PointRange,
          typename QPointRange,
          typename QQPointRange,
          typename indexType>
void create_index(Graph<indexType>& G,
                  BuildParams& BP,
                  PointRange& Points,
                  QPointRange& Q_Points,
                  QQPointRange& QQ_Points) {
  parlay::internal::timer t("ANN");

  using index = knn_index<QPointRange, QQPointRange, indexType>;
  index I(BP);
  indexType start_point;
  double idx_time;
  stats<unsigned int> BuildStats(G.size());

  std::cout << "Build params: R = " << BP.R << ", L = " << BP.L
            << ", alpha = " << BP.alpha << ", num_passes = " << BP.num_passes
            << std::endl;
  I.build_index(G, Q_Points, QQ_Points, BuildStats);
  start_point = I.get_start();
  idx_time = t.next_time();

  BuildStats.print_build_stats(G, idx_time);
  Graph_ G_("Vamana", BP, G, idx_time);
  G_.print();
}

template <typename PointRange,
          typename QPointRange,
          typename QQPointRange,
          typename indexType>
std::pair<parlay::sequence<parlay::sequence<indexType>>,
          parlay::sequence<
              parlay::sequence<typename PointRange::value_type::distanceType>>>
query_index(Graph<indexType>& G,
            QueryParams& QP,
            PointRange& Query_Points,
            QPointRange& Q_Query_Points,
            QQPointRange& QQ_Query_Points,
            PointRange& Points,
            QPointRange& Q_Points,
            QQPointRange& QQ_Points,
            indexType start_point,
            bool verbose = false) {
  if (Query_Points.size() == 0) {
    throw std::runtime_error("Query points are empty");
  }

  QP.limit = (long)G.size();
  QP.degree_limit = (long)G.max_degree();

  stats<indexType> QueryStats(Query_Points.size());
  QueryStats.clear();

  auto [all_ngh, all_dist] =
      qsearchAll<PointRange, QPointRange, QQPointRange, indexType>(
          Query_Points, Q_Query_Points, QQ_Query_Points, G, Points, Q_Points,
          QQ_Points, QueryStats, start_point, QP);

  if (verbose) {
    QueryStats.print_query_stats();
  }

  return {all_ngh, all_dist};
}

}  // namespace vamana
