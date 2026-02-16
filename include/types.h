#ifndef ALGORITHMS_ANN_TYPES_H_
#define ALGORITHMS_ANN_TYPES_H_

#ifndef TYPES
#define TYPES

#include <parlay/parallel.h>
#include <parlay/primitives.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>

namespace vamana {

// aligned_alloc wrapper: macOS requires size to be a multiple of alignment
inline void* aligned_alloc_compat(size_t alignment, size_t size) {
  size = (size + alignment - 1) & ~(alignment - 1);
  return aligned_alloc(alignment, size);
}

struct BuildParams {
  long R;          // vamana and pynnDescent
  long L;          // vamana
  double alpha;    // vamana and pyNNDescent
  int num_passes;  // vamana

  bool verbose;

  int single_batch;  // vamana
  long Q = 0;  // beam width to pass onto query (0 indicates none specified)
  double trim = 0.0;           // for quantization
  double rerank_factor = 100;  // for reranking, k * factor = to rerank

  BuildParams(long R,
              long L,
              double alpha,
              int num_passes,
              bool verbose,
              int single_batch,
              long Q,
              double trim,
              double rerank_factor)
      : R(R),
        L(L),
        alpha(alpha),
        num_passes(num_passes),
        verbose(verbose),
        single_batch(single_batch),
        Q(Q),
        trim(trim),
        rerank_factor(rerank_factor) {}

  BuildParams() {}

  long max_degree() { return R; }
};

struct QueryParams {
  long k;
  long beamSize;
  double cut;
  long limit;
  long degree_limit;
  int rerank_factor = 100;
  float pad = 1.0;

  QueryParams(long k,
              long Q,
              double cut,
              long limit,
              long dg,
              double rerank_factor = 100)
      : k(k),
        beamSize(Q),
        cut(cut),
        limit(limit),
        degree_limit(dg),
        rerank_factor(rerank_factor) {}

  QueryParams() {}
};

#endif
}  // end namespace

#endif  // ALGORITHMS_ANN_TYPES_H_