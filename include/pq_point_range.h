#pragma once

#include <simsimd/simsimd.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

#include "parlay/parallel.h"
#include "parlay/primitives.h"

namespace vamana {

struct PQPoint {
  using distanceType = float;
  using byte = uint8_t;

  struct parameters {
    int n_groups;    // Number of PQ groups
    int n_centers;   // Number of centers per group
    int subvec_dim;  // Dimension of each subvector

    // Centroids stored as BF16
    std::shared_ptr<simsimd_bf16_t[]> centroids;

    parameters()
        : n_groups(0), n_centers(0), subvec_dim(0), centroids(nullptr) {}

    parameters(int n_groups, int n_centers, int subvec_dim)
        : n_groups(n_groups), n_centers(n_centers), subvec_dim(subvec_dim) {
      size_t total_size = (size_t)n_groups * n_centers * subvec_dim;

      simsimd_bf16_t* ptr = (simsimd_bf16_t*)aligned_alloc_compat(
          1l << 21, total_size * sizeof(simsimd_bf16_t));
      if (ptr) {
#ifdef __linux__
        madvise(ptr, total_size * sizeof(simsimd_bf16_t), MADV_HUGEPAGE);
#endif
      }
      if (!ptr) throw std::bad_alloc();

      centroids = std::shared_ptr<simsimd_bf16_t[]>(ptr, std::free);
    }

    // Return how many bytes each code vector uses (i.e. n_groups).
    // The code is storing 1 byte per group => total n_groups bytes.
    int num_bytes() const { return n_groups; }
  };

  static distanceType d_min() { return std::numeric_limits<float>::lowest(); }
  static bool is_metric() { return true; }  // L2 is a valid metric now

  // Access the code for group i
  uint8_t operator[](long i) const { return codes[i]; }

  float asymmetric_distance(const PQPoint& x) const {
    float result = 0.0f;
    // The lookup_tables now contains squared L2 distances
    // between query subvectors and all centroids
    for (int g = 0; g < params.n_groups; g++) {
      // Index into the precomputed squared distances table using the codes
      float dist = lookup_tables[g * params.n_centers + x.codes[g]];
      result += dist;  // Sum up distances across groups
    }
    return result;
  }

  float distance(const PQPoint& x) const {
    // if *this is a query vector (is_vector==true),
    // do the query's "asymmetric_distance()" approach.
    if (is_vector) {
      return asymmetric_distance(x);
    }
    // if x is a query vector, do x's "asymmetric_distance".
    else if (x.is_vector) {
      return x.asymmetric_distance(*this);
    } else {
      throw std::runtime_error("Only asymmetric distance is supported");
    }
  }

  void prefetch() const {
    int l = (params.num_bytes() - 1) / 64 + 1;
    for (int i = 0; i < l; i++) {
      __builtin_prefetch((char*)codes + i * 64);
      if (lookup_tables) __builtin_prefetch((char*)lookup_tables + i * 64);
    }
  }

  long id() const { return id_; }

  PQPoint()
      : codes(nullptr), lookup_tables(nullptr), id_(-1), is_vector(false) {}

  // Constructor for a code-based point
  PQPoint(byte* codes, long id, parameters params)
      : codes((uint8_t*)codes),
        lookup_tables(nullptr),
        id_(id),
        params(params),
        is_vector(false) {}

  // Constructor for a query-based point
  PQPoint(float* lookup_tables, long id, parameters params)
      : codes(nullptr),
        lookup_tables(lookup_tables),
        id_(id),
        params(params),
        is_vector(true) {}

  bool operator==(const PQPoint& q) const {
    // If both are codes or both are vectors, compare group-by-group data
    if ((is_vector && q.is_vector) || (!is_vector && !q.is_vector)) {
      for (int i = 0; i < params.n_groups; i++) {
        if (is_vector) {
          // Compare the float values
          if (lookup_tables[i] != q.lookup_tables[i]) return false;
        } else {
          // Compare the codes
          if (codes[i] != q.codes[i]) return false;
        }
      }
      return true;
    }
    return false;
  }

  bool same_as(const PQPoint& q) const { return *this == q; }

  // For building the codes (not the query tables),
  // we just copy n_groups bytes from 'p'.
  template <typename Point>
  static void translate_point(byte* codes,
                              const Point& p,
                              const parameters& params) {
    std::memcpy(codes, p.data(), params.num_bytes());
  }

  template <typename PR>
  static parameters generate_parameters(const PR& pr) {
    return pr.get_parameters();
  }

  float* get_lookup_tables() const { return lookup_tables; }

 private:
  uint8_t* codes;        // code-based representation (n_groups bytes)
  float* lookup_tables;  // L2 distance table for queries
  long id_;
  parameters params;
  bool is_vector;
};

////////////////////////////////////////////////////////////////////////////////

struct PQPointRange {
  using Point = PQPoint;
  using value_type = Point;
  bool is_query_range;  // Flag to indicate the type of range

  // code-based points
  PQPointRange(const char* codes_file, const char* centroids_file)
      : is_query_range(false) {
    load_centroids(centroids_file);
    load_codes(codes_file);
  }

  // query-based points
  PQPointRange(const simsimd_bf16_t* query_data,
               size_t num_queries,
               size_t query_dim,
               const Point::parameters& input_params)
      : is_query_range(true), params(input_params) {
    if (query_dim % params.subvec_dim != 0) {
      throw std::runtime_error(
          "Query dimension must be divisible by subvec_dim");
    }

    num_points = static_cast<int>(num_queries);
    // Build a PQPoint for each query
    auto points = parlay::sequence<Point>(num_queries);

    parlay::parallel_for(0, num_queries, [&](size_t i) {
      points[i] =
          create_query(query_data + i * query_dim, static_cast<long>(i));
    });

    // Flatten all queries’ group x center distance tables
    size_t total_size =
        static_cast<size_t>(num_queries) * params.n_groups * params.n_centers;
    float* combined_tables = new float[total_size];

    parlay::parallel_for(0, num_queries, [&](size_t i) {
      float* src = points[i].get_lookup_tables();
      std::memcpy(combined_tables + i * (params.n_groups * params.n_centers),
                  src, params.n_groups * params.n_centers * sizeof(float));
    });

    // Store the combined buffer
    codes.reset(reinterpret_cast<uint8_t*>(combined_tables));
  }

  size_t size() const { return static_cast<size_t>(num_points); }
  unsigned int dimension() const { return params.n_groups; }

  // Modified operator[] to handle both code-based and query-based points
  Point operator[](size_t i) const {
    if (is_query_range) {
      // Query-based point
      float* lookup_tables = reinterpret_cast<float*>(codes.get()) +
                             i * (params.n_groups * params.n_centers);
      return Point(lookup_tables, static_cast<long>(i), params);
    } else {
      // Code-based point
      return Point(codes.get() + i * params.num_bytes(), static_cast<long>(i),
                   params);
    }
  }

  const Point::parameters& get_parameters() const { return params; }

  Point create_query(const simsimd_bf16_t* query_vector, long id) const {
    // Allocate table for squared distances between query subvectors and
    // centroids
    auto tables = std::make_unique<float[]>(params.n_groups * params.n_centers);

    // For each group
    for (int g = 0; g < params.n_groups; g++) {
      const simsimd_bf16_t* query_subvec = query_vector + g * params.subvec_dim;

      // For each centroid in this group
      for (int c = 0; c < params.n_centers; c++) {
        const simsimd_bf16_t* centroid =
            &params.centroids[g * params.n_centers * params.subvec_dim +
                              c * params.subvec_dim];

        // Compute squared L2 distance between query subvector and centroid
        simsimd_distance_t d = 0.0;
        simsimd_l2sq_bf16(query_subvec, centroid, params.subvec_dim, &d);
        float sqdist = static_cast<float>(d);
        tables[g * params.n_centers + c] = sqdist;
      }
    }

    return Point(tables.release(), id, params);
  }

  void load_centroids(const char* filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open centroids file");

    int n_groups, n_centers, subvec_dim;
    file.read(reinterpret_cast<char*>(&n_groups), sizeof(int));
    file.read(reinterpret_cast<char*>(&n_centers), sizeof(int));
    file.read(reinterpret_cast<char*>(&subvec_dim), sizeof(int));

    std::cout << "Loading centroids: " << n_groups << " groups, " << n_centers
              << " centers, " << subvec_dim << " dim (per group)\n";

    params = Point::parameters(n_groups, n_centers, subvec_dim);

    size_t total_size = (size_t)n_groups * n_centers * subvec_dim;
    size_t BLOCK_SIZE = 1000000;
    size_t index = 0;

    while (index < total_size) {
      size_t floor = index;
      size_t ceiling = std::min(index + BLOCK_SIZE, total_size);
      size_t block_size = ceiling - floor;

      auto temp_block = std::make_unique<simsimd_bf16_t[]>(block_size);
      file.read(reinterpret_cast<char*>(temp_block.get()),
                block_size * sizeof(simsimd_bf16_t));

      parlay::parallel_for(0, block_size, [&](size_t i) {
        params.centroids.get()[floor + i] = temp_block[i];
      });

      index = ceiling;
    }
  }

  void load_codes(const char* filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Failed to open codes file");

    file.read(reinterpret_cast<char*>(&num_points), sizeof(int));
    int dimension;
    file.read(reinterpret_cast<char*>(&dimension), sizeof(int));

    // For code-based points, each point uses n_groups bytes
    size_t total_bytes = (size_t)num_points * params.num_bytes();
    size_t BLOCK_SIZE = 1000000;

    uint8_t* ptr = (uint8_t*)aligned_alloc_compat(1l << 21, total_bytes);
#ifdef __linux__
    if (ptr) madvise(ptr, total_bytes, MADV_HUGEPAGE);
#endif

    if (!ptr) throw std::bad_alloc();
    codes = std::unique_ptr<uint8_t[]>(ptr);

    // Block-based reading
    size_t index = 0;
    while (index < (size_t)num_points) {
      size_t floor = index;
      size_t ceiling = std::min(index + BLOCK_SIZE, (size_t)num_points);
      size_t block_size = (ceiling - floor) * params.num_bytes();

      auto temp_block = std::make_unique<uint8_t[]>(block_size);
      file.read(reinterpret_cast<char*>(temp_block.get()), block_size);

      parlay::parallel_for(floor, ceiling, [&](size_t i) {
        std::memcpy(codes.get() + i * params.num_bytes(),
                    temp_block.get() + (i - floor) * params.num_bytes(),
                    params.num_bytes());
      });

      index = ceiling;
    }
  }

  Point::parameters params;
  std::unique_ptr<uint8_t[]> codes;
  int num_points;
};

}  // namespace vamana