#pragma once

#include <fcntl.h>
#include <parlay/internal/file_map.h>
#include <parlay/parallel.h>
#include <parlay/primitives.h>
#include <simsimd/simsimd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <bitset>
#include <iostream>

#include "types.h"

namespace vamana {

float mips_distance(const uint8_t* p, const uint8_t* q, unsigned d) {
  int result = 0;
  for (int i = 0; i < d; i++) {
    result += ((int32_t)q[i]) * ((int32_t)p[i]);
  }
  return -((float)result);
}

float mips_distance(const int8_t* p, const int8_t* q, unsigned d) {
  int result = 0;
  for (int i = 0; i < d; i++) {
    result += ((int32_t)q[i]) * ((int32_t)p[i]);
  }
  return -((float)result);
}

float mips_distance(const float* p, const float* q, unsigned d) {
  float result = 0;
  for (int i = 0; i < d; i++) {
    result += (q[i]) * (p[i]);
  }
  return -result;
}

float mips_distance(const simsimd_bf16_t* p,
                    const simsimd_bf16_t* q,
                    unsigned d) {
  simsimd_distance_t dot = 0.0f;
  simsimd_dot_bf16(p, q, d, &dot);
  return -(float)dot;
}

template <typename T_>
struct Mips_Point {
  using T = T_;
  using distanceType = float;
  using byte = uint8_t;

  struct parameters {
    int dims;
    int num_bytes() const { return dims * sizeof(T); }
    parameters() : dims(0) {}
    parameters(int dims) : dims(dims) {}
  };

  static distanceType d_min() { return -std::numeric_limits<float>::max(); }
  static bool is_metric() { return false; }
  T operator[](long i) const { return *(values + i); }

  float distance(const Mips_Point<T>& x) const {
    return mips_distance(this->values, x.values, params.dims);
  }

  void prefetch() const {
    int l = (params.dims * sizeof(T) - 1) / 64 + 1;
    for (int i = 0; i < l; i++) __builtin_prefetch((char*)values + i * 64);
  }

  long id() const { return id_; }

  Mips_Point() : values(nullptr), id_(-1), params(0) {}

  Mips_Point(byte* values, long id, parameters params)
      : values((T*)values), id_(id), params(params) {}

  bool operator==(const Mips_Point<T>& q) const {
    for (int i = 0; i < params.dims; i++) {
      if (values[i] != q.values[i]) {
        return false;
      }
    }
    return true;
  }

  bool same_as(const Mips_Point<T>& q) const { return values == q.values; }

  void normalize() {
    double norm = 0.0;
    for (int j = 0; j < params.dims; j++) norm += values[j] * values[j];
    norm = std::sqrt(norm);
    if (norm == 0) norm = 1.0;
    float inv_norm = 1.0 / norm;
    for (int j = 0; j < params.dims; j++) values[j] = values[j] * inv_norm;
  }

  template <typename Point>
  static void translate_point(byte* values,
                              const Point& p,
                              const parameters& params) {
    for (int j = 0; j < params.dims; j++) ((T*)values)[j] = (T)p[j];
  }

  template <typename PR>
  static parameters generate_parameters(const PR& pr) {
    return parameters(pr.dimension());
  }

 private:
  T* values;
  long id_;
  parameters params;
};

}  // namespace vamana