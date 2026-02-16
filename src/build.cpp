#include <cstdlib>
#include <iostream>
#include <string>

#include "mips_point.h"
#include "ops.h"
#include "point_range.h"
#include "pq_point_range.h"

using namespace vamana;

void print_usage() {
  std::cerr
      << "Usage: build [options] <points_path> <graph_outfile>\n"
      << "       build [options] --pq <codes_path> <centroids_path> <graph_outfile>\n"
      << "\n"
      << "Options:\n"
      << "  -R <int>       Max degree (default: 32, pq: 128)\n"
      << "  -L <int>       Beam width during build (default: 64, pq: 256)\n"
      << "  --alpha <f>    Pruning parameter (default: 1.0)\n"
      << "  --num-passes <n>  Number of passes (default: 2, pq: 1)\n"
      << "  --verbose      Enable verbose output\n"
      << "  --single-batch <n> Single batch size (default: 0)\n"
      << "  -Q <int>       Query beam width, 0 = unspecified (default: 0)\n"
      << "  --trim <f>     Quantization trim (default: 0.0)\n"
      << "  --rerank-factor <f> Rerank factor (default: 100)\n";
}

int main(int argc, char* argv[]) {
  bool pq_mode = false;
  bool verbose = false;
  long R = -1, L = -1, Q = 0;
  double alpha = 1.0, trim = 0.0, rerank_factor = 100;
  int num_passes = -1, single_batch = 0;

  // Collect positional args after parsing flags
  std::vector<std::string> positional;

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--pq") {
      pq_mode = true;
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (arg == "-R" && i + 1 < argc) {
      R = std::atol(argv[++i]);
    } else if (arg == "-L" && i + 1 < argc) {
      L = std::atol(argv[++i]);
    } else if (arg == "--alpha" && i + 1 < argc) {
      alpha = std::atof(argv[++i]);
    } else if (arg == "--num-passes" && i + 1 < argc) {
      num_passes = std::atoi(argv[++i]);
    } else if (arg == "--single-batch" && i + 1 < argc) {
      single_batch = std::atoi(argv[++i]);
    } else if (arg == "-Q" && i + 1 < argc) {
      Q = std::atol(argv[++i]);
    } else if (arg == "--trim" && i + 1 < argc) {
      trim = std::atof(argv[++i]);
    } else if (arg == "--rerank-factor" && i + 1 < argc) {
      rerank_factor = std::atof(argv[++i]);
    } else if (arg == "-h" || arg == "--help") {
      print_usage();
      return 0;
    } else if (arg[0] == '-') {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage();
      return 1;
    } else {
      positional.push_back(arg);
    }
  }

  // Apply per-mode defaults for params not explicitly set
  if (pq_mode) {
    if (R == -1) R = 128;
    if (L == -1) L = 256;
    if (num_passes == -1) num_passes = 1;
  } else {
    if (R == -1) R = 32;
    if (L == -1) L = 64;
    if (num_passes == -1) num_passes = 2;
  }

  BuildParams BP;
  BP.R = R;
  BP.L = L;
  BP.alpha = alpha;
  BP.num_passes = num_passes;
  BP.verbose = verbose;
  BP.single_batch = single_batch;
  BP.Q = Q;
  BP.trim = trim;
  BP.rerank_factor = rerank_factor;

  if (pq_mode) {
    if (positional.size() < 3) {
      std::cerr
          << "Usage: build [options] --pq <codes_path> <centroids_path> <graph_outfile>\n";
      return 1;
    }
    const auto& codes_path = positional[0];
    const auto& centroids_path = positional[1];
    const auto& graph_outfile = positional[2];

    try {
      PQPointRange point_range(codes_path.c_str(), centroids_path.c_str());
      Graph<unsigned int> G(BP.R, point_range.size());
      create_index(G, BP, point_range, point_range, point_range);
      G.save(const_cast<char*>(graph_outfile.c_str()));
    } catch (const std::exception& e) {
      std::cerr << "Error building index: " << e.what() << std::endl;
      return 1;
    }
  } else {
    if (positional.size() < 2) {
      std::cerr << "Usage: build [options] <points_path> <graph_outfile>\n";
      return 1;
    }
    const auto& base_path = positional[0];
    const auto& graph_outfile = positional[1];

    try {
      using Point = Mips_Point<float>;
      using PointRange_ = PointRange<Point>;

      PointRange_ Points(const_cast<char*>(base_path.c_str()));
      Graph<unsigned int> G(BP.R, Points.size());
      create_index(G, BP, Points, Points, Points);
      G.save(const_cast<char*>(graph_outfile.c_str()));
    } catch (const std::exception& e) {
      std::cerr << "Error building index: " << e.what() << std::endl;
      return 1;
    }
  }

  return 0;
}
