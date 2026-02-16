lock-free, deterministic implementation of [Vamana](https://proceedings.neurips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf) using the excellent [parlaylib](https://github.com/cmuparlay/parlaylib)

supports MIPS over int8/float/bfloat16 vectors and PQ based search.

```bash
mkdir build && cd build
cmake ..
make -j
```

```bash
# MIPS index
./build_index <points_path> <graph_outfile>

# PQ index
./build_index --pq <codes_path> <centroids_path> <graph_outfile>
```
