# ArbAlign C++

C++ port of [ArbAlign](https://github.com/berhane/arbalign) & my first attempt at context engineering / vibe coding.

Uses the [lapjv](https://github.com/src-d/lapjv) C implementation for LAP, wrapped via Eigen, and [Eigen](https://eigen.tuxfamily.org/) for all matrix/vector math.


## Dependencies

- CMake ≥ 3.10
- C++17 compiler (GCC, Clang, MSVC)
- OpenMP (for parallel `--SORT` mode)
- Eigen 3.4 (fetched automatically by CMake)

## Build

```bash
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build .
```

Binary: `build/ArbAlignCPP`

## Usage

### Pairwise alignment

```bash
ArbAlignCPP mol1.xyz mol2.xyz [stem] [--MI] [--MPA]
```

Aligns `mol2` onto `mol1`. Writes `aligned_<stem>1.xyz` and `aligned_<stem>2.xyz` (default stem: `mol`).

```
RMSD: 0.012345
Written: aligned_mol1.xyz  aligned_mol2.xyz
```

### Deduplication / sort mode

```bash
ArbAlignCPP --SORT list.txt <threshold> [--MI] [--MPA] [--THREADS <n>]
```

Reads a list of `.xyz` files (one per line), computes pairwise RMSD, removes duplicates below `threshold`. Survivors written to `results.txt`.

Intended for post-optimization workflows where structures are energy-sorted and you want unique geometries.

### Flags

| Flag | Description |
|------|-------------|
| `--MI` | Minimal information — print only RMSD value (pairwise) or suppress progress (sort) |
| `--MPA` | Pre-align each molecule to its principal axes before alignment |
| `--SORT <list.txt> <threshold>` | Deduplication mode |
| `--THREADS <n>` | Number of OpenMP threads for `--SORT` (default: 1) |

