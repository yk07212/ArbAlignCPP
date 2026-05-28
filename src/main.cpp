#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <optional>
#include <vector>
#include <string>
#include <omp.h>
#include "arbalign.h"

static Molecule load_and_maybe_mpa(const std::string& path, bool mpa) {
    Molecule m = Molecule::from_xyz(path);
    if (mpa) m.to_principal_axes();
    return m;
}

struct Options {
    bool m_minimal_information = false;
    bool m_do_mpa              = false;
    bool m_do_sort             = false;
    std::string m_sort_file;
    double m_sort_threshold    = 0.0;
    int m_num_threads          = 1;
    std::vector<std::string> m_positional;
    std::string m_prog_name;
};

static std::optional<Options> parse_args(int argc, char* argv[]) {
    Options opts;
    opts.m_prog_name = argv[0];

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--MI") {
            opts.m_minimal_information = true;
        } else if (arg == "--MPA") {
            opts.m_do_mpa = true;
        } else if (arg == "--THREADS") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --THREADS requires <int>\n";
                return std::nullopt;
            }
            try {
                opts.m_num_threads = std::stoi(argv[++i]);
            } catch (...) {
                std::cerr << "Error: --THREADS argument must be an integer\n";
                return std::nullopt;
            }
            if (opts.m_num_threads <= 0) {
                std::cerr << "Error: --THREADS must be > 0\n";
                return std::nullopt;
            }
        } else if (arg == "--SORT") {
            if (i + 2 >= argc) {
                std::cerr << "Error: --SORT requires <list.txt> <threshold>\n";
                return std::nullopt;
            }
            opts.m_do_sort = true;
            opts.m_sort_file = argv[++i];
            try {
                opts.m_sort_threshold = std::stod(argv[++i]);
            } catch (...) {
                std::cerr << "Error: --SORT threshold must be a number\n";
                return std::nullopt;
            }
        } else {
            opts.m_positional.push_back(arg);
        }
    }

    if (opts.m_do_sort && !opts.m_positional.empty()) {
        std::cerr << "Error: --SORT cannot be combined with positional file arguments\n";
        std::cerr << "Error caused by: " << opts.m_positional.front() << "\n";
        return std::nullopt;
    }
    return opts;
}

static std::vector<std::string> read_file_list(const std::string& path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Error: cannot open " + path);

    std::vector<std::string> files;
    std::string line;
    while (std::getline(f, line)) {
        auto start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        auto end = line.find_last_not_of(" \t\r\n");
        files.push_back(line.substr(start, end - start + 1));
    }
    return files;
}

static std::vector<Molecule> load_molecules(const std::vector<std::string>& files,
                                             const Options& opts) {
    int n = static_cast<int>(files.size());
    if (!opts.m_minimal_information) std::cout << "Building " << n << " molecules\n";

    std::vector<Molecule> mols;
    mols.reserve(n);
    int count = 0;
    for (const auto& p : files) {
        ++count;
        if (!opts.m_minimal_information)
            std::cout << "Loading " << p << " (" << count << "/" << n << ")\n";
        try {
            mols.push_back(load_and_maybe_mpa(p, opts.m_do_mpa));
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("Error loading ") + p + ": " + e.what());
        }
    }
    return mols;
}

static std::vector<char> dedupe_by_rmsd(const std::vector<Molecule>& mols,
                                         const Options& opts,
                                         const std::vector<std::string>& files) {
    int n = static_cast<int>(mols.size());
    std::vector<char> alive(n, 1);

    for (int i = 0; i < n; ++i) {
        if (!alive[i]) continue;
        if (!opts.m_minimal_information) std::cout << "Sweep from file number " << i + 1 << "\n";

        bool had_error = false;
        std::string error_msg;

        #pragma omp parallel for schedule(dynamic)
        for (int j = i + 1; j < n; ++j) {
            if (had_error || !alive[j]) continue;
            try {
                double rmsd = arbalign::align(mols[i], mols[j]).m_rmsd;
                if (rmsd < opts.m_sort_threshold)
                    alive[j] = 0;
            } catch (const std::exception& e) {
                #pragma omp critical
                {
                    if (!had_error) {
                        had_error = true;
                        error_msg = std::string("Error comparing ") + files[i]
                                    + " vs " + files[j] + ": " + e.what();
                    }
                }
            }
        }

        if (had_error)
            throw std::runtime_error(error_msg);
    }

    return alive;
}

static void write_results(const std::vector<std::string>& files,
                           const std::vector<char>& alive, const Options& opts) {
    int n = static_cast<int>(files.size());
    std::ofstream out("results.txt");
    if (!out)
        throw std::runtime_error("Error: cannot write results.txt");

    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (alive[i]) { out << files[i] << "\n"; ++kept; }
    }

    if (!opts.m_minimal_information)
        std::cout << "Kept " << kept << " of " << n << " -> results.txt\n";
}

static int run_sort_mode(const Options& opts) {
    auto files = read_file_list(opts.m_sort_file);
    auto mols  = load_molecules(files, opts);

    omp_set_num_threads(opts.m_num_threads);
    Eigen::initParallel();

    auto alive = dedupe_by_rmsd(mols, opts, files);
    write_results(files, alive, opts);
    return EXIT_SUCCESS;
}

static int run_pairwise_mode(const Options& opts) {
    if (opts.m_positional.size() < 2) {
        std::cerr << "Usage: " << opts.m_prog_name << " mol1.xyz mol2.xyz [output name] [--MI] [--MPA]\n";
        std::cerr << "       " << opts.m_prog_name << " --SORT <list.txt> <threshold> [--MI] [--MPA]\n";
        return EXIT_FAILURE;
    }

    std::string stem = (opts.m_positional.size() >= 3) ? opts.m_positional[2] : "mol";
    std::string out1 = "aligned_" + stem + "1.xyz";
    std::string out2 = "aligned_" + stem + "2.xyz";

    try {
        Molecule mol1 = load_and_maybe_mpa(opts.m_positional[0], opts.m_do_mpa);
        Molecule mol2 = load_and_maybe_mpa(opts.m_positional[1], opts.m_do_mpa);

        arbalign::AlignResult result = arbalign::align(mol1, mol2);

        std::cout << std::fixed << std::setprecision(6);
        if (opts.m_minimal_information) {
            std::cout << result.m_rmsd << "\n";
        } else {
            std::cout << "RMSD: " << result.m_rmsd << "\n";
            result.m_mol1_principal.write_xyz(out1, "mol1 aligned");
            result.m_aligned_mol2.write_xyz(out2, "mol2 aligned");
            std::cout << "Written: " << out1 << "  " << out2 << "\n";
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Error: ") + e.what());
    }

    return EXIT_SUCCESS;
}

int main(int argc, char* argv[]) {
    std::cout << std::unitbuf; //Force SLURM  messages appear in real time.
    auto opts = parse_args(argc, argv);
    if (!opts) return EXIT_FAILURE;
    try {
        return opts->m_do_sort ? run_sort_mode(*opts)
                               : run_pairwise_mode(*opts);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
