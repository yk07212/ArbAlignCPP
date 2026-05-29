#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "lap_eigen.h"
#include "molecule.h"

namespace arbalign {

struct AlignResult {
    double m_rmsd;
    Eigen::VectorXi m_atom_order;   // atom_order[i] = sorted-mol2 index aligned to mol1 atom i
    Molecule m_mol1_principal;      // mol1 in principal frame
    Molecule m_aligned_mol2;        // mol2 reordered + Kabsch-rotated in same frame
};

inline Molecule sort_atoms_alphabetically(const Molecule& mol) {
    int n = mol.size();
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);

    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const auto& la = mol.atom_labels()[a];
        const auto& lb = mol.atom_labels()[b];
        if (la != lb) return la < lb;
        if (mol.coords()(a, 0) != mol.coords()(b, 0)) return mol.coords()(a, 0) < mol.coords()(b, 0);
        if (mol.coords()(a, 1) != mol.coords()(b, 1)) return mol.coords()(a, 1) < mol.coords()(b, 1);
        return mol.coords()(a, 2) < mol.coords()(b, 2);
    });

    std::vector<std::string> sorted_labels(n);
    Eigen::MatrixX3d sorted_coords(n, 3);
    for (int i = 0; i < n; ++i) {
        sorted_labels[i]       = mol.atom_labels()[idx[i]];
        sorted_coords.row(i)   = mol.coords().row(idx[i]);
    }
    return Molecule(std::move(sorted_labels), std::move(sorted_coords));
}

inline std::map<std::string, std::vector<int>> group_by_label(const Molecule& mol) {
    std::map<std::string, std::vector<int>> groups;
    for (int i = 0; i < mol.size(); ++i)
        groups[mol.atom_labels()[i]].push_back(i);
    return groups;
}

// 48 matrices: 6 axis permutations × 8 sign combos.
// Applied as: new_coords = old_coords * op^T  (row convention).
// op(i, perm[i]) = sign[i]  →  new[i] = sign[i] * old[perm[i]]
inline std::vector<Eigen::Matrix3d> generate_symmetry_ops() {
    const std::vector<std::array<int, 3>> perms = {
        {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
    };
    const std::vector<std::array<int, 3>> signs = {
        { 1, 1, 1}, { 1, 1,-1}, { 1,-1, 1}, { 1,-1,-1},
        {-1, 1, 1}, {-1, 1,-1}, {-1,-1, 1}, {-1,-1,-1}
    };

    std::vector<Eigen::Matrix3d> ops;
    ops.reserve(48);
    for (const auto& p : perms) {
        for (const auto& s : signs) {
            Eigen::Matrix3d op = Eigen::Matrix3d::Zero();
            for (int i = 0; i < 3; ++i)
                op(i, p[i]) = static_cast<double>(s[i]);
            ops.push_back(op);
        }
    }
    return ops;
}

inline Eigen::MatrixXd build_distance_matrix(
    const Eigen::MatrixX3d& coords1, const std::vector<int>& idx1,
    const Eigen::MatrixX3d& coords2, const std::vector<int>& idx2)
{
    int n1 = static_cast<int>(idx1.size());
    int n2 = static_cast<int>(idx2.size());
    Eigen::MatrixXd dist(n1, n2);
    for (int i = 0; i < n1; ++i)
        for (int j = 0; j < n2; ++j)
            dist(i, j) = (coords1.row(idx1[i]) - coords2.row(idx2[j])).norm();
    return dist;
}

// Returns {rmsd, rotation_matrix R}. Inputs are recentered by unweighted
// geometric centroid (matches Kromann's rmsd reference).
inline std::pair<double, Eigen::Matrix3d> kabsch_rmsd(
    const Eigen::MatrixX3d& coords1, const Eigen::MatrixX3d& coords2)
{
    Eigen::MatrixX3d c1 = coords1.rowwise() - coords1.colwise().mean();
    Eigen::MatrixX3d c2 = coords2.rowwise() - coords2.colwise().mean();

    Eigen::Matrix3d H = c1.transpose() * c2;

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();

    // Match Kromann/Python convention: flip U[:,2] (left singular vector),
    // then R = U * V^T, and rotate c1 toward c2 (not c2 toward c1).
    // Flipping V[:,2] (right) instead gives different RMSD in the reflection case.
    if ((V * U.transpose()).determinant() < 0.0)
        U.col(2) *= -1.0;

    Eigen::Matrix3d R = U * V.transpose();

    Eigen::MatrixX3d rotated = c1 * R;
    double rmsd = std::sqrt((rotated - c2).rowwise().squaredNorm().mean());

    return {rmsd, R};
}

inline AlignResult align(const Molecule& mol1, const Molecule& mol2) {
    // Baseline: Kabsch RMSD on unsorted (original) atom order — mirrors Python's
    // InitRMSD_unsorted in compare() (ArbAlign.py:420-433).
    int n_orig = mol1.size();
    double init_rmsd = std::numeric_limits<double>::infinity();
    Eigen::Matrix3d init_R = Eigen::Matrix3d::Identity();
    if (n_orig == mol2.size())
        std::tie(init_rmsd, init_R) = kabsch_rmsd(mol1.coords(), mol2.coords());

    // Build an AlignResult from the baseline: identity permutation, mol2 Kabsch-rotated
    // onto mol1's centroid frame.
    auto make_baseline_result = [&]() -> AlignResult {
        Eigen::MatrixX3d c2 = mol2.coords().rowwise() - mol2.coords().colwise().mean();
        Eigen::MatrixX3d rotated = (init_R * c2.transpose()).transpose();
        Eigen::VectorXi identity(n_orig);
        std::iota(identity.data(), identity.data() + n_orig, 0);
        AlignResult r;
        r.m_rmsd           = init_rmsd;
        r.m_atom_order     = identity;
        r.m_mol1_principal = mol1;
        r.m_aligned_mol2   = Molecule(mol2.atom_labels(), rotated);
        return r;
    };

    // Early exit: structures are already effectively aligned in original order
    // (mirrors Python's ArbAlign.py:442 — skip brute force when init RMSD < 0.001).
    if (init_rmsd < 0.001)
        return make_baseline_result();

    Molecule mol1_s = sort_atoms_alphabetically(mol1);
    Molecule mol2_s = sort_atoms_alphabetically(mol2);

    auto groups1 = group_by_label(mol1_s);
    auto groups2 = group_by_label(mol2_s);

    for (const auto& [label, indices] : groups1) {
        auto it = groups2.find(label);
        if (it == groups2.end() || it->second.size() != indices.size())
            throw std::runtime_error("Composition mismatch for element: " + label);
    }

    int n = mol1_s.size();
    auto sym_ops = generate_symmetry_ops();

    // First label alphabetically (matches Python's sorted(Uniq)[0]).
    const std::string& first_label = groups1.begin()->first;
    const auto& idx1_first = groups1.at(first_label);
    const auto& idx2_first = groups2.at(first_label);
    int nf = static_cast<int>(idx1_first.size());

    // Build centred first-label subsets for the pre-loop LAP.
    Eigen::MatrixX3d A_first(nf, 3), B_first(nf, 3);
    for (int i = 0; i < nf; ++i) A_first.row(i) = mol1_s.coords().row(idx1_first[i]);
    for (int j = 0; j < nf; ++j) B_first.row(j) = mol2_s.coords().row(idx2_first[j]);
    A_first.rowwise() -= A_first.colwise().mean();
    B_first.rowwise() -= B_first.colwise().mean();

    double best_rmsd = std::numeric_limits<double>::infinity();
    Eigen::VectorXi best_perm(n);
    Eigen::MatrixX3d best_rotated(n, 3);
    std::vector<std::string> best_labels(n);

    int op_idx = 0;
    for (const auto& op : sym_ops) {
        Eigen::MatrixX3d B_first_t = B_first * op.transpose();
        Eigen::MatrixXd dist0(nf, nf);
        for (int i = 0; i < nf; ++i)
            for (int j = 0; j < nf; ++j)
                dist0(i, j) = (A_first.row(i) - B_first_t.row(j)).norm();
        auto lap0 = lap_eigen::solveLAP(dist0, true);

        Eigen::MatrixX3d b_perm = mol2_s.coords();
        for (int i = 0; i < nf; ++i)
            b_perm.row(idx2_first[i]) = mol2_s.coords().row(idx2_first[lap0.row_assignment[i]]);

        Eigen::MatrixX3d b_trans = b_perm * op.transpose();

        Eigen::VectorXi full_perm(n);
        for (int i = 0; i < n; ++i) full_perm[i] = i;

        for (const auto& [label, idx1] : groups1) {
            const auto& idx2 = groups2.at(label);
            int k = static_cast<int>(idx1.size());
            Eigen::MatrixXd dist(k, k);
            for (int i = 0; i < k; ++i)
                for (int j = 0; j < k; ++j)
                    dist(i, j) = (mol1_s.coords().row(idx1[i]) - b_trans.row(idx2[j])).norm();
            auto lap = lap_eigen::solveLAP(dist, true);

            Eigen::MatrixX3d b_trans_old = b_trans;
            for (int i = 0; i < k; ++i)
                b_trans.row(idx2[i]) = b_trans_old.row(idx2[lap.row_assignment[i]]);

            for (int i = 0; i < k; ++i)
                full_perm[idx1[i]] = idx2[lap.row_assignment[i]];

            auto [rmsd, R] = kabsch_rmsd(mol1_s.coords(), b_trans);

            if (rmsd < best_rmsd) {
                best_rmsd = rmsd;
                best_perm = full_perm;
                Eigen::MatrixX3d c1 = mol1_s.coords().rowwise() - mol1_s.coords().colwise().mean();
                Eigen::MatrixX3d c2 = b_trans.rowwise() - b_trans.colwise().mean();
                best_rotated = (R * c2.transpose()).transpose();
                best_labels = mol1_s.atom_labels();
                (void)c1;
            }
        }
        ++op_idx;
    }

    // Floor: if unsorted baseline beats brute force, return it
    // (mirrors Python's min(FinalRMSD, InitRMSD_unsorted) in ArbAlign.py:618-621).
    if (init_rmsd < best_rmsd)
        return make_baseline_result();

    AlignResult result;
    result.m_rmsd           = best_rmsd;
    result.m_atom_order     = best_perm;
    result.m_mol1_principal = mol1_s;
    result.m_aligned_mol2   = Molecule(best_labels, best_rotated);
    return result;
}

} // namespace arbalign
