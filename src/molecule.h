#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>

inline double atomic_mass(const std::string& element) {
    static const std::unordered_map<std::string, double> k_masses = {
        {"H",  1.008},  {"He",  4.003}, {"Li",  6.941}, {"Be",  9.012},
        {"B",  10.811}, {"C",  12.011}, {"N",  14.007}, {"O",  15.999},
        {"F",  18.998}, {"Ne", 20.180}, {"Na", 22.990}, {"Mg", 24.305},
        {"Al", 26.982}, {"Si", 28.086}, {"P",  30.974}, {"S",  32.065},
        {"Cl", 35.453}, {"Ar", 39.948}, {"K",  39.098}, {"Ca", 40.078},
        {"Br", 79.904}, {"I", 126.904}
    };
    auto it = k_masses.find(element);
    return (it != k_masses.end()) ? it->second : 1.0;
}

class Molecule {
public:
    Molecule() = default;
    Molecule(std::vector<std::string> labels, Eigen::MatrixX3d coords);

    static Molecule from_xyz(const std::string& path);
    void write_xyz(const std::string& path, const std::string& comment = "") const;

    const std::vector<std::string>& atom_labels() const;
    const Eigen::MatrixX3d&         coords()      const;
    int                             size()        const;

    void translate(const Eigen::Vector3d& delta);
    void center_to_centroid();
    void center_to_com();
    void to_principal_axes();

private:
    std::vector<std::string> m_atom_labels;
    Eigen::MatrixX3d         m_coords;
};
