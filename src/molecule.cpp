#include "molecule.h"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

Molecule::Molecule(std::vector<std::string> labels, Eigen::MatrixX3d coords) {
    if (static_cast<int>(labels.size()) != coords.rows())
        throw std::invalid_argument("labels.size() != coords.rows()");
    m_atom_labels = std::move(labels);
    m_coords      = std::move(coords);
}

Molecule Molecule::from_xyz(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open: " + path);

    std::string line;
    std::getline(file, line);
    int n = std::stoi(line);
    std::getline(file, line);  // comment

    std::vector<std::string> labels(n);
    Eigen::MatrixX3d coords(n, 3);

    for (int i = 0; i < n; ++i) {
        std::getline(file, line);
        std::istringstream ss(line);
        double x, y, z;
        ss >> labels[i] >> x >> y >> z;
        coords(i, 0) = x;
        coords(i, 1) = y;
        coords(i, 2) = z;
    }
    return Molecule(std::move(labels), std::move(coords));
}

void Molecule::write_xyz(const std::string& path, const std::string& comment) const {
    std::ofstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot write: " + path);

    file << m_atom_labels.size() << "\n" << comment << "\n";
    file << std::fixed;
    for (int i = 0; i < static_cast<int>(m_atom_labels.size()); ++i) {
        file << m_atom_labels[i]
             << "  " << m_coords(i, 0)
             << "  " << m_coords(i, 1)
             << "  " << m_coords(i, 2) << "\n";
    }
}

const std::vector<std::string>& Molecule::atom_labels() const { return m_atom_labels; }
const Eigen::MatrixX3d& Molecule::coords() const { return m_coords; }
int Molecule::size() const { return static_cast<int>(m_atom_labels.size()); }

void Molecule::translate(const Eigen::Vector3d& delta) {
    m_coords.rowwise() += delta.transpose();
}

void Molecule::center_to_centroid() {
    m_coords.rowwise() -= m_coords.colwise().mean();
}

void Molecule::center_to_com() {
    double total_mass = 0.0;
    Eigen::Vector3d com = Eigen::Vector3d::Zero();
    for (int i = 0; i < size(); ++i) {
        double m = atomic_mass(m_atom_labels[i]);
        com += m * m_coords.row(i).transpose();
        total_mass += m;
    }
    com /= total_mass;
    translate(-com);
}

void Molecule::to_principal_axes() {
    center_to_com();

    Eigen::Matrix3d I = Eigen::Matrix3d::Zero();
    for (int i = 0; i < size(); ++i) {
        double m = atomic_mass(m_atom_labels[i]);
        double x = m_coords(i, 0), y = m_coords(i, 1), z = m_coords(i, 2);
        I(0, 0) += m * (y*y + z*z);
        I(1, 1) += m * (x*x + z*z);
        I(2, 2) += m * (x*x + y*y);
        I(0, 1) -= m * x * y;
        I(0, 2) -= m * x * z;
        I(1, 2) -= m * y * z;
    }
    I(1, 0) = I(0, 1);
    I(2, 0) = I(0, 2);
    I(2, 1) = I(1, 2);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(I);
    m_coords *= solver.eigenvectors();
}
