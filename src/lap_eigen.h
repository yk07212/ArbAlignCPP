#pragma once
#include <vector>
#include <iostream>
#include <Eigen/Dense>
#include "lap.h"


namespace lap_eigen {
    struct LAPResult {
    double cost;
    Eigen::VectorXi row_assignment;  // row_assignment[i] = column assigned to row i
    Eigen::VectorXi col_assignment;  // col_assignment[j] = row assigned to column j  
    Eigen::Matrix<double, Eigen::Dynamic, 1> u;  // dual variables (rows)
    Eigen::Matrix<double, Eigen::Dynamic, 1> v;  // dual variables (cols)
    };

    LAPResult solveLAP (const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& costMatrix,
                         bool useAvx2 = true) {
        if (costMatrix.rows() != costMatrix.cols())
        {
            std::cerr << "Matrix needs to be square.";
            std::exit(EXIT_FAILURE);
        }
        const int MatrixDim = static_cast<int>(costMatrix.rows());
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> costRowMajor = costMatrix;

        std::vector<int> rowsol(MatrixDim);
        std::vector<int> colsol(MatrixDim);
        std::vector<double> u(MatrixDim);
        std::vector<double> v(MatrixDim);
        
        double finalCost;
        if (useAvx2) {
            finalCost = lap<true>(MatrixDim, costRowMajor.data(), rowsol.data(), colsol.data(), u.data(), v.data());
         }

        LAPResult result;
        result.cost =finalCost;
        result.row_assignment = Eigen::Map<Eigen::VectorXi>(rowsol.data(), MatrixDim);
        result.col_assignment = Eigen::Map<Eigen::VectorXi>(colsol.data(), MatrixDim);
        result.u = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>>(u.data(), MatrixDim);
        result.v = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 1>>(v.data(), MatrixDim);
        return result;
    }
}
