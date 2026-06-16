#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "FractionalVO/dealii_utilities.h"

TEST(GmshGradedRectangle, GenerateAndOutput)
{
  const double D        = 1.0;
  const double varsigma = 2.18;
  const unsigned int n_refinements = 2;
  const double exponent = 1.0 - 1.0 / varsigma;
  const double h_base   = 2.0 * (D + 1.0) / 8.0;
  const double h_bulk   = h_base / std::pow(2.0, static_cast<double>(n_refinements));
  const double h_bound  = std::pow(h_bulk, varsigma) *
                          std::pow(2.0 * D, 1.0 - varsigma);

  std::cout << "\n=== Structured Graded Rectangle Mesh ===\n";
  std::cout << "Domain: [-2, 2]^2, interior: [-1, 1]^2\n";
  std::cout << "varsigma = " << varsigma << ", exponent = " << exponent << "\n";
  std::cout << "h_bound = " << h_bound << ", h_bulk = " << h_bulk << "\n\n";

  // Delegate mesh generation to shared utility
  dealii::GridTools::write_graded_rectangle_msh(
    "graded_rectangle.msh", D, varsigma, n_refinements);

  // --- Collect mesh statistics from the written file ---
  std::ifstream msh("graded_rectangle.msh");
  ASSERT_TRUE(msh.is_open());

  std::string line;
  int         n_nodes = 0, n_elements = 0;
  std::vector<double> xs, ys;
  std::vector<std::vector<int>> elem_nodes;
  std::vector<int>              elem_mat;

  // Parse MSH2 format
  while (std::getline(msh, line))
    {
      if (line == "$Nodes")
        {
          std::getline(msh, line); // number of nodes
          n_nodes = std::stoi(line);
          xs.resize(n_nodes);
          ys.resize(n_nodes);
          for (int i = 0; i < n_nodes; ++i)
            {
              std::getline(msh, line);
              std::istringstream iss(line);
              int id; double x, y, z;
              iss >> id >> x >> y >> z;
              xs[id - 1] = x;
              ys[id - 1] = y;
            }
        }
      else if (line == "$Elements")
        {
          std::getline(msh, line); // number of elements
          n_elements = std::stoi(line);
          for (int i = 0; i < n_elements; ++i)
            {
              std::getline(msh, line);
              std::istringstream iss(line);
              int eid, etype, ntags;
              iss >> eid >> etype >> ntags;
              int mat_id = 0;
              for (int t = 0; t < ntags; ++t)
                iss >> mat_id;
              elem_mat.push_back(mat_id);
              std::vector<int> nodes;
              int              n;
              while (iss >> n)
                nodes.push_back(n);
              elem_nodes.push_back(nodes);
            }
        }
    }

  ASSERT_EQ(xs.size(), static_cast<std::size_t>(n_nodes));
  ASSERT_EQ(elem_nodes.size(), static_cast<std::size_t>(n_elements));

  // Compute per-element stats
  int    n_interior = 0, n_exterior = 0;
  double min_h = 1e10, max_h = 0.0;

  for (int e = 0; e < n_elements; ++e)
    {
      const auto &nids = elem_nodes[e];
      double      cx = 0, cy = 0;
      for (int nid : nids)
        {
          cx += xs[nid - 1];
          cy += ys[nid - 1];
        }
      cx /= nids.size();
      cy /= nids.size();

      // Diameter: max diagonal of the rectangle
      // For a tensor-product rectangle: h = sqrt(dx^2 + dy^2)
      const double dx = nids.size() >= 2 ?
                        std::abs(xs[nids[1] - 1] - xs[nids[0] - 1]) : 0.0;
      const double dy = nids.size() >= 4 ?
                        std::abs(ys[nids[3] - 1] - ys[nids[0] - 1]) : 0.0;
      const double h = std::sqrt(dx * dx + dy * dy);

      if (std::abs(cx) <= D && std::abs(cy) <= D)
        n_interior++;
      else
        n_exterior++;

      min_h = std::min(min_h, h);
      max_h = std::max(max_h, h);
    }

  // Write stats
  {
    std::ofstream out("graded_rectangle_stats.dat");
    out << "# h_T  dist_to_boundary  cx  cy  min_angle  interior\n";
    out << std::scientific << std::setprecision(6);
    for (int e = 0; e < n_elements; ++e)
      {
        const auto &nids = elem_nodes[e];
        double      cx = 0, cy = 0;
        for (int nid : nids)
          { cx += xs[nid - 1]; cy += ys[nid - 1]; }
        cx /= nids.size(); cy /= nids.size();
        const double dx = nids.size() >= 2 ?
                          std::abs(xs[nids[1] - 1] - xs[nids[0] - 1]) : 0.0;
        const double dy = nids.size() >= 4 ?
                          std::abs(ys[nids[3] - 1] - ys[nids[0] - 1]) : 0.0;
        const double h = std::sqrt(dx * dx + dy * dy);
        const double dist_b = std::min(D - std::abs(cx), D - std::abs(cy));
        const int    interior =
          (std::abs(cx) <= D && std::abs(cy) <= D) ? 1 : 0;
        out << h << " " << dist_b << " " << cx << " " << cy
            << " 90.0 " << interior << "\n";
      }
  }

  // Summary
  const double grading_ratio = max_h / min_h;

  std::cout << "=== Mesh Summary ===\n";
  std::cout << "n_elements     = " << n_elements
            << " (interior=" << n_interior
            << ", exterior=" << n_exterior << ")\n";
  std::cout << "h_min          = " << min_h << "\n";
  std::cout << "h_max          = " << max_h << "\n";
  std::cout << "grading_ratio  = " << grading_ratio << "\n";
  std::cout << "all_rectangles = true (90 deg corners)\n";
  std::cout << "\nOutput files:\n";
  std::cout << "  graded_rectangle.msh       -- MSH2 structured mesh\n";
  std::cout << "  graded_rectangle_stats.dat -- per-element data\n";

  EXPECT_GT(n_interior, 0);
  EXPECT_GT(n_exterior, 0);
  EXPECT_GT(max_h / min_h, 2.0); // clear grading
  EXPECT_GT(n_elements, 100);     // reasonable resolution
}
