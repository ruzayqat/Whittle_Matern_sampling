#include "FractionalVO/gmsh_ellipse.h"

#include <deal.II/base/point.h>

#include <gmsh.h>

#include <set>

namespace ProblemEllipse
{

  using namespace dealii;

  template <int dim>
  void
  get_gmsh_grid(std::shared_ptr<EllipticProblemParameters<dim>> prm)
  {
    gmsh::initialize();
    gmsh::model::add("problem_ellipse");
    const double h1 = 0.1;
    const double h2 = 0.2;
    // const double h3 = 0.3;

    // box size
    const double box_size = prm->ellipse_parameters.domain_size;

    // nonlocal boundary size
    const double boundary_size = prm->ellipse_parameters.boundary_size;

    // ellipse center
    const double elliptic_center_x = prm->ellipse_parameters.center_x;
    const double elliptic_center_y = prm->ellipse_parameters.center_y;

    // ellipse major and minor size
    const double elliptic_major_radius = prm->ellipse_parameters.major_length;
    const double elliptic_minor_radius = prm->ellipse_parameters.minor_length;

    // ellipse rotation angle (between 0 and Pi/2)
    const double elliptic_rotation_angle = prm->ellipse_parameters.theta;

    // Add points to define the boundary condition
    gmsh::model::geo::addPoint(-boundary_size, -boundary_size, 0, h2, 1);
    gmsh::model::geo::addPoint(
      box_size + boundary_size, -boundary_size, 0, h2, 2);
    gmsh::model::geo::addPoint(
      box_size + boundary_size, box_size + boundary_size, 0, h2, 3);
    gmsh::model::geo::addPoint(
      -boundary_size, box_size + boundary_size, 0, h2, 4);

    gmsh::model::geo::addLine(1, 2, 1);
    gmsh::model::geo::addLine(2, 3, 2);
    gmsh::model::geo::addLine(3, 4, 3);
    gmsh::model::geo::addLine(4, 1, 4);


    gmsh::model::geo::addCurveLoop({1, 2, 3, 4}, 1);
    gmsh::model::geo::addPlaneSurface({1}, 1);

    // points for ellipse
    const unsigned int    n_ellipse_points = 32;
    const double          d_theta          = 2 * numbers::PI / n_ellipse_points;
    std::vector<Point<2>> ellipse_points(n_ellipse_points + 8);

    const double cos_alpha = cos(elliptic_rotation_angle);
    const double sin_alpha = sin(elliptic_rotation_angle);

    for (unsigned int i = 0; i < n_ellipse_points; ++i)
      {
        const double cos_theta = cos(d_theta * i);
        const double sin_theta = sin(d_theta * i);

        const double x = elliptic_center_x +
                         elliptic_major_radius * cos_theta * cos_alpha +
                         elliptic_minor_radius * sin_theta * sin_alpha;
        const double y = elliptic_center_y -
                         elliptic_major_radius * cos_theta * sin_alpha +
                         elliptic_minor_radius * sin_theta * cos_alpha;

        Point<2> elliptic_point(x, y);
        ellipse_points[i] = elliptic_point;
      }

    const double ellipse_inside_box_size = elliptic_minor_radius / 6.0;

    ellipse_points[n_ellipse_points] =
      Point<2>(elliptic_center_x - ellipse_inside_box_size,
               elliptic_center_y - ellipse_inside_box_size);
    ellipse_points[n_ellipse_points + 1] =
      Point<2>(elliptic_center_x + ellipse_inside_box_size,
               elliptic_center_y - ellipse_inside_box_size);
    ellipse_points[n_ellipse_points + 2] =
      Point<2>(elliptic_center_x + ellipse_inside_box_size,
               elliptic_center_y + ellipse_inside_box_size);
    ellipse_points[n_ellipse_points + 3] =
      Point<2>(elliptic_center_x - ellipse_inside_box_size,
               elliptic_center_y + ellipse_inside_box_size);

    ellipse_points[n_ellipse_points + 4] =
      Point<2>(elliptic_center_x - ellipse_inside_box_size * 3,
               elliptic_center_y - ellipse_inside_box_size * 3);
    ellipse_points[n_ellipse_points + 5] =
      Point<2>(elliptic_center_x + ellipse_inside_box_size * 3,
               elliptic_center_y - ellipse_inside_box_size * 3);
    ellipse_points[n_ellipse_points + 6] =
      Point<2>(elliptic_center_x + ellipse_inside_box_size * 3,
               elliptic_center_y + ellipse_inside_box_size * 3);
    ellipse_points[n_ellipse_points + 7] =
      Point<2>(elliptic_center_x - ellipse_inside_box_size * 3,
               elliptic_center_y + ellipse_inside_box_size * 3);

    // points for the interior boundary
    const unsigned int    n_boundary_points = 16;
    const double          b_size            = box_size / n_boundary_points;
    std::vector<Point<2>> bottom_boundary_points(n_boundary_points);
    std::vector<Point<2>> right_boundary_points(n_boundary_points);
    std::vector<Point<2>> top_boundary_points(n_boundary_points);
    std::vector<Point<2>> left_boundary_points(n_boundary_points);

    for (unsigned int i = 0; i < n_boundary_points; ++i)
      {
        Point<2> p_bottom(b_size * i, 0);
        Point<2> p_right(box_size, b_size * i);
        Point<2> p_top(box_size - b_size * i, box_size);
        Point<2> p_left(0, box_size - b_size * i);

        bottom_boundary_points[i] = p_bottom;
        right_boundary_points[i]  = p_right;
        top_boundary_points[i]    = p_top;
        left_boundary_points[i]   = p_left;
      }

    int count = 5;
    for (unsigned int i = 0; i < n_ellipse_points + 8; ++i)
      gmsh::model::geo::addPoint(
        ellipse_points[i][0], ellipse_points[i][1], 0, h1, count++);
    for (unsigned int i = 0; i < n_boundary_points; ++i)
      gmsh::model::geo::addPoint(bottom_boundary_points[i][0],
                                 bottom_boundary_points[i][1],
                                 0,
                                 h2,
                                 count++);
    for (unsigned int i = 0; i < n_boundary_points; ++i)
      gmsh::model::geo::addPoint(right_boundary_points[i][0],
                                 right_boundary_points[i][1],
                                 0,
                                 h2,
                                 count++);
    for (unsigned int i = 0; i < n_boundary_points; ++i)
      gmsh::model::geo::addPoint(
        top_boundary_points[i][0], top_boundary_points[i][1], 0, h2, count++);
    for (unsigned int i = 0; i < n_boundary_points; ++i)
      gmsh::model::geo::addPoint(
        left_boundary_points[i][0], left_boundary_points[i][1], 0, h2, count++);
    count--;
    std::vector<int> point_indices(count - 4);
    for (int i = 5; i <= count; ++i)
      point_indices[i - 5] = i;

    // call synchronization to make CAD kernel aware of everything
    gmsh::model::geo::synchronize();

    gmsh::model::mesh::embed(0, point_indices, 2, 1);

    gmsh::model::geo::synchronize();

    // Mesh settings
    gmsh::option::setNumber("Mesh.Algorithm", 5);
    // gmsh::option::setNumber("Mesh.RecombineAll", 1);
    // gmsh::option::setNumber("Mesh.RecombinationAlgorithm", 2);
    gmsh::option::setNumber("Mesh.SubdivisionAlgorithm", 2);
    gmsh::option::setNumber("Mesh.Smoothing", 6);
    gmsh::option::setNumber("Mesh.MeshSizeMin", 0.3);
    // gmsh::option::setNumber("Mesh.MeshSizeMax", 0.4);
    // gmsh::option::setNumber("Mesh.MeshSizeFactor", 2.0);

    // Meshing
    gmsh::model::mesh::generate(2);
    gmsh::write("embedded_ellipse.msh");
    gmsh::finalize();
  }

  void
  get_gmsh_disk(std::shared_ptr<TestParameters<2>> prm)
  {
    gmsh::initialize();
    gmsh::model::add("problem_disk");

    const double       radius = prm->triangulation_parameters.domain_size;
    const unsigned int n_refines =
      prm->triangulation_parameters.n_global_refinements;
    const unsigned int n_points_on_circle = 12 * n_refines;
    const double       theta = 2 * numbers::PI / n_points_on_circle;
    const double       h     = 0.01;
    const unsigned int rn =
      static_cast<unsigned int>(std::ceil(std::log2(radius)));
    std::vector<double> r_list(rn + 1);
    for (unsigned int k = 0; k < rn + 1; k++)
      r_list[k] = radius / pow(2, k);
    r_list.push_back(0);
    for (unsigned int i = 0; i < n_refines; ++i)
      {
        unsigned int current_size = r_list.size();
        for (unsigned int j = 0; j < current_size - 1; ++j)
          r_list.push_back((r_list[j] + r_list[j + 1]) / 2.);
        std::sort(r_list.begin(), r_list.end(), std::greater<double>());
      }


    std::vector<int> index_sets(n_points_on_circle);
    for (unsigned int k = 1; k <= n_points_on_circle; ++k)
      {
        gmsh::model::geo::addPoint(r_list[0] * cos((k - 1) * theta),
                                   r_list[0] * sin((k - 1) * theta),
                                   h,
                                   k);
        index_sets[k - 1] = k;
      }
    for (unsigned int k = 1; k <= n_points_on_circle - 1; ++k)
      gmsh::model::geo::addLine(k, k + 1, k);
    gmsh::model::geo::addLine(n_points_on_circle, 1, n_points_on_circle);

    gmsh::model::geo::addCurveLoop(index_sets, 1);
    gmsh::model::geo::addPlaneSurface({1}, 1);

    int count = n_points_on_circle + 1;

    for (unsigned int rk = 1; rk < r_list.size() - 1; ++rk)
      {
        for (unsigned int k = 1; k <= n_points_on_circle; ++k)
          gmsh::model::geo::addPoint(r_list[rk] * cos((k - 1) * theta),
                                     r_list[rk] * sin((k - 1) * theta),
                                     h,
                                     count++);
      }
    gmsh::model::geo::addPoint(0, 0, h, count);
    std::vector<int> index_sets_2(count - n_points_on_circle);
    for (int i = n_points_on_circle + 1; i <= count; ++i)
      index_sets_2[i - (n_points_on_circle + 1)] = i;

    gmsh::model::geo::synchronize();
    gmsh::model::mesh::embed(0, index_sets_2, 2, 1);
    gmsh::model::geo::synchronize();

    // Mesh settings
    gmsh::option::setNumber("Mesh.Algorithm", 5);
    // gmsh::option::setNumber("Mesh.RecombineAll", 1);
    // gmsh::option::setNumber("Mesh.RecombinationAlgorithm", 2);
    gmsh::option::setNumber("Mesh.SubdivisionAlgorithm", 2);
    gmsh::option::setNumber("Mesh.Smoothing", 6);
    gmsh::option::setNumber("Mesh.MeshSizeMin", 0.3);
    // gmsh::option::setNumber("Mesh.MeshSizeMax", 0.4);
    // gmsh::option::setNumber("Mesh.MeshSizeFactor", 2.0);

    // Meshing
    gmsh::model::mesh::generate(2);
    gmsh::write("geometric_disk.msh");
    gmsh::finalize();
  }

  void
  get_gmsh_flowery(std::shared_ptr<TestParameters<2>> prm)
  {
    gmsh::initialize();
    gmsh::model::add("problem_flowery");

    const double R  = 0.3;
    const double Cx = 0.5;
    const double Cy = 0.5;
    const double r  = 0.1;
    const double w  = 12;
    const double h  = 0.02;

    const double boundary_size = 1;
    gmsh::model::geo::addPoint(0, 0, 0, h, 1);
    gmsh::model::geo::addPoint(boundary_size, 0, 0, h, 2);
    gmsh::model::geo::addPoint(boundary_size, boundary_size, 0, h, 3);
    gmsh::model::geo::addPoint(0, boundary_size, 0, h, 4);

    gmsh::model::geo::addLine(1, 2, 1);
    gmsh::model::geo::addLine(2, 3, 2);
    gmsh::model::geo::addLine(3, 4, 3);
    gmsh::model::geo::addLine(4, 1, 4);

    gmsh::model::geo::addCurveLoop({1, 2, 3, 4}, 1);
    gmsh::model::geo::addPlaneSurface({1}, 1);
    // outer square loop; the plane surface will be created after adding the
    // flowery inner loop so that the hole is accounted for

    const double pi = numbers::PI;

    const unsigned int n_points_on_flowery = 128; // adjust as needed

    // flowery parameter-to-point function
    auto flowery_point = [&](double theta) -> std::pair<double, double> {
      const double x = Cx + (R + r * cos(w * pi * theta)) * cos(2 * pi * theta);
      const double y = Cy + (R + r * cos(w * pi * theta)) * sin(2 * pi * theta);
      return {x, y};
    };

    // first sample the curve densely to compute cumulative length
    const unsigned int  dense_samples = 200000; // sufficiently large
    std::vector<double> dense_theta(dense_samples + 1);
    std::vector<double> dense_arc(dense_samples + 1);
    dense_arc[0] = 0.0;
    for (unsigned int i = 0; i <= dense_samples; ++i)
      dense_theta[i] = 2.0 * pi * i / dense_samples;

    // compute length of each small segment
    for (unsigned int i = 1; i <= dense_samples; ++i)
      {
        auto [x1, y1] = flowery_point(dense_theta[i - 1]);
        auto [x2, y2] = flowery_point(dense_theta[i]);
        double dx     = x2 - x1;
        double dy     = y2 - y1;
        dense_arc[i]  = dense_arc[i - 1] + std::hypot(dx, dy);
      }
    double total_arc = dense_arc[dense_samples];

    // determine theta values at equal arc increments via lookup
    std::vector<double> theta_values(n_points_on_flowery);
    for (unsigned int k = 0; k < n_points_on_flowery; ++k)
      {
        double target = (k + 1) * total_arc / n_points_on_flowery;
        // binary search dense_arc
        int lo = 0, hi = dense_samples;
        while (hi - lo > 1)
          {
            int mid = (lo + hi) / 2;
            if (dense_arc[mid] < target)
              lo = mid;
            else
              hi = mid;
          }
        double t_lo = dense_theta[lo];
        double t_hi = dense_theta[hi];
        double a_lo = dense_arc[lo];
        double a_hi = dense_arc[hi];
        theta_values[k] =
          t_lo + (target - a_lo) / (a_hi - a_lo) * (t_hi - t_lo);
      }

    // create the equally-spaced points
    std::vector<std::pair<double, double>> flowery_pts;
    flowery_pts.reserve(n_points_on_flowery);
    for (unsigned int k = 0; k < n_points_on_flowery; ++k)
      {
        auto [x, y] = flowery_point(theta_values[k]);
        flowery_pts.emplace_back(x, y);
        gmsh::model::geo::addPoint(x, y, 0, h, k + 5);
      }

    // debug: compute distances between successive CAD points
    {
      double min_d = 1e18, max_d = 0;
      double sum_d = 0;
      for (unsigned int k = 0; k < n_points_on_flowery; ++k)
        {
          auto [x1, y1] = flowery_pts[k];
          auto [x2, y2] = flowery_pts[(k + 1) % n_points_on_flowery];
          double d      = std::hypot(x2 - x1, y2 - y1);
          min_d         = std::min(min_d, d);
          max_d         = std::max(max_d, d);
          sum_d += d;
        }
      double avg = sum_d / n_points_on_flowery;
      std::cout << "flowery spacing: min=" << min_d << " avg=" << avg
                << " max=" << max_d << "\n";
    }

    std::vector<int> point_indices(n_points_on_flowery);
    for (unsigned int k = 0; k < n_points_on_flowery; ++k)
      point_indices[k] = k + 5;

    // add explicit lines connecting the flowery points (closed loop)
    std::vector<int> flowery_line_tags;
    for (unsigned int k = 0; k < n_points_on_flowery; ++k)
      {
        int a  = point_indices[k];
        int b  = point_indices[(k + 1) % n_points_on_flowery];
        int lt = gmsh::model::geo::addLine(a, b);
        flowery_line_tags.push_back(lt);
      }

    // // create curve loop and surface with the flowery lines as an inner
    // boundary int flowery_curve_loop =
    // gmsh::model::geo::addCurveLoop(flowery_line_tags);
    // gmsh::model::geo::addPlaneSurface({1, flowery_curve_loop});

    // enforce exactly one mesh element per CAD segment by giving each
    // flowery line two transfinite points (start and end).  Because we
    // already placed CAD points at equal arc‐length positions, this results
    // in equal spacing along the complete curve.
    for (int lt : flowery_line_tags)
      gmsh::model::geo::mesh::setTransfiniteCurve(lt, 2);

    gmsh::model::geo::synchronize();

    gmsh::model::mesh::embed(0, point_indices, 2, 1);

    gmsh::model::geo::synchronize();

    // Mesh settings
    gmsh::option::setNumber("Mesh.Algorithm", 5);
    // gmsh::option::setNumber("Mesh.RecombineAll", 1);
    // gmsh::option::setNumber("Mesh.RecombinationAlgorithm", 2);
    gmsh::option::setNumber("Mesh.SubdivisionAlgorithm", 2);
    gmsh::option::setNumber("Mesh.Smoothing", 6);
    gmsh::option::setNumber("Mesh.MeshSizeMin", 0.02);
    gmsh::option::setNumber("Mesh.MeshSizeMax", 0.02);
    // gmsh::option::setNumber("Mesh.MeshSizeFactor", 2.0);

    // Meshing
    gmsh::model::mesh::generate(2);
    gmsh::write("embedded_flowery.msh");
    gmsh::finalize();
  }

  template void get_gmsh_grid<2>(std::shared_ptr<EllipticProblemParameters<2>>);
} // namespace ProblemEllipse