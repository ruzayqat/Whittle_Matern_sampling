#include "FractionalVO/dealii_utilities.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

#include <deal.II/lac/trilinos_vector.h>

#include <fstream>
#include <gmsh.h>
#include <iomanip>

#include <Eigen/Dense>


namespace dealii
{
  namespace GridTools
  {
    template <int dim>
    unsigned int
    get_local_index(
      const typename Triangulation<dim>::active_cell_iterator &cell,
      const unsigned int                                       vertex_index)
    {
      unsigned int local_index = numbers::invalid_unsigned_int;
      for (unsigned int i : cell->vertex_indices())
        if (vertex_index == cell->vertex_index(i))
          local_index = i;
      return local_index;
    }


    template <int dim>
    std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices(const DoFHandler<dim> &dh)
    {
      std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
                         vertex_to_cell_map(dh.n_dofs());
      const unsigned int n_dofs_per_cell = dh.get_fe().dofs_per_cell;
      std::vector<types::global_dof_index> local_indices(n_dofs_per_cell);

      for (const auto &cell : dh.active_cell_iterators())
        {
          cell->get_dof_indices(local_indices);
          for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
            vertex_to_cell_map[local_indices[i]].insert(cell);
        }
      std::vector<std::set<unsigned int>> patch_index(dh.n_dofs());
      for (unsigned int i = 0; i < dh.n_dofs(); ++i)
        {
          auto patch_cell_iterators = vertex_to_cell_map[i];
          for (const auto cell : patch_cell_iterators)
            {
              cell->get_dof_indices(local_indices);
              for (unsigned int v : cell->vertex_indices())
                patch_index[i].insert(local_indices[v]);
            }
        }

      std::vector<std::set<types::global_dof_index>> patch_2_dof_index(
        dh.n_dofs());
      for (unsigned int i = 0; i < dh.n_dofs(); ++i)
        {
          auto patch_indices = patch_index[i];
          for (const auto patch_ind : patch_indices)
            {
              auto patch_patch_indices = patch_index[patch_ind];
              patch_2_dof_index[i].insert(patch_patch_indices.begin(),
                                          patch_patch_indices.end());
            }
        }
      return patch_2_dof_index;
    }

    template <int dim>
    std::vector<std::vector<types::global_dof_index>>
    get_level_two_patch_dof_indices(const DoFHandler<dim> &dh,
                                    const IndexSet &locally_relevant_dofs)
    {
      IndexSet           locally_owned_dofs = dh.locally_owned_dofs();
      const unsigned int n_relevant_dofs = locally_relevant_dofs.n_elements();
      // const unsigned int n_owned_dofs    = locally_owned_dofs.n_elements();

      std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
                                           level_one_patch(n_relevant_dofs);
      std::vector<types::global_dof_index> local_indices;

      for (const auto &cell : dh.active_cell_iterators())
        if (cell->is_locally_owned() || cell->is_ghost())
          {
            const unsigned int n_dofs_per_cell = dh.get_fe().dofs_per_cell;
            local_indices.resize(n_dofs_per_cell);
            cell->get_dof_indices(local_indices);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              level_one_patch[locally_relevant_dofs.index_within_set(
                                local_indices[i])]
                .insert(cell);
          }
      std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
        level_two_patch(n_relevant_dofs);
      for (unsigned int i = 0; i < n_relevant_dofs; ++i)
        {
          auto patch_cell_iterators = level_one_patch[i];
          for (const auto cell : patch_cell_iterators)
            {
              const unsigned int n_dofs_per_cell = dh.get_fe().dofs_per_cell;
              local_indices.resize(n_dofs_per_cell);
              cell->get_dof_indices(local_indices);
              for (unsigned int v = 0; v < n_dofs_per_cell; ++v)
                {
                  const unsigned int relevant_ind =
                    locally_relevant_dofs.index_within_set(local_indices[v]);
                  if (relevant_ind < n_relevant_dofs)
                    {
                      auto patch_patch = level_one_patch[relevant_ind];
                      level_two_patch[i].insert(patch_patch.begin(),
                                                patch_patch.end());
                    }
                }
            }
        }

      std::vector<std::vector<types::global_dof_index>> level_two_indices(
        n_relevant_dofs);
      for (unsigned int i = 0; i < n_relevant_dofs; ++i)
        {
          std::vector<typename DoFHandler<dim, dim>::active_cell_iterator>
            patch_vector(level_two_patch[i].begin(), level_two_patch[i].end());
          level_two_indices[i] =
            DoFTools::get_dofs_on_patch<dim, dim>(patch_vector);
        }

      return level_two_indices;
    }



    template <int dim>
    std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices(
      const DoFHandler<dim> &dh,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
        &vertex_to_cell_map)
    {
      const unsigned int n_dofs_per_cell = dh.get_fe().dofs_per_cell;
      std::vector<types::global_dof_index> local_indices(n_dofs_per_cell);

      std::vector<std::set<unsigned int>> patch_index(dh.n_dofs());
      for (unsigned int i = 0; i < dh.n_dofs(); ++i)
        {
          auto patch_cell_iterators = vertex_to_cell_map[i];
          for (const auto cell : patch_cell_iterators)
            {
              cell->get_dof_indices(local_indices);
              for (unsigned int v : cell->vertex_indices())
                patch_index[i].insert(local_indices[v]);
            }
        }

      std::vector<std::set<types::global_dof_index>> patch_2_dof_index(
        dh.n_dofs());
      for (unsigned int i = 0; i < dh.n_dofs(); ++i)
        {
          auto patch_indices = patch_index[i];
          for (const auto patch_ind : patch_indices)
            {
              auto patch_patch_indices = patch_index[patch_ind];
              patch_2_dof_index[i].insert(patch_patch_indices.begin(),
                                          patch_patch_indices.end());
            }
        }
      return patch_2_dof_index;
    }


    template <int dim>
    void
    get_level_one_patch(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
        &vertex_to_cell_map,
      std::set<typename DoFHandler<dim>::active_cell_iterator>
        &level_one_patch_iterators)
    {
      const unsigned int                   n_dofs_per_cell = dim + 1;
      std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
      cell->get_dof_indices(dof_indices);

      for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
        {
          level_one_patch_iterators.insert(
            vertex_to_cell_map[dof_indices[i]].begin(),
            vertex_to_cell_map[dof_indices[i]].end());
        }
    }


    template <int dim>
    std::set<typename DoFHandler<dim>::active_cell_iterator>
    get_level_three_patch(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
                                                           &vertex_to_cell_map,
      const std::vector<std::set<types::global_dof_index>> &patch_2_dof_index)
    {
      std::set<typename DoFHandler<dim>::active_cell_iterator>
        level_three_patch_iterators;

      const unsigned int n_dofs_per_cell =
        cell->get_dof_handler().get_fe().dofs_per_cell;
      std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
      cell->get_dof_indices(dof_indices);

      for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
        {
          for (auto patch_index : patch_2_dof_index[dof_indices[i]])
            {
              level_three_patch_iterators.insert(
                vertex_to_cell_map[patch_index].begin(),
                vertex_to_cell_map[patch_index].end());
            }
        }
      return level_three_patch_iterators;
    }


    template <int dim>
    std::array<Point<dim>, dim + 1>
    get_cell_vertices(
      const typename Triangulation<dim>::active_cell_iterator &cell)
    {
      std::array<Point<dim>, dim + 1> points;
      for (unsigned int i = 0; i < dim + 1; ++i)
        {
          points[i] = cell->vertex(i);
        }
      return points;
    }

    template <int dim>
    bool
    is_two_cells_attached(
      const typename Triangulation<dim>::active_cell_iterator &cell_1,
      const typename Triangulation<dim>::active_cell_iterator &cell_2)
    {
      for (const auto i : cell_1->vertex_indices())
        for (const auto j : cell_2->vertex_indices())
          if (cell_1->vertex_index(i) == cell_2->vertex_index(j))
            return true;
      return false;
    }

    template <int dim>
    std::vector<std::tuple<types::global_dof_index, unsigned int, unsigned int>>
    get_shared_vertices(
      const typename DoFHandler<dim>::active_cell_iterator &cell_1,
      const typename DoFHandler<dim>::active_cell_iterator &cell_2)
    {
      std::vector<types::global_dof_index> local_dofs_1(
        cell_1->vertex_indices().size());
      std::vector<types::global_dof_index> local_dofs_2(
        cell_2->vertex_indices().size());

      cell_1->get_dof_indices(local_dofs_1);
      cell_2->get_dof_indices(local_dofs_2);

      std::vector<
        std::tuple<types::global_dof_index, unsigned int, unsigned int>>
        shared_vertices;
      for (const auto v1 : cell_1->vertex_indices())
        {
          for (const auto v2 : cell_2->vertex_indices())
            {
              if (local_dofs_1[v1] == local_dofs_2[v2])
                shared_vertices.push_back(
                  std::make_tuple(local_dofs_1[v1], v1, v2));
            }
        }
      return shared_vertices;
    }

    template <int dim>
    std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
    get_vertex_to_cell_dof_map(const dealii::DoFHandler<dim> &dh)
    {
      unsigned int dofs_per_cell = dh.get_fe().dofs_per_cell;
      std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
                                           vertex_to_cell_map(dh.n_dofs());
      std::vector<types::global_dof_index> local_indices(dofs_per_cell);
      for (const auto &cell : dh.active_cell_iterators())
        {
          cell->get_dof_indices(local_indices);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            vertex_to_cell_map[local_indices[i]].insert(cell);
        }
      return vertex_to_cell_map;
    }



    /*
    serial_grid_generator(Triangulation<dim> &tria_serial,

    /* Generate graded_square.msh using Gmsh. Called before make_grid(), rank 0 only.
     *
     * The mesh realizes the paper's varsigma-graded family
     * (main_paper2_BJ_style.tex, eq:beta_graded):
     *     h_T  ~  h * (dist(T, dD) / diam(D))^(1 - 1/varsigma),
     * so that bulk elements have size h and elements touching the interior
     * boundary dD have size h^varsigma.  The bulk size h for the requested
     * refinement level is h = h_base / 2^n_refinements, with h_base = 2R/8.
     *
     * Crucially the grading is generated DIRECTLY at the target resolution for
     * the level (NO subsequent global refinement): global bisection would
     * freeze the boundary/bulk ratio and never sharpen the grading as h -> 0,
     * which is why each level is meshed independently here. */
    void
    generate_gmsh_graded_square(const double       domain_size,
                                const double       varsigma,
                                const unsigned int n_refinements)
    {
      const double D      = domain_size;
      const double R      = D + 1.0;
      const double h_base = 2.0 * R / 8.0;
      // Per-level bulk size: halves with each refinement level so that a
      // self-convergence rate can be read off consecutive levels.
      const double h_bulk = h_base / std::pow(2.0, static_cast<double>(n_refinements));
      // Boundary element size from the paper's grading law: h_bound ~ h^varsigma.
      const double h_bound  = std::pow(h_bulk, varsigma) *
                              std::pow(2.0 * D, 1.0 - varsigma);
      const double exponent = 1.0 - 1.0 / varsigma;

      gmsh::initialize();
      gmsh::model::add("graded_square");

      gmsh::model::geo::addPoint(-R, -R, 0, h_bulk, 1);
      gmsh::model::geo::addPoint( R, -R, 0, h_bulk, 2);
      gmsh::model::geo::addPoint( R,  R, 0, h_bulk, 3);
      gmsh::model::geo::addPoint(-R,  R, 0, h_bulk, 4);

      gmsh::model::geo::addLine(1, 2, 1);
      gmsh::model::geo::addLine(2, 3, 2);
      gmsh::model::geo::addLine(3, 4, 3);
      gmsh::model::geo::addLine(4, 1, 4);

      gmsh::model::geo::addCurveLoop({1, 2, 3, 4}, 1);
      gmsh::model::geo::addPlaneSurface({1}, 1);
      gmsh::model::geo::synchronize();

      // Two-field approach: interior graded, exterior at h_bulk
      // Field 1: interior grading + huge penalty in exterior
      // Field 2: constant h_bulk everywhere
      // Background = Min(Field[1], Field[2])
      //   → interior: Min(graded, h_bulk) = graded  (since graded <= h_bulk)
      //   → exterior: Min(~1e6,  h_bulk) = h_bulk

      // Field 1: interior grading formula
      gmsh::model::mesh::field::add("MathEval", 1);
      const std::string grad_expr =
        std::to_string(h_bound) + " + (" +
        std::to_string(h_bulk) + " - " + std::to_string(h_bound) + ") * " +
        "(Max(0, Min(" + std::to_string(D) + " - Abs(x), " +
        std::to_string(D) + " - Abs(y))) / " + std::to_string(D) + ")^(" +
        std::to_string(exponent) + ")";
      const std::string penalty =
        " + 1000000*Max(0, Abs(x) - " + std::to_string(D) + ")" +
        " + 1000000*Max(0, Abs(y) - " + std::to_string(D) + ")";
      gmsh::model::mesh::field::setString(1, "F", grad_expr + penalty);

      // Field 2: constant h_bulk everywhere
      gmsh::model::mesh::field::add("MathEval", 2);
      gmsh::model::mesh::field::setString(2, "F", std::to_string(h_bulk));

      // Field 3: Min(Field[1], Field[2]) as background
      gmsh::model::mesh::field::add("Min", 3);
      gmsh::model::mesh::field::setNumbers(3, "FieldsList", {1, 2});
      gmsh::model::mesh::field::setAsBackgroundMesh(3);

      gmsh::option::setNumber("Mesh.Algorithm", 6);
      gmsh::option::setNumber("Mesh.MeshSizeMin", h_bound);
      gmsh::option::setNumber("Mesh.MeshSizeMax", h_bulk);
      gmsh::option::setNumber("Mesh.MeshSizeExtendFromBoundary", 0);
      gmsh::option::setNumber("Mesh.MeshSizeFromPoints", 0);
      gmsh::option::setNumber("Mesh.MeshSizeFromCurvature", 0);
      gmsh::option::setNumber("Mesh.Optimize", 1);
      gmsh::option::setNumber("Mesh.OptimizeNetgen", 1);

      gmsh::model::geo::synchronize();
      gmsh::model::mesh::generate(2);
      gmsh::write("graded_square.msh");
      gmsh::finalize();
    }

    /* Generate graded_disk.msh using Gmsh. Called before make_grid(), rank 0 only.
     *
     * Geometry: an outer square [-R,R]^2 (R = domain_size + 1) that contains a
     * disk of radius R2 = domain_size as the interior computational domain cD.
     * The disk is NOT an explicit gmsh curve; cells are classified into cD
     * (material 0) vs. the surrounding truncation buffer (material 1) by their
     * centre radius in serial_grid_generator, exactly as the square test
     * classifies by |x|,|y|.
     *
     * The boundary singularity of A^{-1} lives on the OUTER circle r = R2, so
     * the mesh is varsigma-graded toward r = R2 following the paper's law
     * (main_paper2.tex, eq:beta_graded):
     *     h_T ~ h * (dist(T, dD) / diam(D))^(1 - 1/varsigma),
     * with bulk size h = h_base / 2^n_refinements (h_base = 2R/8) and boundary
     * size h_bound ~ h^varsigma.  dist to dD here is |R2 - r| measured from the
     * disk interior.  Generated directly at the target resolution (no global
     * refinement), as for the graded square. */
    void
    generate_gmsh_graded_disk_in_square(const double       domain_size,
                                        const double       varsigma,
                                        const unsigned int n_refinements)
    {
      // GRADED_DISK_MESH_DIR: use a pre-generated mesh for this level instead of Gmsh,
      // <dir>/level_<n>.msh (e.g. the nested bisection hierarchy written by
      // resources/gmsh/nested_graded_disk.py).
      if (const char *mesh_dir = std::getenv("GRADED_DISK_MESH_DIR"))
        {
          const std::string src = std::string(mesh_dir) + "/level_" +
                                  std::to_string(n_refinements) + ".msh";
          std::ifstream in(src, std::ios::binary);
          AssertThrow(in, ExcMessage("cannot open pre-generated mesh " + src));
          std::ofstream out("graded_disk.msh", std::ios::binary);
          out << in.rdbuf();
          return;
        }
      const double R2     = domain_size; // outer disk radius = diam(D)/2
      const double R      = R2 + 1.0;    // square half-width (truncation buffer)
      // GRADED_DISK_H_FACTOR (default 1) scales every mesh size by a constant, which
      // regenerates the meshes differently without changing the refinement ratios.
      const char  *env_factor = std::getenv("GRADED_DISK_H_FACTOR");
      const double h_base     = (env_factor ? std::atof(env_factor) : 1.0) * 2.0 * R / 8.0;
      // GRADED_DISK_LEVEL_SCALE (default 1): bulk size h_base / 2^(scale * level);
      // scale = 0.5 refines by sqrt(2) per level (used when varsigma > 2 makes the
      // DoF count grow faster than h^-2).
      const char  *env_scale   = std::getenv("GRADED_DISK_LEVEL_SCALE");
      const double level_scale = env_scale ? std::atof(env_scale) : 1.0;
      const double h_bulk =
        h_base / std::pow(2.0, level_scale * static_cast<double>(n_refinements));
      // Boundary element size from the paper's grading law: h_bound ~ h^varsigma.
      const double h_bound = std::pow(h_bulk, varsigma) *
                             std::pow(2.0 * R2, 1.0 - varsigma);
      const double exponent = 1.0 - 1.0 / varsigma;

      gmsh::initialize();
      gmsh::model::add("graded_disk");
      // Geometry (OpenCASCADE): the square [-R,R]^2 fragmented by
      //   - the circle r = R2 (boundary of cD), so that every level resolves the
      //     same boundary up to O(h^2) and cells are never cut by it;
      //   - the circle r = R2/2 and the line x = 0, which are the smoothness
      //     interfaces of the two-circle tests, so no cell straddles a jump in s.
      // Mesh size: graded toward r = R2 from BOTH sides with the paper's law
      //   h_T ~ h_bound + (h_bulk - h_bound) * (|r - R2| / R2)^(1 - 1/varsigma).
      {
        const int sq  = gmsh::model::occ::addRectangle(-R, -R, 0.0, 2.0 * R, 2.0 * R);
        const int d1  = gmsh::model::occ::addDisk(0.0, 0.0, 0.0, R2, R2);
        const int d2  = gmsh::model::occ::addDisk(0.0, 0.0, 0.0, 0.5 * R2, 0.5 * R2);
        const int p1  = gmsh::model::occ::addPoint(0.0, -R, 0.0);
        const int p2  = gmsh::model::occ::addPoint(0.0, R, 0.0);
        const int ln  = gmsh::model::occ::addLine(p1, p2);
        std::vector<std::pair<int, int>>              out;
        std::vector<std::vector<std::pair<int, int>>> out_map;
        gmsh::model::occ::fragment({{2, sq}}, {{2, d1}, {2, d2}, {1, ln}}, out, out_map);
        gmsh::model::occ::synchronize();
        std::vector<std::pair<int, int>> surfaces;
        gmsh::model::getEntities(surfaces, 2);
        std::vector<int> surface_tags;
        for (const auto &st : surfaces)
          surface_tags.push_back(st.second);
        // a physical group of all surfaces: only triangles are written
        gmsh::model::addPhysicalGroup(2, surface_tags, 1);
      }
      const std::string rr = "Sqrt(x*x + y*y)";
      const std::string dist_norm =
        "Min(1, Abs(" + rr + " - " + std::to_string(R2) + ") / " + std::to_string(R2) + ")";
      gmsh::model::mesh::field::add("MathEval", 1);
      gmsh::model::mesh::field::setString(
        1, "F",
        std::to_string(h_bound) + " + (" + std::to_string(h_bulk) + " - " +
          std::to_string(h_bound) + ") * " + dist_norm + "^(" + std::to_string(exponent) + ")");
      gmsh::model::mesh::field::setAsBackgroundMesh(1);
      gmsh::option::setNumber("Mesh.Algorithm", 6);
      gmsh::option::setNumber("Mesh.MeshSizeMin", h_bound);
      gmsh::option::setNumber("Mesh.MeshSizeMax", h_bulk);
      gmsh::option::setNumber("Mesh.MeshSizeExtendFromBoundary", 0);
      gmsh::option::setNumber("Mesh.MeshSizeFromPoints", 0);
      gmsh::option::setNumber("Mesh.MeshSizeFromCurvature", 0);
      gmsh::option::setNumber("Mesh.Optimize", 1);
      gmsh::model::mesh::generate(2);
      gmsh::write("graded_disk.msh");
      gmsh::finalize();
    }

    void
    write_graded_rectangle_msh(const std::string &filename,
                               const double       domain_size,
                               const double       varsigma,
                               const unsigned int n_refinements)
    {
      const double D        = domain_size;
      const double R        = D + 1.0;
      const double exponent = 1.0 - 1.0 / varsigma;
      // Per-level bulk size: halves with each refinement level (mirrors
      // generate_gmsh_graded_square) so a self-convergence rate can be read
      // off consecutive levels. The structured tensor-product node placement
      // below realizes the grading exactly, with no Delaunay degeneracy, so
      // even strong varsigma stays well-formed. Generated directly at the
      // target resolution; the graded_rectangle branch of
      // serial_grid_generator does NOT apply global refinement (that would
      // freeze the boundary/bulk ratio and break the varsigma-graded family).
      const double h_base = 2.0 * R / 8.0;
      const double h_bulk =
        h_base / std::pow(2.0, static_cast<double>(n_refinements));
      // Boundary element size from the paper's grading law: h_bound ~ h^varsigma.
      const double h_bound =
        std::pow(h_bulk, varsigma) * std::pow(2.0 * D, 1.0 - varsigma);

      // Mesh size function: paper's power-law grading
      auto h_x = [&](double x) -> double {
        const double ax = std::abs(x);
        if (ax >= D)
          return h_bulk;
        return h_bound +
               (h_bulk - h_bound) * std::pow((D - ax) / D, exponent);
      };

      // Integrate 1/h on fine grid
      const int    n_fine = 20000;
      std::vector<double> x_fine(n_fine + 1), N_fine(n_fine + 1);
      x_fine[0] = -R;
      N_fine[0] = 0.0;
      const double dx_fine = 2.0 * R / n_fine;
      for (int i = 1; i <= n_fine; ++i)
        {
          x_fine[i] = -R + i * dx_fine;
          const double x_mid = (x_fine[i - 1] + x_fine[i]) / 2.0;
          N_fine[i] = N_fine[i - 1] + dx_fine / h_x(x_mid);
        }
      const double N_total = N_fine[n_fine];

      const int n_nodes_1d = static_cast<int>(std::ceil(N_total)) + 1;

      // Invert N(x) → x by interpolation
      auto x_at_N = [&](double N_target) -> double {
        auto it =
          std::lower_bound(N_fine.begin(), N_fine.end(), N_target);
        if (it == N_fine.begin())
          return x_fine[0];
        if (it == N_fine.end())
          return x_fine[n_fine];
        const int i = static_cast<int>(it - N_fine.begin());
        const double t =
          (N_target - N_fine[i - 1]) / (N_fine[i] - N_fine[i - 1]);
        return x_fine[i - 1] + t * (x_fine[i] - x_fine[i - 1]);
      };

      std::vector<double> nodes_1d(n_nodes_1d);
      for (int i = 0; i < n_nodes_1d; ++i)
        nodes_1d[i] = x_at_N(i * N_total / (n_nodes_1d - 1));

      // Write MSH2 file
      std::ofstream msh(filename);
      msh << std::scientific << std::setprecision(10);

      msh << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n";

      // Nodes (tensor product)
      const int n_total_nodes = n_nodes_1d * n_nodes_1d;
      msh << "$Nodes\n" << n_total_nodes << "\n";
      int node_id = 0;
      for (int j = 0; j < n_nodes_1d; ++j)
        for (int i = 0; i < n_nodes_1d; ++i)
          {
            ++node_id;
            msh << node_id << " " << nodes_1d[i] << " " << nodes_1d[j]
                << " 0.0\n";
          }
      msh << "$EndNodes\n";

      // Elements (quads with material tags)
      const int n_elem_x   = n_nodes_1d - 1;
      const int n_elem_y   = n_nodes_1d - 1;
      const int n_elements = n_elem_x * n_elem_y;
      msh << "$Elements\n" << n_elements << "\n";

      auto node_idx = [n_nodes_1d](int ix, int iy) {
        return iy * n_nodes_1d + ix + 1;
      };

      int elem_id = 0;
      for (int j = 0; j < n_elem_y; ++j)
        for (int i = 0; i < n_elem_x; ++i)
          {
            ++elem_id;
            const double cx =
              (nodes_1d[i] + nodes_1d[i + 1]) / 2.0;
            const double cy =
              (nodes_1d[j] + nodes_1d[j + 1]) / 2.0;
            const int mat_id =
              (std::abs(cx) <= D && std::abs(cy) <= D) ? 0 : 1;
            msh << elem_id << " 3 2 " << mat_id << " " << (mat_id + 1)
                << " " << node_idx(i, j) << " "
                << node_idx(i + 1, j) << " "
                << node_idx(i + 1, j + 1) << " "
                << node_idx(i, j + 1) << "\n";
          }
      msh << "$EndElements\n";
    }

    template <int dim>
    void
    serial_grid_generator(Triangulation<dim> &tria_serial,
                          const std::shared_ptr<TestParameters<dim>> prm)
    {
      Triangulation<dim> tria_quad;
      const double domain_size = prm->triangulation_parameters.domain_size;

      if (prm->triangulation_parameters.domain_type == "cube")
        {
          GridGenerator::hyper_cube(tria_quad,
                                    -domain_size - 1,
                                    domain_size + 1,
                                    false);
          tria_quad.refine_global(3);
          convert_quad_to_simplex(tria_quad, tria_serial);
          for (const auto &cell : tria_serial.active_cell_iterators())
            if (std::abs(cell->center()[0]) > domain_size ||
                std::abs(cell->center()[1]) > domain_size)
              cell->recursively_set_material_id(1);
          tria_serial.refine_global(
            prm->triangulation_parameters.n_global_refinements);
        }
      else if (prm->triangulation_parameters.domain_type == "concentric")
        {
          const double r_inner =
            prm->triangulation_parameters.concentric_inner_radius;
          const double r_outer =
            prm->triangulation_parameters.concentric_outer_radius;
          const double r_buffer =
            prm->triangulation_parameters.concentric_buffer_radius;

          AssertThrow(
            0.0 < r_inner && r_inner < r_outer && r_outer < r_buffer,
            ExcMessage(
              "Concentric radii must satisfy 0 < inner < outer < buffer."));

          GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), r_buffer);
          tria_quad.refine_global(
            prm->triangulation_parameters.n_global_refinements);

          for (const auto &cell : tria_quad.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
            }
          convert_quad_to_simplex(tria_quad, tria_serial);

          for (auto &cell : tria_serial.cell_iterators())
            {
              const double r = cell->center().norm();
              if (r < r_inner)
                {
                  cell->set_user_index(1);  // inner disk
                  cell->set_material_id(0); // computational
                }
              else if (r < r_outer)
                {
                  cell->set_user_index(2);  // outer annulus
                  cell->set_material_id(0); // computational
                }
              else
                {
                  cell->set_user_index(2);  // exterior buffer
                  cell->set_material_id(1); // non-computational
                }
            }
        }
      else if (prm->triangulation_parameters.domain_type == "disk")
        {
          GridGenerator::hyper_ball_balanced(tria_quad,
                                             Point<dim>(),
                                             domain_size);
          tria_quad.refine_global(
            prm->triangulation_parameters.n_global_refinements);

          // incompatibility: remove all manifold ids
          for (const auto &cell : tria_quad.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
              // if (cell->center().norm() > domain_size)
              //   cell->recursively_set_material_id(1);
            }
          GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad,
                                                           tria_serial);
        }
      else if (prm->triangulation_parameters.domain_type == "nested_disk")
        {
          // Synthetic two-region nested-disk domain for MLE validation.
          // With R = domain_size and fixed radii r1 < r2 < R:
          //   r < r1        : interior region A -> user_index 1, material_id 0
          //   r1 <= r < r2  : interior region B -> user_index 2, material_id 0
          //   r >= r2       : exterior buffer   -> user_index 3, material_id 1
          // The two interior regions carry distinct (s, kappa) via the
          // per-user_index shape overrides; the exterior buffer (region 3) is
          // the absorbing collar and is tied to region B's parameters by the
          // driver.  Observations live only in the interior (material_id 0).
          GridGenerator::hyper_ball_balanced(tria_quad,
                                             Point<dim>(),
                                             domain_size);
          tria_quad.refine_global(
            prm->triangulation_parameters.n_global_refinements);
          for (const auto &cell : tria_quad.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
            }
          GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad,
                                                           tria_serial);
          const double r1 = 0.40 * domain_size;
          const double r2 = 0.72 * domain_size;
          for (auto &cell : tria_serial.active_cell_iterators())
            {
              const double r = cell->center().norm();
              if (r < r1)
                {
                  cell->set_user_index(1);
                  cell->set_material_id(0);
                }
              else if (r < r2)
                {
                  cell->set_user_index(2);
                  cell->set_material_id(0);
                }
              else
                {
                  cell->set_user_index(3);
                  cell->set_material_id(1);
                }
            }
          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::ofstream out("grid_nested.vtk");
              GridOut       grid_out;
              grid_out.write_vtk(tria_serial, out);
            }
        }
      else if (prm->triangulation_parameters.domain_type == "l-shaped")
        {
          GridGenerator::hyper_cube(tria_quad,
                                    -domain_size - 1,
                                    domain_size + 1,
                                    false);
          tria_quad.refine_global(
            prm->triangulation_parameters.n_global_refinements);
          for (const auto &cell : tria_quad.active_cell_iterators())
            if (std::abs(cell->center()[0]) > domain_size ||
                std::abs(cell->center()[1]) > domain_size ||
                (cell->center()[0] < domain_size && cell->center()[0] > 0 &&
                 cell->center()[1] < domain_size && cell->center()[1] > 0))
              cell->recursively_set_material_id(1);
          GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad,
                                                           tria_serial);
        }
      else if (prm->triangulation_parameters.domain_type == "ellipse")
        {
          std::string extension =
            prm->triangulation_parameters.domain_type.substr(
              prm->triangulation_parameters.domain_type.find_last_of('.') + 1);
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          std::ifstream input_file("embedded_ellipse.msh");
          AssertThrow(input_file,
                      ExcIO(prm->triangulation_parameters.domain_type));
          grid_in.read_msh(input_file);

          auto elliptic_prm =
            dynamic_cast<EllipticProblemParameters<dim> *>(&(*prm));

          const double elliptic_center_x =
            elliptic_prm->ellipse_parameters.center_x;
          const double elliptic_center_y =
            elliptic_prm->ellipse_parameters.center_y;

          const Point<dim> ellipse_center(elliptic_center_x, elliptic_center_y);

          const double major_radii =
            elliptic_prm->ellipse_parameters.major_length;
          const double minor_radii =
            elliptic_prm->ellipse_parameters.minor_length;
          const double eccentricity =
            sqrt(1 - pow(minor_radii / major_radii, 2.0));
          const double   theta = elliptic_prm->ellipse_parameters.theta;
          Tensor<1, dim> ellipse_axis;
          ellipse_axis[0] = cos(-theta);
          ellipse_axis[1] = sin(-theta);
          const EllipticalManifold<dim> ellipse_manifold(ellipse_center,
                                                         ellipse_axis,
                                                         eccentricity);
          // const double ellipse_inside_box_size = minor_radii / 1.0;
          // const double x_range_left =
          //   elliptic_center_x - ellipse_inside_box_size;
          // const double x_range_right =
          //   elliptic_center_x + ellipse_inside_box_size;
          // const double y_range_left =
          //   elliptic_center_y - ellipse_inside_box_size;
          // const double y_range_right =
          //   elliptic_center_y + ellipse_inside_box_size;

          const double box_size = elliptic_prm->ellipse_parameters.domain_size;
          tria_serial.reset_all_manifolds();
          for (auto &cell : tria_serial.active_cell_iterators())
            {
              const auto cell_center = cell->center();

              const double distance_square =
                pow(((cell_center[0] - elliptic_center_x) * cos(theta) -
                     (cell_center[1] - elliptic_center_y) * sin(theta)) /
                      major_radii,
                    2.0) +
                pow(((cell_center[0] - elliptic_center_x) * sin(theta) +
                     (cell_center[1] - elliptic_center_y) * cos(theta)) /
                      minor_radii,
                    2.0);

              // if (distance_square < 1.0 && !(cell_center[0] > x_range_left &&
              //                                cell_center[0] < x_range_right
              //                                && cell_center[1] > y_range_left
              //                                && cell_center[1] <
              //                                y_range_right))
              if (sqrt(distance_square) < 1.0 && sqrt(distance_square) > 0.75)
                {
                  cell->set_all_manifold_ids(0);
                  // for (const auto f : cell->face_indices())
                  //   cell->neighbor(f)->set_all_manifold_ids(0);
                }

              if (cell_center[0] > 0 && cell_center[0] < box_size &&
                  cell_center[1] > 0 && cell_center[1] < box_size)
                cell->set_material_id(0);
              else
                cell->set_material_id(1);
            }
          tria_serial.set_manifold(0, ellipse_manifold);
          tria_serial.refine_global(
            prm->triangulation_parameters.n_global_refinements);
          // convert_quad_to_simplex(tria_quad, tria_serial);
          //          tria_serial.reset_all_manifolds();

          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::ofstream out("grid_ellipse.vtk");
              GridOut       grid_out;
              grid_out.write_vtk(tria_serial, out);
            }
        }
      else if (prm->triangulation_parameters.domain_type == "geometric_disk")
        {
          std::string extension =
            prm->triangulation_parameters.domain_type.substr(
              prm->triangulation_parameters.domain_type.find_last_of('.') + 1);
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          std::ifstream input_file("geometric_disk.msh");
          AssertThrow(input_file,
                      ExcIO(prm->triangulation_parameters.domain_type));
          grid_in.read_msh(input_file);

          for (const auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
            }

          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::ofstream out("grid_disk.vtk");
              GridOut       grid_out;
              grid_out.write_vtk(tria_serial, out);
            }
        }
      else if (prm->triangulation_parameters.domain_type == "flowery")
        {
          std::string extension =
            prm->triangulation_parameters.domain_type.substr(
              prm->triangulation_parameters.domain_type.find_last_of('.') + 1);
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          std::ifstream input_file("embedded_flowery.msh");
          AssertThrow(input_file,
                      ExcIO(prm->triangulation_parameters.domain_type));
          grid_in.read_msh(input_file);

          for (const auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
            }

          const double R  = 0.3;
          const double Cx = 0.5;
          const double Cy = 0.5;
          const double r  = 0.1;
          const double w  = 12;
          for (const auto &cell : tria_serial.active_cell_iterators())
            {
              const auto   cell_center = cell->center();
              const double distance =
                sqrt(pow(cell_center[0] - Cx, 2) + pow(cell_center[1] - Cy, 2));
              const double angle =
                atan2(cell_center[1] - Cy, cell_center[0] - Cx);
              const double radius = R + r * cos(w * angle / 2.);
              if (distance > radius)
                cell->set_material_id(1);
              else
                cell->set_material_id(0);
            }

          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              // output the grid to visualize the flowery domain as well as the
              // material ids
              std::ofstream out("grid_flowery.vtk");
              GridOut       grid_out;
              grid_out.write_vtk(tria_serial, out);
            }
        }
      else if (prm->triangulation_parameters.domain_type == "vtk")
        {
          std::string extension =
            prm->triangulation_parameters.domain_type.substr(
              prm->triangulation_parameters.domain_type.find_last_of('.') + 1);
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          const std::string mesh_file =
            !prm->triangulation_parameters.domain_mesh_file.empty() ?
              prm->triangulation_parameters.domain_mesh_file :
              "ma_domain.vtk";
          std::ifstream input_file(mesh_file);
          AssertThrow(input_file, ExcIO(mesh_file));
          grid_in.read_vtk(input_file);

          for (const auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);
            }

          tria_serial.refine_global(
            prm->triangulation_parameters.n_global_refinements);
          // Now we have to define the material id for the computational
          // purpose. The original material id will be moved to the user flags
          // 4-region land/water scheme (see generate_ma_mesh.py):
          //   1 = interior land (MA + NH/RI),  2 = interior water,
          //   3 = exterior land,               4 = exterior water.
          // user_index selects the s(x) parsed function:
          //   land  -> user_index {1, 3} -> s_land
          //   water -> user_index {2, 4} -> s_water
          // material_id marks the active (interior) vs exterior domain:
          //   interior -> 0 (ids 1, 2),  exterior -> 1 (ids 3, 4).
          for (auto &cell : tria_serial.cell_iterators())
            {
              switch (cell->material_id())
                {
                  case 1: // interior land (MA + NH/RI), interior of the domain
                    cell->set_user_index(1);
                    cell->set_material_id(0);
                    break;
                  case 2: // interior water, interior of the domain
                    cell->set_user_index(2);
                    cell->set_material_id(0);
                    break;
                  case 3: // exterior land, exterior of the domain
                    cell->set_user_index(3);
                    cell->set_material_id(1);
                    break;
                  case 4: // exterior water, exterior of the domain
                    cell->set_user_index(4);
                    cell->set_material_id(1);
                    break;
                  default:
                    // Additional regions (e.g. highland in the large ERA5
                    // domain, see inverse_problem/era5_large/era5_domain.py):
                    // MaterialID m in [5, 15] -> user_index m; odd m
                    // interior, even m exterior.
                    // Region-labelled meshes (era5_domain.py relabel): the
                    // interior and exterior cells of region u share
                    // user_index u: MaterialID 100 + u interior, 200 + u
                    // exterior (u = 1, ..., 15).
                    if (cell->material_id() >= 101 && cell->material_id() <= 115)
                      {
                        cell->set_user_index(cell->material_id() - 100);
                        cell->set_material_id(0);
                        break;
                      }
                    if (cell->material_id() >= 201 && cell->material_id() <= 215)
                      {
                        cell->set_user_index(cell->material_id() - 200);
                        cell->set_material_id(1);
                        break;
                      }
                    AssertThrow(cell->material_id() >= 5 &&
                                  cell->material_id() <= 15,
                                ExcMessage(
                                  "Unexpected material id in the input grid"));
                    cell->set_user_index(cell->material_id());
                    cell->set_material_id((cell->material_id() % 2 == 1) ? 0 :
                                                                           1);
                    break;
                }
            }

          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::ofstream out("grid_ma.vtk");
              GridOut       grid_out;
              grid_out.write_vtk(tria_serial, out);
            }
        }
      else if (prm->triangulation_parameters.domain_type == "graded_square")
        {
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          std::ifstream input_file("graded_square.msh");
          AssertThrow(input_file, ExcIO("graded_square.msh"));
          grid_in.read_msh(input_file);

          for (auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);

              const Point<dim> &c = cell->center();
              if (std::abs(c[0]) > domain_size || std::abs(c[1]) > domain_size)
                cell->recursively_set_material_id(1);
              else
                cell->set_material_id(0);
            }

          // NOTE: no refine_global() here. The graded mesh is generated
          // directly at the target resolution for this level
          // (h_bulk = h_base / 2^n_refinements) by
          // generate_gmsh_graded_square(); global refinement would freeze
          // the boundary/bulk ratio and break the varsigma-graded family.
        }
      else if (prm->triangulation_parameters.domain_type == "graded_disk")
        {
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_serial);
          std::ifstream input_file("graded_disk.msh");
          AssertThrow(input_file, ExcIO("graded_disk.msh"));
          grid_in.read_msh(input_file);

          // Interior cD = disk of radius R2 = domain_size (material 0);
          // surrounding truncation buffer (square corners) is material 1.
          const double R2 = domain_size;
          for (auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);

              if (cell->center().norm() > R2)
                cell->recursively_set_material_id(1);
              else
                cell->set_material_id(0);
            }

          // No refine_global(): the graded mesh is generated directly at the
          // target resolution by generate_gmsh_graded_disk_in_square().
        }
      else if (prm->triangulation_parameters.domain_type == "graded_rectangle")
        {
          // Read quad mesh → convert to simplex → set material IDs
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_quad);
          std::ifstream input_file("graded_rectangle.msh");
          AssertThrow(input_file, ExcIO("graded_rectangle.msh"));
          grid_in.read_msh(input_file);
          convert_quad_to_simplex(tria_quad, tria_serial);

          for (auto &cell : tria_serial.active_cell_iterators())
            {
              cell->set_manifold_id(numbers::flat_manifold_id);
              for (auto &face : cell->face_iterators())
                face->set_manifold_id(numbers::flat_manifold_id);

              const Point<dim> &c = cell->center();
              if (std::abs(c[0]) > domain_size ||
                  std::abs(c[1]) > domain_size)
                cell->recursively_set_material_id(1);
              else
                cell->set_material_id(0);
            }

          // No refine_global(): the structured graded mesh is generated
          // directly at the target resolution for this level by
          // write_graded_rectangle_msh(); global refinement would freeze the
          // boundary/bulk ratio and break the varsigma-graded family.
        }
      else
        {
          GridIn<dim> grid_in;
          grid_in.attach_triangulation(tria_quad);
          std::ifstream input_file(prm->triangulation_parameters.domain_type);
          AssertThrow(input_file,
                      ExcIO(prm->triangulation_parameters.domain_type));
          grid_in.read_msh(input_file);

          tria_quad.refine_global(
            prm->triangulation_parameters.n_global_refinements);
          convert_quad_to_simplex(tria_quad, tria_serial);


          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::ofstream     out("grid_tri.svg");
              GridOut           grid_out;
              GridOutFlags::Svg flags(2,
                                      4,
                                      true,
                                      GridOutFlags::Svg::Background::white,
                                      0,
                                      GridOutFlags::Svg::Coloring::material_id);
              grid_out.set_flags(flags);
              grid_out.write_svg(tria_serial, out);
            }
        }
    }

    namespace internal
    {
      template <int dim>
      void
      orientation(const std::vector<Point<dim>> &vertices,
                  std::array<int, dim + 1>      &list)
      {
        std::vector<Point<dim>> points(dim + 1);
        for (unsigned int d = 0; d < dim + 1; ++d)
          {
            points[d] = vertices[list[d]];
          }
        // See 10th slides from following link for derivation
        // of the formula
        double val = points[0][0] * (points[1][1] - points[2][1]) +
                     points[1][0] * (points[2][1] - points[0][1]) +
                     points[2][0] * (points[0][1] - points[1][1]);
        if (val < 0) // clockwise
          std::swap(list[0], list[1]);
      }
    } // namespace internal


    template <int dim>
    void
    convert_quad_to_simplex(const Triangulation<dim> &tria_quad,
                            Triangulation<dim>       &tria_simplex)
    {
      const unsigned int      n_quad_cells    = tria_quad.n_active_cells();
      const unsigned int      n_quad_vertices = tria_quad.n_vertices();
      std::vector<Point<dim>> centers(n_quad_cells);
      unsigned int            counter = 0;
      for (const auto &cell_quad : tria_quad.active_cell_iterators())
        {
          centers[counter] = cell_quad->center();
          counter++;
        }
      std::vector<Point<dim>> vertices(n_quad_cells + n_quad_vertices);
      std::vector<std::array<int, dim + 1>> cell_vertices(2 * dim *
                                                          n_quad_cells);
      std::vector<unsigned int> material_ids(2 * dim * n_quad_cells);
      const auto               &quad_vertices = tria_quad.get_vertices();
      for (unsigned int i = 0; i < n_quad_vertices; ++i)
        vertices[i] = quad_vertices[i];
      for (unsigned int i = 0; i < n_quad_cells; ++i)
        vertices[n_quad_vertices + i] = centers[i];

      unsigned int center_counter  = 0;
      unsigned int simplex_counter = 0;
      for (const auto &cell_quad : tria_quad.active_cell_iterators())
        {
          unsigned int center_index = n_quad_vertices + center_counter;
          for (const auto f : cell_quad->face_indices())
            {
              std::array<int, dim + 1> list;
              list[0] = center_index;
              for (unsigned int d = 0; d < dim; ++d)
                list[d + 1] = cell_quad->face(f)->vertex_index(d);
              internal::orientation<dim>(vertices, list);
              cell_vertices[simplex_counter] = list;
              material_ids[simplex_counter]  = cell_quad->material_id();
              simplex_counter++;
            }
          center_counter++;
        }
      std::vector<CellData<dim>> cells(cell_vertices.size(),
                                       CellData<dim>(dim + 1));
      for (unsigned int i = 0; i < cell_vertices.size(); ++i)
        {
          for (unsigned int j = 0; j < cell_vertices[i].size(); ++j)
            cells[i].vertices[j] = cell_vertices[i][j];
          cells[i].material_id = material_ids[i];
        }

      tria_simplex.create_triangulation(vertices, cells, SubCellData());
    }

    template <int dim>
    Vector<double>
    compute_distributed_serial_map(const DoFHandler<dim>    &dof_handler,
                                   const DoFHandler<dim>    &serial_dof_handler,
                                   const FiniteElement<dim> &fe,
                                   const IndexSet           &locally_owned_dofs,
                                   const MPI_Comm            mpi_communicator)
    {
      TrilinosWrappers::MPI::Vector distributed_dof_to_dof_map(
        locally_owned_dofs, mpi_communicator);

      const unsigned int rank =
        Utilities::MPI::this_mpi_process(mpi_communicator);
      MPI_Barrier(mpi_communicator);

      for (auto cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
            cell->get_dof_indices(dof_indices);
            for (auto cell_serial : serial_dof_handler.active_cell_iterators())
              if (cell_serial->subdomain_id() == rank &&
                  cell_serial->center().distance(cell->center()) < 1e-4)
                {
                  std::vector<types::global_dof_index> serial_dof_indices(
                    fe.dofs_per_cell);
                  cell_serial->get_dof_indices(serial_dof_indices);

                  for (const auto i : cell->vertex_indices())
                    for (const auto j : cell_serial->vertex_indices())
                      if (cell->vertex(i).distance(cell_serial->vertex(j)) <
                          1e-4)
                        {
                          distributed_dof_to_dof_map[dof_indices[i]] =
                            (double)serial_dof_indices[j];
                        }
                  break;
                }
          }

      distributed_dof_to_dof_map.compress(VectorOperation::insert);

      Vector<double> distributed_map(distributed_dof_to_dof_map);
      return distributed_map;
    }

    void
    scatter_serial_vector_to_distributed_vector(
      const Vector<double>          &serial_vector,
      TrilinosWrappers::MPI::Vector &distributed_vector,
      const IndexSet                &locally_owned_dofs,
      Vector<double>                &distributed_map)
    {
      distributed_vector = 0;
      const unsigned int n_rank =
        Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
      const unsigned int rank =
        Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

      std::vector<unsigned int> local_index_set =
        locally_owned_dofs.get_index_vector();

      const auto serial_index_set =
        Utilities::MPI::gather(MPI_COMM_WORLD, local_index_set);

      std::vector<std::vector<double>> local_vector_copy(n_rank);
      if (rank == 0)
        {
          for (unsigned int r = 0; r < n_rank; ++r)
            {
              local_vector_copy[r].resize(serial_index_set[r].size());
              for (unsigned int i = 0; i < serial_index_set[r].size(); ++i)
                {
                  local_vector_copy[r][i] =
                    serial_vector[static_cast<unsigned int>(
                      distributed_map[serial_index_set[r][i]])];
                }
            }
        }
      MPI_Barrier(MPI_COMM_WORLD);

      std::vector<double> local_vector_copy_scattered =
        Utilities::MPI::scatter(MPI_COMM_WORLD, local_vector_copy);
      for (unsigned int i = 0; i < local_vector_copy_scattered.size(); ++i)
        distributed_vector[local_index_set[i]] = local_vector_copy_scattered[i];

      distributed_vector.compress(VectorOperation::insert);
    }

    // Explicit instantiation

    template unsigned int
    get_local_index<2>(const typename Triangulation<2>::active_cell_iterator &,
                       const unsigned int);

    template unsigned int
    get_local_index<3>(const typename Triangulation<3>::active_cell_iterator &,
                       const unsigned int);

    template std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices<2>(const DoFHandler<2> &);

    template std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices<3>(const DoFHandler<3> &);

    template std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices<2>(
      const DoFHandler<2> &,
      const std::vector<std::set<typename DoFHandler<2>::active_cell_iterator>>
        &);

    template std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices<3>(
      const DoFHandler<3> &,
      const std::vector<std::set<typename DoFHandler<3>::active_cell_iterator>>
        &);

    template std::vector<std::vector<types::global_dof_index>>
    get_level_two_patch_dof_indices<2>(const DoFHandler<2> &dh,
                                       const IndexSet &locally_relevant_dofs);

    template std::vector<std::vector<types::global_dof_index>>
    get_level_two_patch_dof_indices<3>(const DoFHandler<3> &dh,
                                       const IndexSet &locally_relevant_dofs);

    template void
    get_level_one_patch<2>(
      const typename DoFHandler<2>::active_cell_iterator &,
      const std::vector<std::set<typename DoFHandler<2>::active_cell_iterator>>
        &,
      std::set<typename DoFHandler<2>::active_cell_iterator> &);


    template void
    get_level_one_patch<3>(
      const typename DoFHandler<3>::active_cell_iterator &,
      const std::vector<std::set<typename DoFHandler<3>::active_cell_iterator>>
        &,
      std::set<typename DoFHandler<3>::active_cell_iterator> &);

    template std::set<typename DoFHandler<2>::active_cell_iterator>
    get_level_three_patch<2>(
      const typename DoFHandler<2>::active_cell_iterator &cell,
      const std::vector<std::set<typename DoFHandler<2>::active_cell_iterator>>
                                                           &vertex_to_cell_map,
      const std::vector<std::set<types::global_dof_index>> &patch_2_dof_index);

    template std::set<typename DoFHandler<3>::active_cell_iterator>
    get_level_three_patch<3>(
      const typename DoFHandler<3>::active_cell_iterator &cell,
      const std::vector<std::set<typename DoFHandler<3>::active_cell_iterator>>
                                                           &vertex_to_cell_map,
      const std::vector<std::set<types::global_dof_index>> &patch_2_dof_index);

    template std::array<Point<2>, 3>
    get_cell_vertices(const typename Triangulation<2>::active_cell_iterator &);

    template std::array<Point<3>, 4>
    get_cell_vertices(const typename Triangulation<3>::active_cell_iterator &);

    template bool
    is_two_cells_attached<2>(
      const typename Triangulation<2>::active_cell_iterator &cell_1,
      const typename Triangulation<2>::active_cell_iterator &cell_2);

    template bool
    is_two_cells_attached<3>(
      const typename Triangulation<3>::active_cell_iterator &cell_1,
      const typename Triangulation<3>::active_cell_iterator &cell_2);

    template std::vector<
      std::tuple<types::global_dof_index, unsigned int, unsigned int>>
    get_shared_vertices<2>(
      const typename DoFHandler<2>::active_cell_iterator &cell_1,
      const typename DoFHandler<2>::active_cell_iterator &cell_2);

    template std::vector<
      std::tuple<types::global_dof_index, unsigned int, unsigned int>>
    get_shared_vertices<3>(
      const typename DoFHandler<3>::active_cell_iterator &cell_1,
      const typename DoFHandler<3>::active_cell_iterator &cell_2);

    template std::vector<std::set<typename DoFHandler<2>::active_cell_iterator>>
    get_vertex_to_cell_dof_map<2>(const dealii::DoFHandler<2> &dh);

    template std::vector<std::set<typename DoFHandler<3>::active_cell_iterator>>
    get_vertex_to_cell_dof_map<3>(const dealii::DoFHandler<3> &dh);

    template void
    serial_grid_generator<2>(Triangulation<2> &,
                             const std::shared_ptr<TestParameters<2>>);

    template void
    convert_quad_to_simplex<2>(const Triangulation<2> &, Triangulation<2> &);

    template Vector<double>
    compute_distributed_serial_map(const DoFHandler<2> &,
                                   const DoFHandler<2> &,
                                   const FiniteElement<2> &,
                                   const IndexSet &,
                                   const MPI_Comm);

  } // namespace GridTools
} // namespace dealii