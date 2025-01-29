#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/numerics/data_out.h>

#include <gtest/gtest.h>

// #include "FractionalVO/mpi_h2opus_wrappers.h"
#include "FractionalVO/mpi_integral_fractional_laplacian.h"
// #include "FractionalVO/variable_kernel.h"


using namespace dealii;

// namespace
// {
//   template <int dim>
//   void
//   domain_partitioner_by_kdtree(Triangulation<dim> &tria,
//                                TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU>
//                                &kdtree, unsigned int n_process)
//   {
//     std::vector<unsigned int> vertices_subdomain_ids(tria.n_vertices());
//     std::vector<int>          inverse_index_map =
//       H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
//     AssertDimension(inverse_index_map.size(), tria.n_vertices());

//     for (unsigned int i = 0; i < inverse_index_map.size(); ++i)
//       {
//         vertices_subdomain_ids[i] = inverse_index_map[i] % n_process;
//       }
//     for (auto &cell : tria.active_cell_iterators())
//       {
//         unsigned int id0 = vertices_subdomain_ids[cell->vertex_index(0)];
//         cell->recursively_set_subdomain_id(id0);
//       }
//   }
// } // namespace

const unsigned int dim = 2;

TEST(MPIAssemblingTest, TestRun)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_assembling_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_assembling_test.prm");

  MPIFDProblem<dim> problem(prm);

  problem.run();
}

// TEST(MPIH2OpusTest, BuildBasisTreeStructure)
// {
//   auto prm = std::make_shared<TestParameters<dim>>();
//   prm->initialize(RESOURCE_DIR "/tests/mpi_assembling_test.prm",
//                   RESOURCE_DIR "/tests/used_mpi_assembling_test.prm");


//   parallel::fullydistributed::Triangulation<dim>
//   triangulation(MPI_COMM_WORLD);

//   auto serial_grid_generator = [&](Triangulation<dim> &tria_serial) {
//     Triangulation<dim> tria_quad;
//     GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), 1.0);
//     tria_quad.refine_global(prm->triangulation_parameters.n_global_refinements);

//     // incompatibility: remove all manifold ids
//     for (const auto &cell : tria_quad.active_cell_iterators())
//       {
//         cell->set_manifold_id(numbers::flat_manifold_id);
//         for (auto &face : cell->face_iterators())
//           face->set_manifold_id(numbers::flat_manifold_id);
//         if (cell->center().norm() > 1)
//           cell->recursively_set_material_id(1);
//       }

//     GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, tria_serial);
//   };

//   auto serial_grid_partitioner = [&](Triangulation<dim> &tria_serial,
//                                      const MPI_Comm      mpi_comm,
//                                      const unsigned int /* group_size */) {
//     const unsigned int n = Utilities::MPI::n_mpi_processes(mpi_comm);
//     Assert(n && !(n & (n - 1)),
//            ExcMessage("In order to compute with H2Opus, the number of cores"
//                       "must be some power of 2."));

//     const unsigned int              n_vertices = tria_serial.n_vertices();
//     H2OpusWrappers::PointCloud<dim> point_cloud(tria_serial, n_vertices);
//     TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
//       &point_cloud, prm->hmatrix_parameters.leaf_size);
//     kdtree.buildKDtreeMedianSplit();

//     std::cout << "KDtree Info:\n";
//     std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
//     std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
//     std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
//     std::cout << "    Level:    ";
//     for (int level = 0; level < kdtree.getDepth(); ++level)
//       std::cout << " " << kdtree.getLevelSize(level);
//     std::cout << std::endl;

//     std::vector<unsigned int> vertices_subdomain_ids(n_vertices);
//     std::vector<int>          inverse_index_map =
//       H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
//     AssertDimension(inverse_index_map.size(), n_vertices);

//     unsigned int nv = n_vertices / n;
//     for (unsigned int i = 0; i < inverse_index_map.size(); ++i)
//       {
//         unsigned int id = inverse_index_map[i] / nv;
//         if (id < n)
//           vertices_subdomain_ids[i] = id;
//         else
//           vertices_subdomain_ids[i] = n - 1;
//       }
//     for (const auto &cell : tria_serial.active_cell_iterators())
//       {
//         unsigned int id0 = vertices_subdomain_ids[cell->vertex_index(0)];
//         cell->recursively_set_subdomain_id(id0);
//       }
//     // GridTools::partition_triangulation(
//     //   Utilities::MPI::n_mpi_processes(mpi_comm), tria_serial);
//   };
//   auto construction_data = TriangulationDescription::Utilities::
//     create_description_from_triangulation_in_groups<dim, dim>(
//       serial_grid_generator, serial_grid_partitioner, MPI_COMM_WORLD, 1);
//   triangulation.create_triangulation(construction_data);

//   DataOut<dim> data_out;
//   data_out.attach_triangulation(triangulation);
//   Vector<float> subdomain(triangulation.n_active_cells());
//   for (unsigned int i = 0; i < subdomain.size(); ++i)
//     subdomain(i) = triangulation.locally_owned_subdomain();
//   data_out.add_data_vector(subdomain, "subdomain");

//   data_out.build_patches();
//   data_out.write_vtu_with_pvtu_record("./", "mpi_test_grid", 0,
//   MPI_COMM_WORLD);
// }


// TEST(MPIH2OpusTest, TestStructure)
// {
//   auto prm = std::make_shared<TestParameters<dim>>();
//   prm->initialize(RESOURCE_DIR "/tests/mpi_assembling_test.prm",
//                   RESOURCE_DIR "/tests/used_mpi_assembling_test.prm");

//   Triangulation<dim> tria_serial;
//   Triangulation<dim> tria_quad;
//   GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), 1.0);
//   tria_quad.refine_global(prm->triangulation_parameters.n_global_refinements);

//   // incompatibility: remove all manifold ids
//   for (const auto &cell : tria_quad.active_cell_iterators())
//     {
//       cell->set_manifold_id(numbers::flat_manifold_id);
//       for (auto &face : cell->face_iterators())
//         face->set_manifold_id(numbers::flat_manifold_id);
//       if (cell->center().norm() > 1)
//         cell->recursively_set_material_id(1);
//     }

//   GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, tria_serial);


//   H2OpusWrappers::PointCloud<dim>          point_cloud(tria_serial,
//                                               tria_serial.n_vertices());
//   TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
//     &point_cloud, prm->hmatrix_parameters.leaf_size);
//   kdtree.buildKDtreeMedianSplit();

//   std::cout << "KDtree Info:\n";
//   std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
//   std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
//   std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
//   std::cout << "    Level:    ";
//   for (int level = 0; level < kdtree.getDepth(); ++level)
//     std::cout << " " << kdtree.getLevelSize(level);
//   std::cout << std::endl;

//   std::vector<unsigned int> vertices_subdomain_ids(tria_serial.n_vertices());
//   std::vector<int>          inverse_index_map =
//     H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
//   AssertDimension(inverse_index_map.size(), tria_serial.n_vertices());

//   distributedH2OpusHandle_t dist_h2opus_handle;
//   h2opusCreateDistributedHandle(&dist_h2opus_handle);
//   DistributedHMatrix hmatrix(tria_serial.n_vertices());
//   buildDistributedBasisTreeStructure(hmatrix.basis_tree,
//                                      kdtree,
//                                      7,
//                                      dist_h2opus_handle);
//   const auto &b_map = hmatrix.basis_tree.basis_branch.index_map;
//   if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 3)
//     {
//       std::cout << "N vertices: " << tria_serial.n_vertices() << std::endl;
//       for (const auto ind : b_map)
//         std::cout << inverse_index_map[ind] << "   ";
//       std::cout << std::endl;
//     }
// }