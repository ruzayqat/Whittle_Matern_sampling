// Persistent likelihood server for the scalable (TLR) maximum likelihood
// estimation of Section 4 (n_o comparable to N).  The optimizer
// (inverse_problem/era5_large/tlr_mle_driver.py) writes requests
// cmd_<id>.txt into the work directory and reads res_<id>.txt.
//
// Usage:
//   mpirun --bind-to none -np <2^k> mpi_main_tlr_mle <file.prm> <workdir> \
//          [--tile=512] [--eps_A=1e-10] [--eps_Q=1e-10] [--eps_potrf=1e-10]
//          [--k0=64] [--os=16] [--max_adapt=4] [--batch=1024] [--threads=0]
//          [--refine=3] [--dense_check=0] [--exact_q=0]
//          [--obs_coords=FILE] [--obs_replicates=FILE] [--regions="1,3;2,4"] [--ref=1]
//          [--assembly=direct|h2|h2dense] [--eps_tiles=1e-12] [--tile_cheb=0] [--tile_eta=0]
//          [--dump_A=FILE] [--ktab=24576] [--engine=own|h2opus]
//          [--sbs=32] [--potrf_sweep="1e-8:32,1e-10:32"] [--near=table|exact]
//          [--local_duffy=1] [--max_order=0.99] [--near_xi=3] [--near_eta=7] [--normalize=0]

#include <deal.II/base/mpi.h>

#include <FractionalVO/tlr_likelihood.h>

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace dealii;

int
main(int argc, char *argv[])
{
  try
    {
      Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
      AssertThrow(argc >= 3, ExcMessage("usage: mpi_main_tlr_mle <file.prm> <workdir> [--key=value ...]"));
      const std::string prm_file = argv[1];
      const std::string workdir  = argv[2];

      TLRLikelihoodSettings s;
      for (int a = 3; a < argc; ++a)
        {
          const std::string arg = argv[a];
          const auto        eq  = arg.find('=');
          if (arg.rfind("--", 0) != 0 || eq == std::string::npos)
            continue;
          const std::string k = arg.substr(2, eq - 2), v = arg.substr(eq + 1);
          if (k == "tile")
            s.tile_size = std::stoi(v);
          else if (k == "eps_A")
            s.eps_A = std::stod(v);
          else if (k == "eps_Q")
            s.eps_Q = std::stod(v);
          else if (k == "eps_potrf")
            s.eps_potrf = std::stod(v);
          else if (k == "k0")
            s.sketch_k0 = std::stoi(v);
          else if (k == "os")
            s.sketch_os = std::stoi(v);
          else if (k == "max_adapt")
            s.max_adapt = std::stoi(v);
          else if (k == "batch")
            s.batch_columns = std::stoi(v);
          else if (k == "threads")
            s.tlr_threads = std::stoi(v);
          else if (k == "refine")
            s.refine_steps = std::stoi(v);
          else if (k == "dense_check")
            s.dense_check = (std::stoi(v) != 0);
          else if (k == "exact_q")
            s.exact_q = (std::stoi(v) != 0);
          else if (k == "obs_coords")
            s.obs_coords_file = v;
          else if (k == "obs_replicates")
            s.obs_replicates_file = v;
          else if (k == "regions") // e.g. "1,3;2,4;5,6"
            {
              s.regions.clear();
              std::stringstream rs(v);
              std::string       grp;
              while (std::getline(rs, grp, ';'))
                {
                  std::vector<unsigned int> ids;
                  std::stringstream         gs(grp);
                  std::string               id;
                  while (std::getline(gs, id, ','))
                    if (!id.empty())
                      ids.push_back(std::stoi(id));
                  if (!ids.empty())
                    s.regions.push_back(ids);
                }
            }
          else if (k == "ref")
            s.ref_region = std::stoi(v);
          else if (k == "assembly")
            s.assembly = v;
          else if (k == "eps_tiles")
            s.eps_tiles = std::stod(v);
          else if (k == "tile_cheb")
            s.tile_cheb = std::stoi(v);
          else if (k == "tile_eta")
            s.tile_eta = std::stod(v);
          else if (k == "dump_A")
            s.dump_A_file = v;
          else if (k == "ktab")
            s.kernel_table_size = std::stoi(v);
          else if (k == "engine")
            s.potrf_engine = v;
          else if (k == "near")
            s.near_field_kernel = v;
          else if (k == "local_duffy")
            s.local_duffy = (std::stoi(v) != 0);
          else if (k == "max_order")
            s.max_order = std::stod(v);
          else if (k == "near_xi")
            s.near_xi = std::stoi(v);
          else if (k == "near_eta")
            s.near_eta = std::stoi(v);
          else if (k == "normalize")
            s.normalize = (std::stoi(v) != 0);
          else if (k == "sbs")
            s.potrf_sample_bs = std::stoi(v);
          else if (k == "potrf_sweep") // e.g. "1e-6:32,1e-8:64"
            {
              std::stringstream ps(v);
              std::string       item;
              while (std::getline(ps, item, ','))
                {
                  const auto c = item.find(':');
                  s.potrf_sweep.emplace_back(std::stod(item.substr(0, c)),
                                             c == std::string::npos ? 32 : std::stoi(item.substr(c + 1)));
                }
            }
          else
            AssertThrow(false, ExcMessage("unknown option --" + k));
        }

      auto prm = std::make_shared<TestParameters<2>>();
      prm->initialize(prm_file, workdir + "/used_tlr_mle.prm");
      prm->local_duffy_order = s.local_duffy;
      if (s.max_order > 0)
        prm->fractional_order_parameters.max_order = s.max_order;
      if (s.near_xi > 0)
        prm->quadrature_rules.near_field_degree_for_xi = s.near_xi;
      if (s.near_eta > 0)
        prm->quadrature_rules.near_field_degree_for_eta = s.near_eta;
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        std::cout << "[tlr] near field: max order " << prm->fractional_order_parameters.max_order
                  << ", identical cells with " << (s.local_duffy ? "the local order" : "the max order")
                  << ", Gauss orders xi " << prm->quadrature_rules.near_field_degree_for_xi << " eta "
                  << prm->quadrature_rules.near_field_degree_for_eta << std::endl;
      TLRLikelihood<2> server(prm, s);
      server.initialize();
      server.serve(workdir);
    }
  catch (std::exception &exc)
    {
      std::cerr << "\n----------------------------------------------------\n"
                << "Exception on processing:\n"
                << exc.what() << "\nAborting!\n"
                << "----------------------------------------------------" << std::endl;
      return 1;
    }
  return 0;
}
