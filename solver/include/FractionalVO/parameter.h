#pragma once

#include <deal.II/base/logstream.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/quadrature_selector.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <vector>


template <int dim>
class TestParameters : public dealii::ParameterHandler
{
public:
  TestParameters();

  virtual ~TestParameters() = default;

  class TriangulationParameters
  {
  public:
    TriangulationParameters(unsigned int n_global_refinements        = 2,
                            unsigned int mapping_degree              = 1,
                            std::string  domain_type                 = "disk",
                            bool         nonlocal_boundary_condition = false,
                            double       domain_size                 = 1.0,
                            std::string  domain_mesh_file            = "",
                            double       concentric_inner_radius     = 1.0,
                            double       concentric_outer_radius     = 2.0,
                            double       concentric_buffer_radius    = 3.0,
                            bool         use_graded_mesh             = false,
                            double       mesh_grading_varsigma       = 1.0)
      : n_global_refinements(n_global_refinements)
      , mapping_degree(mapping_degree)
      , domain_type(domain_type)
      , domain_mesh_file(domain_mesh_file)
      , nonlocal_boundary_condition(nonlocal_boundary_condition)
      , domain_size(domain_size)
      , concentric_inner_radius(concentric_inner_radius)
      , concentric_outer_radius(concentric_outer_radius)
      , concentric_buffer_radius(concentric_buffer_radius)
      , use_graded_mesh(use_graded_mesh)
      , mesh_grading_varsigma(mesh_grading_varsigma)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Triangulation settings");
      {
        prm.add_parameter("Number of global refinements", n_global_refinements);
        prm.add_parameter("Boundary mapping degree", mapping_degree);
        prm.add_parameter(
          "Domain type",
          domain_type,
          "The domain can be cube, l-shaped, cube slit or a msh-file "
          "using a relative path");
        prm.add_parameter(
          "Domain mesh file",
          domain_mesh_file,
          "Full or relative path to the mesh file used when Domain type is ma (vtk)");
        prm.add_parameter("Nonlocal boundary condition",
                          nonlocal_boundary_condition);
        prm.add_parameter("Domain size", domain_size);
        prm.add_parameter(
          "Concentric inner radius",
          concentric_inner_radius,
          "Inner disk radius used when Domain type is concentric");
        prm.add_parameter(
          "Concentric outer radius",
          concentric_outer_radius,
          "Outer computational radius used when Domain type is concentric");
        prm.add_parameter(
          "Concentric buffer radius",
          concentric_buffer_radius,
          "Outer truncation radius used when Domain type is concentric");
        prm.add_parameter("Use graded mesh",
                          use_graded_mesh,
                          "Generate a boundary-graded mesh (square domain only)");
        prm.add_parameter("Mesh grading exponent",
                          mesh_grading_varsigma,
                          "Grading exponent varsigma >= 1 (1 = quasi-uniform)");
      }
      prm.leave_subsection();
    }

    unsigned int n_global_refinements;
    unsigned int mapping_degree;
    std::string  domain_type;
    std::string  domain_mesh_file;
    bool         nonlocal_boundary_condition;
    double       domain_size;
    double       concentric_inner_radius;
    double       concentric_outer_radius;
    double       concentric_buffer_radius;
    bool         use_graded_mesh;
    double       mesh_grading_varsigma;
  };


  class Constants
  {
  public:
    Constants(double kappa = 1.0, double tau = 1.0)
      : kappa(kappa)
      , tau(tau)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Constants");
      {
        prm.add_parameter(
          "kappa",
          kappa,
          "controls the corelation range of the random field W");
        prm.add_parameter("tau",
                          tau,
                          "parameter related to the variance of solution u");
      }
      prm.leave_subsection();
    }

    double kappa;
    double tau;
  };

  class QuadratureRules
  {
  public:
    QuadratureRules(unsigned int far_field_degree = 1)
      : far_field_degree(far_field_degree)
      , near_field_degree_for_xi(3)
      , near_field_degree_for_eta(3)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Quadrature Settings");
      {
        prm.add_parameter("Quadrature order for far field",
                          far_field_degree,
                          "Quadrature degree for the far-field case.");
        prm.add_parameter(
          "Quadrature order for near field xi",
          near_field_degree_for_xi,
          "Quadrature degree for the near-field case in xi direction.");
        prm.add_parameter(
          "Quadrature order for near field eta",
          near_field_degree_for_eta,
          "Quadrature degree for the near-field case in eta direction.");
      }
      prm.leave_subsection();
    }

    unsigned int far_field_degree;
    unsigned int near_field_degree_for_xi;
    unsigned int near_field_degree_for_eta;
  };

  class HMatrixParameters
  {
  public:
    HMatrixParameters(int leaf_size = 8, double eta = 1.0, int n_slices = 8)
      : leaf_size(leaf_size)
      , eta(eta)
      , n_slices(n_slices)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("HMatrix Settings");
      {
        prm.add_parameter(
          "Leaf size",
          leaf_size,
          "Number of points for each leaf of the tree structure.");
        prm.add_parameter(
          "Admissiblility parameter",
          eta,
          "The parameter to control the criteria for the two clusters");
        prm.add_parameter(
          "N interpolation points",
          n_slices,
          "Number of points to interpolate the kernel at each direction.");
      }
      prm.leave_subsection();
    }

    int    leaf_size;
    double eta;
    int    n_slices;
  };

  class FastMultipleMethodParameters
  {
  public:
    FastMultipleMethodParameters(int    n_slices          = 8,
                                 int    n_bodies_per_leaf = 400,
                                 double eta               = 1.0)
      : n_slices(n_slices)
      , n_bodies_per_leaf(n_bodies_per_leaf)
      , eta(eta)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Fast Multiple Method Settings");
      {
        prm.add_parameter(
          "N interpolation points",
          n_slices,
          "Number of points to interpolate the kernel at each direction.");
        prm.add_parameter("Number of bodies per each leaf", n_bodies_per_leaf);
        prm.add_parameter(
          "Admissiblility parameter",
          eta,
          "The parameter to control the criteria for the two clusters");
      }
      prm.leave_subsection();
    }

    int    n_slices;
    int    n_bodies_per_leaf;
    double eta;
  };

  // Settings for the inverse-problem covariance output mode
  // (mpi_main_covariance): the list of observation DoF indices to evaluate the
  // covariance at, and the output file for the N_obs x N_obs covariance matrix.
  class CovarianceParameters
  {
  public:
    CovarianceParameters(std::string observation_dof_file  = "",
                         std::string covariance_output_file = "cov_obs.txt",
                         std::string dof_support_points_file =
                           "dof_support_points.txt")
      : observation_dof_file(observation_dof_file)
      , covariance_output_file(covariance_output_file)
      , dof_support_points_file(dof_support_points_file)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Covariance Settings");
      {
        prm.add_parameter(
          "Observation dof file",
          observation_dof_file,
          "Path to a text file with one global DoF index per line; the "
          "covariance is evaluated at these observation DoFs.");
        prm.add_parameter("Covariance output file",
                          covariance_output_file,
                          "Output file for the N_obs x N_obs covariance.");
        prm.add_parameter("Dof support points file",
                          dof_support_points_file,
                          "Output file listing interior DoFs: "
                          "global_index x y user_index.");
        prm.add_parameter("Observation noise sigma",
                          sigma_o,
                          "Observation-noise standard deviation sigma_o in the "
                          "model y = D H_o u + eps, eps ~ N(0, sigma_o^2 I).");
        prm.add_parameter(
          "Relative nugget eta",
          relative_nugget_eta,
          "Optional dimensionless relative nugget eta := sigma_o^2 / "
          "mean(mu^{-2}).  When >= 0 the observation-noise variance is set to "
          "sigma_o^2 = eta * mean(mu^{-2}) over the located points, so eta can "
          "be estimated directly and scale-freely.  Negative (default) => use "
          "Observation noise sigma directly.");
        prm.add_parameter("Observation values file",
                          observation_values_file,
                          "Optional: one observed value y_k per line (same "
                          "order as the observation dof file). Empty => "
                          "deterministic synthetic values (P1 validation).");
        prm.add_parameter("Observation mu file",
                          observation_mu_file,
                          "Optional: one mean value mu_k per line, D = "
                          "diag(1/mu_k). Empty => mu_k = 1 (P1 validation).");
        prm.add_parameter("Likelihood output file",
                          likelihood_output_file,
                          "Output file for the log-likelihood diagnostics.");
        prm.add_parameter(
          "Observation coords file",
          observation_coords_file,
          "Optional: one \"x y\" observation coordinate per line. The "
          "observation matrix H_o is built by evaluating the finite-element "
          "basis at these points (general interpolation, not a DoF selection); "
          "points outside the domain are dropped. Overrides the DoF-index "
          "file when set.");
        prm.add_parameter(
          "Observation replicates file",
          observation_replicates_file,
          "Optional: n_o x n_r matrix of independent, mean-zero data "
          "replicates y^(k) (row = observation, column = replicate; e.g. "
          "per-year summer averages). Empty => single replicate from the "
          "observation values file (or synthetic).");
        prm.add_parameter(
          "Order override list",
          order_override_list,
          "Optional MLE shape parameter s(x): comma-separated "
          "\"user_index:value\" pairs (e.g. \"1:0.7, 2:0.6\"), or a single "
          "scalar applied globally. Overrides the fractional-order function "
          "when set; used to vary theta_s during the likelihood sweep.");
        prm.add_parameter(
          "Kappa override list",
          kappa_override_list,
          "Optional MLE range parameter kappa(x): comma-separated "
          "\"user_index:value\" pairs, or a single scalar applied globally. "
          "Overrides the kappa function when set.");
        prm.add_parameter(
          "Mu override list",
          mu_override_list,
          "Optional MLE marginal-scale mu(x): comma-separated "
          "\"user_index:value\" pairs, or a single scalar applied globally. "
          "Builds D = diag(1/mu) per observation point from the user_index of "
          "the cell that contains it (drop-safe alternative to the mu file). "
          "Overrides the observation mu file when set.");
        prm.add_parameter(
          "Reference covariance output file",
          reference_covariance_output_file,
          "Optional: if set, the dense n_o x n_o reference marginal "
          "covariance C(theta) = D Sigma D + sigma_o^2 I is written to this "
          "file (used to draw synthetic MLE data from a known theta).");
        prm.add_parameter(
          "Validate identity route",
          validate_identity_route,
          "If true, run the expensive dense P2b identity/TLR validation block "
          "(reconstructs the Nf x Nf free-block operator A_ff via Nf "
          "matrix-free vmults, plus the matvec-sketch Q_post routes) to "
          "cross-check the TLR machinery against the reference. Off by "
          "default: the production likelihood is the exact reference value "
          "(n_o CG solves + n_o x n_o Cholesky), which avoids all large dense "
          "matrices and is far cheaper per evaluation.");
      }
      prm.leave_subsection();
    }

    std::string observation_dof_file;
    std::string covariance_output_file;
    std::string dof_support_points_file;
    double      sigma_o                     = 1.0;
    double      relative_nugget_eta         = -1.0;
    std::string observation_values_file     = "";
    std::string observation_mu_file         = "";
    std::string likelihood_output_file      = "loglik.txt";
    std::string observation_coords_file     = "";
    std::string observation_replicates_file = "";
    std::string order_override_list         = "";
    std::string kappa_override_list         = "";
    std::string mu_override_list            = "";
    std::string reference_covariance_output_file = "";
    bool        validate_identity_route     = false;
  };

  class FractionalOrderParameters
  {
  public:
    FractionalOrderParameters(double max_order = 0.9, double min_order = 0.5)
      : max_order(max_order)
      , min_order(min_order)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Fractional Order Range Settings");
      {
        prm.add_parameter("Max order", max_order);
        prm.add_parameter("Min order", min_order);
      }
      prm.leave_subsection();
    }

    double max_order;
    double min_order;
  };


  class SolverParameters
  {
  public:
    SolverParameters(unsigned int maxiter           = 10000,
                     double       abstol            = 1e-20,
                     double       reltol            = 1e-4,
                     std::string  precondition_type = "identity",
                     std::string  solver_type       = "cg",
                     bool         print_iterations  = false)
      : maxiter(maxiter)
      , abstol(abstol)
      , reltol(reltol)
      , precondition_type(precondition_type)
      , solver_type(solver_type)
      , print_iterations(print_iterations)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("CG Solver Settings");
      {
        prm.add_parameter("Max iterations", maxiter);
        prm.add_parameter("Absolute tolerance", abstol);
        prm.add_parameter("Relevant tolerance", reltol);
        prm.add_parameter("Solver type",
                          solver_type,
                          "",
                          dealii::Patterns::Selection("cg|gmres|minres"));
        prm.add_parameter("Precondition type",
                          precondition_type,
                          "",
                          dealii::Patterns::Selection(
                            "identity|mg|sparse|constant|jacobi|all"));
        prm.add_parameter("Print iterations", print_iterations);
      }
      prm.leave_subsection();
    }

    unsigned int maxiter;
    double       abstol;
    double       reltol;
    std::string  precondition_type;
    std::string  solver_type;
    bool         print_iterations;
  };


  class MultigridParameters
  {
  public:
    MultigridParameters(unsigned int min_level             = 0,
                        unsigned int max_level             = 3,
                        std::string  coarse_solver_type    = "cg",
                        unsigned int coarse_solver_maxiter = 10000,
                        double       coarse_solver_abstol  = 1e-16,
                        double       coarse_solver_reltol  = 1e-5,
                        double       smoother_parameter    = 1.0,
                        unsigned int smoother_n_steps      = 1,
                        std::string  cycle_type            = "v_cycle")
      : min_level(min_level)
      , max_level(max_level)
      , coarse_solver_type(coarse_solver_type)
      , coarse_solver_maxiter(coarse_solver_maxiter)
      , coarse_solver_abstol(coarse_solver_abstol)
      , coarse_solver_reltol(coarse_solver_reltol)
      , smoother_parameter(smoother_parameter)
      , smoother_n_steps(smoother_n_steps)
      , cycle_type(cycle_type)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Multigrid Settings");
      {
        prm.add_parameter("Min level", min_level);
        prm.add_parameter("Max level", max_level);
        prm.add_parameter("Coarse solver type", coarse_solver_type);
        prm.add_parameter("Coarse solver maximum iteration",
                          coarse_solver_maxiter);
        prm.add_parameter("Coarse solver absolute tolerance",
                          coarse_solver_abstol);
        prm.add_parameter("Coarse solver relative tolerance",
                          coarse_solver_reltol);
        prm.add_parameter("Multigrid smoother parameter", smoother_parameter);
        prm.add_parameter("Multigrid smoother n steps", smoother_n_steps);
        prm.add_parameter("Multigrid cycle type",
                          cycle_type,
                          "",
                          dealii::Patterns::Selection("v_cycle|w_cycle"));
      }
      prm.leave_subsection();
    }

    unsigned int min_level;
    unsigned int max_level;
    std::string  coarse_solver_type;
    unsigned int coarse_solver_maxiter;
    double       coarse_solver_abstol;
    double       coarse_solver_reltol;
    double       smoother_parameter;
    unsigned int smoother_n_steps;
    std::string  cycle_type;
  };


  class ConstantOrderParameters
  {
  public:
    ConstantOrderParameters(const double sinc_quad_spacing = 0.5,
                            const double order             = 0.5)
      : sinc_quad_spacing(sinc_quad_spacing)
      , order(order)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Constant Order Parameters");
      {
        prm.add_parameter("Sinc quadrature spacing", sinc_quad_spacing);
        prm.add_parameter("Order", order);
      }
      prm.leave_subsection();
    }

    double sinc_quad_spacing;
    double order;
  };


  dealii::Functions::ParsedFunction<dim> diffusion;
  dealii::Functions::ParsedFunction<dim> fractional_power;
  static constexpr unsigned int          max_fractional_power_user_index  = 15;
  std::string                            fractional_power_user_index_list = "";
  std::vector<std::shared_ptr<dealii::Functions::ParsedFunction<dim>>>
                    fractional_power_by_user_index;
  std::vector<bool> has_fractional_power_for_user_index;

  // -----------------------------------------------------------------------
  // Scalable-MLE (Section 5) shape-parameter overrides.  The maximum-
  // likelihood loop proposes shape parameters theta_s = (s(x), kappa(x))
  // per iteration and must re-evaluate the operator A(theta_s) without
  // re-parsing the ParsedFunction expressions.  When an override is set
  // (finite value), it takes precedence over the ParsedFunction for that
  // user_index; a NaN entry (the default) means "unset, use the function".
  //   order_override[u] : constant fractional order s for user_index u
  //   kappa_override[u] : constant range parameter kappa for user_index u
  // Index 0 is used as a global fallback (applies to every user_index that
  // has no per-index override of its own).
  // -----------------------------------------------------------------------
  std::vector<double> order_override =
    std::vector<double>(max_fractional_power_user_index + 1,
                        std::numeric_limits<double>::quiet_NaN());
  std::vector<double> kappa_override =
    std::vector<double>(max_kappa_user_index + 1,
                        std::numeric_limits<double>::quiet_NaN());

  // MLE marginal-scale mu(x) override (Section 5, theta_c).  Enters only the
  // n_o x n_o covariance C = D R D + sigma_o^2 I through D = diag(1/mu), with
  // no operator solves; the per-observation mu is selected by the user_index
  // of the cell that contains the observation point.  NaN => unset.
  std::vector<double> mu_override =
    std::vector<double>(max_kappa_user_index + 1,
                        std::numeric_limits<double>::quiet_NaN());

  // Optional fast evaluation of the kernels by distance and user indices
  // (e.g. tabulated, see TLRLikelihood): when set, VariableKernelFD::
  // kernel_value and DesingularizedVariableKernel::kernel_value return
  // fast_kernel(r, ui_x, ui_y) and fast_desingularized_kernel(r, ui_x, ui_y)
  // for valid user indices (< 16).  Unset (empty) by default.
  std::function<double(double, unsigned int, unsigned int)> fast_kernel;
  std::function<double(double, unsigned int, unsigned int)> fast_desingularized_kernel;
  // Optional batched kernel of the user-index pair (a, b) from squared
  // distances, out[k] = gamma(sqrt(r2[k])) for r2[k] > 0 (e.g. the SIMD kernel
  // tables of TLRLikelihood).  Used by the region-aware H2 matrices (coupling
  // matrices and dense blocks) when set; unset (empty) by default.
  std::function<void(const double *, double *, std::size_t, unsigned int, unsigned int)> fast_kernel_r2;

  // Near-field Duffy rules with the local order: when true, the graded
  // substitutions use the order of the kernel singularity of the cell pair
  // instead of the global "Max order": s(T) for a cell with itself and
  // beta = (s(T) + s(T'))/2 for cells sharing a vertex or an edge.  The
  // transformed integrand then carries no residual power such as
  // t^{(s_max - s)/(1 - s_max)}, and the rules stay accurate for any order
  // s < 1 (TLRLikelihood sets it; default false keeps the earlier behaviour).
  bool local_duffy_order = false;

  void
  set_order_override(unsigned int user_index, double s)
  {
    if (user_index < order_override.size())
      order_override[user_index] = s;
  }
  void
  set_kappa_override(unsigned int user_index, double k)
  {
    if (user_index < kappa_override.size())
      kappa_override[user_index] = k;
  }
  void
  set_mu_override(unsigned int user_index, double m)
  {
    if (user_index < mu_override.size())
      mu_override[user_index] = m;
  }
  void
  clear_shape_overrides()
  {
    std::fill(order_override.begin(),
              order_override.end(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(kappa_override.begin(),
              kappa_override.end(),
              std::numeric_limits<double>::quiet_NaN());
    std::fill(mu_override.begin(),
              mu_override.end(),
              std::numeric_limits<double>::quiet_NaN());
  }

  // Return the ParsedFunction configured for this user_index, or the global
  // fractional_power if no per-user-index function was configured.
  const dealii::Functions::ParsedFunction<dim> &
  get_fractional_power(unsigned int user_index) const
  {
    if (user_index <= max_fractional_power_user_index &&
        has_fractional_power_for_user_index[user_index])
      return *fractional_power_by_user_index[user_index];
    return fractional_power;
  }

  // Convenience: evaluate get_fractional_power(user_index) at point p.  An
  // MLE order override (per-index, else global index 0) short-circuits the
  // ParsedFunction so the shape parameter can be varied at run time.
  double
  fractional_power_value(unsigned int              user_index,
                         const dealii::Point<dim> &p) const
  {
    if (user_index < order_override.size() &&
        std::isfinite(order_override[user_index]))
      return order_override[user_index];
    if (!order_override.empty() && std::isfinite(order_override[0]))
      return order_override[0];
    return get_fractional_power(user_index).value(p);
  }

  dealii::Functions::ParsedFunction<dim> kappa;
  static constexpr unsigned int          max_kappa_user_index = 15;
  std::string                            kappa_user_index_list = "";
  std::vector<std::shared_ptr<dealii::Functions::ParsedFunction<dim>>>
                    kappa_by_user_index;
  std::vector<bool> has_kappa_for_user_index;

  // Region-dependent range parameter kappa.  If an MLE kappa override is set
  // (per-index, else global index 0) it short-circuits; otherwise use the
  // per-user-index ParsedFunction, and finally the scalar constants.kappa.
  double
  kappa_value(unsigned int user_index, const dealii::Point<dim> &p) const
  {
    if (user_index < kappa_override.size() &&
        std::isfinite(kappa_override[user_index]))
      return kappa_override[user_index];
    if (!kappa_override.empty() && std::isfinite(kappa_override[0]))
      return kappa_override[0];
    if (user_index <= max_kappa_user_index &&
        has_kappa_for_user_index[user_index])
      return kappa_by_user_index[user_index]->value(p);
    return constants.kappa;
  }

  dealii::Functions::ParsedFunction<dim> fractional_power_derivative;
  dealii::Functions::ParsedFunction<dim> coefficient;
  dealii::Functions::ParsedFunction<dim> rhs;

  virtual void
  initialize(const std::string &inputFileName  = "parameters.prm",
             const std::string &outputFileName = "");

  TriangulationParameters      triangulation_parameters;
  Constants                    constants;
  QuadratureRules              quadrature_rules;
  HMatrixParameters            hmatrix_parameters;
  FastMultipleMethodParameters fmm_parameters;
  FractionalOrderParameters    fractional_order_parameters;
  SolverParameters             solver_parameters;
  MultigridParameters          multigrid_parameters;
  ConstantOrderParameters      constant_order_parameters;
  CovarianceParameters         covariance_parameters;

  unsigned int dealii_verbose_level = 0;
};

template <int dim>
class EllipticProblemParameters : public TestParameters<dim>
{
public:
  EllipticProblemParameters();

  virtual ~EllipticProblemParameters() = default;
  class EllipseParameters
  {
  public:
    EllipseParameters(const double domain_size   = 1.0,
                      const double boundary_size = 0.2,
                      const double center_x      = 0.5,
                      const double center_y      = 0.5,
                      const double major_length  = 0.3,
                      const double minor_length  = 0.2,
                      const double theta         = 0.75)
      : domain_size(domain_size)
      , boundary_size(boundary_size)
      , center_x(center_x)
      , center_y(center_y)
      , major_length(major_length)
      , minor_length(minor_length)
      , theta(theta)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Ellipse Parameters");
      {
        prm.add_parameter("Domain size", domain_size);
        prm.add_parameter("Boundary size", boundary_size);
        prm.add_parameter("Center X", center_x);
        prm.add_parameter("Center Y", center_y);
        prm.add_parameter("Major axis length", major_length);
        prm.add_parameter("Minor axis length", minor_length);
        prm.add_parameter("Rotation angle", theta);
      }
      prm.leave_subsection();
    }

    double domain_size;
    double boundary_size;
    double center_x;
    double center_y;
    double major_length;
    double minor_length;
    double theta;
  };

  class MaterialAttributes
  {
  public:
    MaterialAttributes(const std::string in_diff_expr   = "",
                       const std::string out_diff_expr  = "",
                       const std::string in_order_expr  = "",
                       const std::string out_order_expr = "",
                       const std::string in_rhs_expr    = "",
                       const std::string out_rhs_expr   = "")
      : in_diff_expr(in_diff_expr)
      , out_diff_expr(out_diff_expr)
      , in_order_expr(in_order_expr)
      , out_order_expr(out_order_expr)
      , in_rhs_expr(in_rhs_expr)
      , out_rhs_expr(out_rhs_expr)
    {}

    void
    add_parameters(dealii::ParameterHandler &prm)
    {
      prm.enter_subsection("Material Attributes");
      {
        prm.add_parameter("Ellipse inside diffusion expression", in_diff_expr);
        prm.add_parameter("Ellipse outside diffusion expression",
                          out_diff_expr);
        prm.add_parameter("Ellipse inside order expresion", in_order_expr);
        prm.add_parameter("Ellipse outside order expression", out_order_expr);
        prm.add_parameter("Ellipse inside rhs expression", in_rhs_expr);
        prm.add_parameter("Ellipse outside rhs expression", out_rhs_expr);
      }
      prm.leave_subsection();
    }

    std::string in_diff_expr;
    std::string out_diff_expr;
    std::string in_order_expr;
    std::string out_order_expr;
    std::string in_rhs_expr;
    std::string out_rhs_expr;
  };

  virtual void
  initialize(const std::string &inputFileName  = "parameters.prm",
             const std::string &outputFileName = "") override;

  EllipseParameters  ellipse_parameters;
  MaterialAttributes material_attributes;
};