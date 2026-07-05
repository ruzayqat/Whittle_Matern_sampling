#pragma once

#include <deal.II/base/logstream.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/quadrature_selector.h>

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

  // Convenience: evaluate get_fractional_power(user_index) at point p.
  double
  fractional_power_value(unsigned int              user_index,
                         const dealii::Point<dim> &p) const
  {
    return get_fractional_power(user_index).value(p);
  }

  dealii::Functions::ParsedFunction<dim> kappa;
  static constexpr unsigned int          max_kappa_user_index = 15;
  std::string                            kappa_user_index_list = "";
  std::vector<std::shared_ptr<dealii::Functions::ParsedFunction<dim>>>
                    kappa_by_user_index;
  std::vector<bool> has_kappa_for_user_index;

  // Region-dependent range parameter kappa.  If a per-user-index Kappa Function
  // was configured for `user_index`, return its value at p; otherwise fall back
  // to the scalar constants.kappa (the historical, spatially constant value).
  double
  kappa_value(unsigned int user_index, const dealii::Point<dim> &p) const
  {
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