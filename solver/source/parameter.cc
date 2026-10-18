#include "FractionalVO/parameter.h"

#include <deal.II/base/path_search.h>
#include <deal.II/base/utilities.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using namespace dealii;

namespace
{
  std::vector<unsigned int>
  parse_user_index_list(const std::string &raw_list)
  {
    const auto tokens = Utilities::split_string_list(raw_list, ',');

    std::vector<unsigned int> indices;
    indices.reserve(tokens.size());
    for (const auto &token : tokens)
      {
        if (token.empty())
          continue;

        try
          {
            indices.emplace_back(std::stoul(token));
          }
        catch (...)
          {
            throw ExcMessage(
              "Invalid entry in Fractional power user_index list: " + token);
          }
      }

    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    return indices;
  }
} // namespace

template <int dim>
TestParameters<dim>::TestParameters()
  : diffusion(1)
  , fractional_power(1)
  , fractional_power_by_user_index(max_fractional_power_user_index + 1)
  , has_fractional_power_for_user_index(max_fractional_power_user_index + 1,
                                        false)
  , kappa(1)
  , kappa_by_user_index(max_kappa_user_index + 1)
  , has_kappa_for_user_index(max_kappa_user_index + 1, false)
  , fractional_power_derivative(dim)
  , coefficient(1)
  , rhs(1)
{
  triangulation_parameters.add_parameters(*this);
  quadrature_rules.add_parameters(*this);
  hmatrix_parameters.add_parameters(*this);
  fmm_parameters.add_parameters(*this);
  fractional_order_parameters.add_parameters(*this);
  solver_parameters.add_parameters(*this);
  multigrid_parameters.add_parameters(*this);
  constant_order_parameters.add_parameters(*this);
  constants.add_parameters(*this);
  covariance_parameters.add_parameters(*this);

  this->enter_subsection("Diffusion Function");
  diffusion.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Fractional Power Function");
  fractional_power.declare_parameters(*this, dim);
  this->leave_subsection();

  for (unsigned int user_index = 0;
       user_index <= max_fractional_power_user_index;
       ++user_index)
    {
      fractional_power_by_user_index[user_index] =
        std::make_shared<dealii::Functions::ParsedFunction<dim>>(1);

      this->enter_subsection("Fractional Power Function user_index " +
                             std::to_string(user_index));
      fractional_power_by_user_index[user_index]->declare_parameters(*this,
                                                                     dim);
      this->leave_subsection();
    }

  this->enter_subsection("Fractional Power Derivative Function");
  fractional_power_derivative.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Kappa Function");
  kappa.declare_parameters(*this, dim);
  this->leave_subsection();

  for (unsigned int user_index = 0; user_index <= max_kappa_user_index;
       ++user_index)
    {
      kappa_by_user_index[user_index] =
        std::make_shared<dealii::Functions::ParsedFunction<dim>>(1);

      this->enter_subsection("Kappa Function user_index " +
                             std::to_string(user_index));
      kappa_by_user_index[user_index]->declare_parameters(*this, dim);
      this->leave_subsection();
    }

  this->enter_subsection("Coefficient Function");
  coefficient.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Right Hand Side Function");
  rhs.declare_parameters(*this, dim);
  this->leave_subsection();


  add_parameter(
    "Fractional power user_index list",
    fractional_power_user_index_list,
    "Comma-separated user_index values that define per-user-index fractional "
    "power subsections.");
  add_parameter(
    "Kappa user_index list",
    kappa_user_index_list,
    "Comma-separated user_index values that define per-user-index Kappa "
    "Function subsections (region-dependent range parameter kappa).");
  add_parameter("deal.II verbose level", dealii_verbose_level);
}


template <int dim>
void
TestParameters<dim>::initialize(const std::string &inputFileName,
                                const std::string &outputFileName)
{
  if (inputFileName != "")
    {
      if (inputFileName.substr(inputFileName.find_last_of('.') + 1) == "prm")
        {
          namespace fs = std::filesystem;
          fs::path p(inputFileName);
          if (!fs::exists(p))
            {
              std::ofstream out(inputFileName);
              Assert(out, ExcMessage("I/O error"));
              this->print_parameters(out, ParameterHandler::OutputStyle::PRM);
              out.close();

              std::cout << "parameter file does not exist";

              throw ExcMessage(
                "You specified <" + inputFileName +
                "> as input parameter file, but it does not exist. We created it for you.");
            }

          // file exists -> parse
          parse_input(inputFileName);

          this->enter_subsection("Diffusion Function");
          diffusion.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Fractional Power Function");
          fractional_power.parse_parameters(*this);
          this->leave_subsection();

          std::fill(has_fractional_power_for_user_index.begin(),
                    has_fractional_power_for_user_index.end(),
                    false);
          const auto user_indices =
            parse_user_index_list(fractional_power_user_index_list);

          for (const auto user_index : user_indices)
            {
              if (user_index > max_fractional_power_user_index)
                {
                  throw ExcMessage(
                    "user_index " + std::to_string(user_index) +
                    " in Fractional power user_index list exceeds the "
                    "supported maximum " +
                    std::to_string(max_fractional_power_user_index));
                }

              this->enter_subsection("Fractional Power Function user_index " +
                                     std::to_string(user_index));
              fractional_power_by_user_index[user_index]->parse_parameters(
                *this);
              this->leave_subsection();
              has_fractional_power_for_user_index[user_index] = true;
            }

          this->enter_subsection("Fractional Power Derivative Function");
          fractional_power_derivative.parse_parameters(*this);
          this->leave_subsection();

          std::fill(has_kappa_for_user_index.begin(),
                    has_kappa_for_user_index.end(),
                    false);
          const auto kappa_user_indices =
            parse_user_index_list(kappa_user_index_list);

          for (const auto user_index : kappa_user_indices)
            {
              if (user_index > max_kappa_user_index)
                {
                  throw ExcMessage(
                    "user_index " + std::to_string(user_index) +
                    " in Kappa user_index list exceeds the supported "
                    "maximum " +
                    std::to_string(max_kappa_user_index));
                }

              this->enter_subsection("Kappa Function user_index " +
                                     std::to_string(user_index));
              kappa_by_user_index[user_index]->parse_parameters(*this);
              this->leave_subsection();
              has_kappa_for_user_index[user_index] = true;
            }

          this->enter_subsection("Coefficient Function");
          coefficient.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Right Hand Side Function");
          rhs.parse_parameters(*this);
          this->leave_subsection();

          // Scalable-MLE shape-parameter overrides (Section 5).  Parse the
          // comma-separated "user_index:value" (or single global scalar)
          // strings from [Covariance Settings] into order_override /
          // kappa_override so the likelihood sweep can vary theta_s without
          // re-parsing the ParsedFunction expressions.  A bare scalar sets the
          // global fallback (index 0); "u:v" sets user_index u.  The override
          // (when finite) short-circuits fractional_power_value/kappa_value in
          // assemble_system.
          // target: 0 = order s, 1 = kappa, 2 = mu (marginal scale).
          auto apply_override_list =
            [this](const std::string &list, int target) {
              if (list.empty())
                return;
              std::stringstream ss(list);
              std::string       tok;
              while (std::getline(ss, tok, ','))
                {
                  const auto b = tok.find_first_not_of(" \t");
                  if (b == std::string::npos)
                    continue;
                  const auto e = tok.find_last_not_of(" \t");
                  tok          = tok.substr(b, e - b + 1);
                  const auto   colon = tok.find(':');
                  unsigned int uidx  = 0;
                  double       val   = 0.0;
                  if (colon == std::string::npos)
                    val = std::stod(tok); // global scalar -> index 0
                  else
                    {
                      uidx = static_cast<unsigned int>(
                        std::stoul(tok.substr(0, colon)));
                      val = std::stod(tok.substr(colon + 1));
                    }
                  if (target == 0)
                    this->set_order_override(uidx, val);
                  else if (target == 1)
                    this->set_kappa_override(uidx, val);
                  else
                    this->set_mu_override(uidx, val);
                }
            };
          this->clear_shape_overrides();
          apply_override_list(this->covariance_parameters.order_override_list,
                              0);
          apply_override_list(this->covariance_parameters.kappa_override_list,
                              1);
          apply_override_list(this->covariance_parameters.mu_override_list,
                              2);
        }
      else
        {
          throw ExcMessage(
            "Invalid extension of the input parameter file. Please use .prm");
        }
    }

  if (outputFileName != "")
    {
      std::ofstream outfile(outputFileName.c_str());
      Assert(outfile, ExcMessage("I/O error"));
      std::string extension =
        outputFileName.substr(outputFileName.find_last_of('.') + 1);

      if (extension == "prm")
        {
          outfile << "# Parameter file generated with " << std::endl
                  << "# DEAL_II_PACKAGE_VERSION = " << DEAL_II_PACKAGE_VERSION
                  << std::endl;
          this->print_parameters(outfile, ParameterHandler::OutputStyle::PRM);
        }
      else
        {
          throw ExcMessage(
            "Invalid extension of the output parameter file. Please use .prm");
        }
    }
  deallog.depth_console(dealii_verbose_level);
}


template <int dim>
EllipticProblemParameters<dim>::EllipticProblemParameters()
{
  ellipse_parameters.add_parameters(*this);
  material_attributes.add_parameters(*this);
}


template <int dim>
void
EllipticProblemParameters<dim>::initialize(const std::string &inputFileName,
                                           const std::string &outputFileName)
{
  if (inputFileName != "")
    {
      if (inputFileName.substr(inputFileName.find_last_of('.') + 1) == "prm")
        {
          namespace fs = std::filesystem;
          fs::path p(inputFileName);
          if (!fs::exists(p))
            {
              std::ofstream out(inputFileName);
              Assert(out, ExcMessage("I/O error"));
              this->print_parameters(out, ParameterHandler::OutputStyle::PRM);
              out.close();

              std::cout << "parameter file does not exist";

              throw ExcMessage(
                "You specified <" + inputFileName +
                "> as input parameter file, but it does not exist. We created it for you.");
            }

          // file exists -> parse
          this->parse_input(inputFileName);

          std::string ellipse_domain_indicator =
            "sqrt(((x-" + std::to_string(ellipse_parameters.center_x) +
            ")*cos(" + std::to_string(ellipse_parameters.theta) + ")-(y-" +
            std::to_string(ellipse_parameters.center_y) + ")*sin(" +
            std::to_string(ellipse_parameters.theta) + "))^2/(" +
            std::to_string(ellipse_parameters.major_length) + "^2)+((x-" +
            std::to_string(ellipse_parameters.center_x) + ")*sin(" +
            std::to_string(ellipse_parameters.theta) + ")+(y-" +
            std::to_string(ellipse_parameters.center_y) + ")*cos(" +
            std::to_string(ellipse_parameters.theta) + "))^2/(" +
            std::to_string(ellipse_parameters.minor_length) + "^2) < 1.0)";

          this->enter_subsection("Diffusion Function");
          std::string diffusion_expression =
            ellipse_domain_indicator + "?" + material_attributes.in_diff_expr +
            ":" + material_attributes.out_diff_expr;
          this->set("Function expression", diffusion_expression);
          this->diffusion.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Fractional Power Function");
          std::string order_expression =
            ellipse_domain_indicator + "?" + material_attributes.in_order_expr +
            ":" + material_attributes.out_order_expr;
          this->set("Function expression", order_expression);
          this->fractional_power.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Fractional Power Derivative Function");
          this->fractional_power_derivative.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Coefficient Function");
          this->coefficient.parse_parameters(*this);
          this->leave_subsection();

          this->enter_subsection("Right Hand Side Function");
          std::string rhs_expression = ellipse_domain_indicator + "?" +
                                       material_attributes.in_rhs_expr + ":" +
                                       material_attributes.out_rhs_expr;
          this->set("Function expression", rhs_expression);
          this->rhs.parse_parameters(*this);
          this->leave_subsection();
        }
      else
        {
          throw ExcMessage(
            "Invalid extension of the input parameter file. Please use .prm");
        }
    }

  if (outputFileName != "")
    {
      std::ofstream outfile(outputFileName.c_str());
      Assert(outfile, ExcMessage("I/O error"));
      std::string extension =
        outputFileName.substr(outputFileName.find_last_of('.') + 1);

      if (extension == "prm")
        {
          outfile << "# Parameter file generated with " << std::endl
                  << "# DEAL_II_PACKAGE_VERSION = " << DEAL_II_PACKAGE_VERSION
                  << std::endl;
          this->print_parameters(outfile, ParameterHandler::OutputStyle::PRM);
        }
      else
        {
          throw ExcMessage(
            "Invalid extension of the output parameter file. Please use .prm");
        }
    }
  deallog.depth_console(this->dealii_verbose_level);
}

template class TestParameters<2>;
template class TestParameters<3>;
template class EllipticProblemParameters<2>;