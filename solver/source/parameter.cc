#include "FractionalVO/parameter.h"

#include <deal.II/base/path_search.h>

#include <fstream>
#include <iostream>

using namespace dealii;

template <int dim>
TestParameters<dim>::TestParameters()
  : diffusion(1)
  , fractional_power(1)
  , kappa(1)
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

  this->enter_subsection("Diffusion Function");
  diffusion.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Fractional Power Function");
  fractional_power.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Fractional Power Derivative Function");
  fractional_power_derivative.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Kappa Function");
  kappa.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Coefficient Function");
  coefficient.declare_parameters(*this, dim);
  this->leave_subsection();

  this->enter_subsection("Right Hand Side Function");
  rhs.declare_parameters(*this, dim);
  this->leave_subsection();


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
          try
            {
              parse_input(inputFileName);

              this->enter_subsection("Diffusion Function");
              diffusion.parse_parameters(*this);
              this->leave_subsection();

              this->enter_subsection("Fractional Power Function");
              fractional_power.parse_parameters(*this);
              this->leave_subsection();

              this->enter_subsection("Fractional Power Derivative Function");
              fractional_power_derivative.parse_parameters(*this);
              this->leave_subsection();

              this->enter_subsection("Coefficient Function");
              coefficient.parse_parameters(*this);
              this->leave_subsection();

              this->enter_subsection("Right Hand Side Function");
              rhs.parse_parameters(*this);
              this->leave_subsection();
            }
          catch (const dealii::PathSearch::ExcFileNotFound &)
            {
              std::ofstream out(inputFileName);
              Assert(out, ExcMessage("I/O error"));
              print_parameters(out, ParameterHandler::Text);
              out.close();

              std::cout << "parameter file does not exist";

              throw ExcMessage("You specified <" + inputFileName +
                               "> as input " +
                               "parameter file, but it does not exist. " +
                               "We created it for you.");
            }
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
          print_parameters(outfile, ParameterHandler::ShortText);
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
          try
            {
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
                ellipse_domain_indicator + "?" +
                material_attributes.in_diff_expr + ":" +
                material_attributes.out_diff_expr;
              this->set("Function expression", diffusion_expression);
              this->diffusion.parse_parameters(*this);
              this->leave_subsection();

              this->enter_subsection("Fractional Power Function");
              std::string order_expression = ellipse_domain_indicator + "?" +
                                             material_attributes.in_order_expr +
                                             ":" +
                                             material_attributes.out_order_expr;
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
                                           material_attributes.in_rhs_expr +
                                           ":" +
                                           material_attributes.out_rhs_expr;
              this->set("Function expression", rhs_expression);
              this->rhs.parse_parameters(*this);
              this->leave_subsection();
            }
          catch (const dealii::PathSearch::ExcFileNotFound &)
            {
              std::ofstream out(inputFileName);
              Assert(out, ExcMessage("I/O error"));
              this->print_parameters(out, ParameterHandler::Text);
              out.close();

              std::cout << "parameter file does not exist";

              throw ExcMessage("You specified <" + inputFileName +
                               "> as input " +
                               "parameter file, but it does not exist. " +
                               "We created it for you.");
            }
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
          this->print_parameters(outfile, ParameterHandler::ShortText);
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