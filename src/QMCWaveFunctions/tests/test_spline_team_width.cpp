//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2026 QMCPACK developers.
//
// File developed by: Rohit Goswami, rgoswami@ieee.org
//
// File created by: Rohit Goswami, rgoswami@ieee.org
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "QMCWaveFunctions/BsplineFactory/SplineTeamWidth.hpp"

namespace qmcplusplus
{
namespace
{
struct ScopedEnvVar
{
  std::string name;
  bool had_value = false;
  std::string old_value;

  ScopedEnvVar(std::string env_name, const char* new_value) : name(std::move(env_name))
  {
    if (const char* existing = std::getenv(name.c_str()))
    {
      had_value = true;
      old_value = existing;
    }
    if (new_value != nullptr)
      setenv(name.c_str(), new_value, 1);
    else
      unsetenv(name.c_str());
  }

  ~ScopedEnvVar()
  {
    if (had_value)
      setenv(name.c_str(), old_value.c_str(), 1);
    else
      unsetenv(name.c_str());
  }
};
} // namespace

TEST_CASE("ratioKernelTeamWidth automatic sizing caps at supported limits", "[wavefunction][spline]")
{
  CHECK(ratioKernelTeamWidth(0, nullptr) == 32);
  CHECK(ratioKernelTeamWidth(1, nullptr) == 32);
  CHECK(ratioKernelTeamWidth(32, nullptr) == 32);
  CHECK(ratioKernelTeamWidth(33, nullptr) == 64);
  CHECK(ratioKernelTeamWidth(64, nullptr) == 64);
  CHECK(ratioKernelTeamWidth(512, nullptr) == 512);
  CHECK(ratioKernelTeamWidth(1024, nullptr) == 1024);
  CHECK(ratioKernelTeamWidth(4096, nullptr) == 1024);
  CHECK(ratioKernelTeamWidth(std::numeric_limits<size_t>::max(), nullptr) == 1024);
  CHECK(ratioKernelTeamWidth(8, "") == 32);
}

TEST_CASE("ratioKernelTeamWidth preserves supported overrides and rejects invalid launch widths",
          "[wavefunction][spline]")
{
  CHECK(ratioKernelTeamWidth(8, "1") == 1);
  CHECK(ratioKernelTeamWidth(8, "32") == 32);
  CHECK(ratioKernelTeamWidth(8, "64") == 64);
  CHECK(ratioKernelTeamWidth(8, "128") == 128);
  CHECK(ratioKernelTeamWidth(8, " 256 ") == 256);
  CHECK(ratioKernelTeamWidth(8, "512") == 512);
  CHECK(ratioKernelTeamWidth(8, "1024") == 1024);

  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "1025"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "2048"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "999999"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "999999999999999999999"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "0"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "-32"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "64abc"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "abc"), std::runtime_error);
  CHECK_THROWS_AS(ratioKernelTeamWidth(8, "   "), std::runtime_error);
}

TEST_CASE("ratioKernelTeamWidth reads and validates QMCPACK_SPLINE_TEAM_WIDTH", "[wavefunction][spline]")
{
  {
    ScopedEnvVar env("QMCPACK_SPLINE_TEAM_WIDTH", nullptr);
    CHECK(ratioKernelTeamWidth(100) == 128);
  }
  {
    ScopedEnvVar env("QMCPACK_SPLINE_TEAM_WIDTH", "256");
    CHECK(ratioKernelTeamWidth(8) == 256);
  }
  {
    ScopedEnvVar env("QMCPACK_SPLINE_TEAM_WIDTH", "2048");
    CHECK_THROWS_AS(ratioKernelTeamWidth(8), std::runtime_error);
  }
  {
    ScopedEnvVar env("QMCPACK_SPLINE_TEAM_WIDTH", "999999");
    CHECK_THROWS_AS(ratioKernelTeamWidth(8), std::runtime_error);
  }
}

} // namespace qmcplusplus
