//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////

#include <catch2/catch_test_macros.hpp>

#include <string>

#include "spline2/BsplineFootprintReport.hpp"
#include "spline2/MultiBspline.hpp"

namespace qmcplusplus
{

namespace
{
template<typename T>
void verifyFootprintMatchesSizeInByte(int mx, int my, int mz, size_t n_orb, bc_code bc)
{
  Ugrid xyz_grid[3];
  xyz_grid[0].start = 0.0;
  xyz_grid[0].end   = 1.0;
  xyz_grid[0].num   = mx;
  xyz_grid[1].start = 0.0;
  xyz_grid[1].end   = 1.0;
  xyz_grid[1].num   = my;
  xyz_grid[2].start = 0.0;
  xyz_grid[2].end   = 1.0;
  xyz_grid[2].num   = mz;

  typename bspline_traits<T, 3>::BCType xyz_bc[3];
  for (int i = 0; i < 3; ++i)
  {
    xyz_bc[i].lCode = bc;
    xyz_bc[i].rCode = bc;
    xyz_bc[i].lVal  = static_cast<T>(0);
    xyz_bc[i].rVal  = static_cast<T>(0);
  }

  MultiBspline<T> multi_splines(xyz_grid, xyz_bc, n_orb);
  const auto report = makeBsplineFootprintReport(multi_splines, 1, 1, false, 1);

  CHECK(report.mx == mx);
  CHECK(report.my == my);
  CHECK(report.mz == mz);
  CHECK(report.num_blocks == multi_splines.getNumBlocks());
  CHECK(report.num_splines == multi_splines.num_splines());
  CHECK(report.num_splines_padded == multi_splines.num_splines_padded());
  CHECK(report.num_splines_padded >= report.num_splines);
  CHECK(report.bytes == multi_splines.sizeInByte());
  CHECK(report.bytes > 0);
  CHECK(report.policy == BsplinePlacementPolicy::Replicated);

  const std::string formatted = report.format();
  CHECK(formatted.find("BSPLINE_FOOTPRINT") == 0);
  CHECK(formatted.find("grid=" + std::to_string(mx) + "x" + std::to_string(my) + "x" + std::to_string(mz)) !=
        std::string::npos);
  CHECK(formatted.find("n_orb=" + std::to_string(report.num_splines)) != std::string::npos);
  CHECK(formatted.find("n_orb_padded=" + std::to_string(report.num_splines_padded)) != std::string::npos);
  CHECK(formatted.find("bytes=" + std::to_string(multi_splines.sizeInByte())) != std::string::npos);
  CHECK(formatted.find("policy=replicated") != std::string::npos);
}
} // namespace

TEST_CASE("BsplineFootprintReport matches MultiBsplineBase::sizeInByte", "[spline2]")
{
  verifyFootprintMatchesSizeInByte<float>(4, 6, 8, 5, PERIODIC);
  verifyFootprintMatchesSizeInByte<double>(4, 6, 8, 5, PERIODIC);
  verifyFootprintMatchesSizeInByte<float>(5, 7, 9, 13, NATURAL);
  verifyFootprintMatchesSizeInByte<double>(3, 5, 4, 17, ANTIPERIODIC);
}

TEST_CASE("BsplinePlacementPolicy classifies all four policies", "[spline2]")
{
  CHECK(classifyBsplinePlacementPolicy(1, 1, false, 1) == BsplinePlacementPolicy::Replicated);
  CHECK(std::string(toString(BsplinePlacementPolicy::Replicated)) == "replicated");

  CHECK(classifyBsplinePlacementPolicy(1, 4, false, 1) == BsplinePlacementPolicy::SharedRanks);
  CHECK(classifyBsplinePlacementPolicy(1, 1, true, 2) == BsplinePlacementPolicy::SharedRanks);
  CHECK(std::string(toString(BsplinePlacementPolicy::SharedRanks)) == "shared_ranks");

  CHECK(classifyBsplinePlacementPolicy(4, 1, false, 1) == BsplinePlacementPolicy::DistributedRanks);
  CHECK(classifyBsplinePlacementPolicy(4, 2, true, 2) == BsplinePlacementPolicy::DistributedRanks);
  CHECK(std::string(toString(BsplinePlacementPolicy::DistributedRanks)) == "distributed_ranks");

  CHECK(classifyBsplinePlacementPolicy(1, 1, true, 1) == BsplinePlacementPolicy::Offload);
  CHECK(std::string(toString(BsplinePlacementPolicy::Offload)) == "offload");
}

TEST_CASE("BsplineFootprintReport formats policy metadata cleanly", "[spline2]")
{
  Ugrid xyz_grid[3] = {{0.0, 1.0, 4, 0.0, 0.0}, {0.0, 1.0, 4, 0.0, 0.0}, {0.0, 1.0, 4, 0.0, 0.0}};
  typename bspline_traits<float, 3>::BCType xyz_bc[3];
  for (int i = 0; i < 3; ++i)
  {
    xyz_bc[i].lCode = PERIODIC;
    xyz_bc[i].rCode = PERIODIC;
    xyz_bc[i].lVal  = 0.0f;
    xyz_bc[i].rVal  = 0.0f;
  }

  MultiBspline<float> multi_splines(xyz_grid, xyz_bc, 8);
  const auto offload_report = makeBsplineFootprintReport(multi_splines, 1, 1, true, 1);
  CHECK(offload_report.policy == BsplinePlacementPolicy::Offload);
  CHECK(offload_report.bytes == multi_splines.sizeInByte());
  const auto text = offload_report.format();
  CHECK(text.find("policy=offload") != std::string::npos);
  CHECK(text.find("offload=true") != std::string::npos);

  const auto dist_report = makeBsplineFootprintReport(multi_splines, 2, 4, true, 2);
  CHECK(dist_report.policy == BsplinePlacementPolicy::DistributedRanks);
  CHECK(dist_report.format().find("policy=distributed_ranks") != std::string::npos);
  CHECK(dist_report.format().find("distributed_ranks=2") != std::string::npos);
  CHECK(dist_report.format().find("host_shared_ranks=4") != std::string::npos);
  CHECK(dist_report.format().find("device_shared_ranks=2") != std::string::npos);
}

} // namespace qmcplusplus
