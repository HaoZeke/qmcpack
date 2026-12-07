//////////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the University of Illinois/NCSA Open Source License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2026 QMCPACK developers.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef QMCPLUSPLUS_BSPLINE_FOOTPRINT_REPORT_HPP
#define QMCPLUSPLUS_BSPLINE_FOOTPRINT_REPORT_HPP

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>

#include "spline2/MultiBsplineBase.hpp"

namespace qmcplusplus
{

enum class BsplinePlacementPolicy
{
  Replicated,
  SharedRanks,
  DistributedRanks,
  Offload
};

inline const char* toString(BsplinePlacementPolicy policy)
{
  switch (policy)
  {
  case BsplinePlacementPolicy::Replicated:
    return "replicated";
  case BsplinePlacementPolicy::SharedRanks:
    return "shared_ranks";
  case BsplinePlacementPolicy::DistributedRanks:
    return "distributed_ranks";
  case BsplinePlacementPolicy::Offload:
    return "offload";
  }
  return "replicated";
}

inline BsplinePlacementPolicy classifyBsplinePlacementPolicy(int distributed_ranks,
                                                             int host_shared_ranks,
                                                             bool use_offload,
                                                             int device_shared_ranks = 1)
{
  if (distributed_ranks > 1)
    return BsplinePlacementPolicy::DistributedRanks;
  if (host_shared_ranks > 1 || (use_offload && device_shared_ranks > 1))
    return BsplinePlacementPolicy::SharedRanks;
  if (use_offload)
    return BsplinePlacementPolicy::Offload;
  return BsplinePlacementPolicy::Replicated;
}

struct BsplineFootprintReport
{
  int mx                        = 0;
  int my                        = 0;
  int mz                        = 0;
  size_t num_splines            = 0;
  size_t num_splines_padded     = 0;
  size_t num_blocks             = 0;
  size_t bytes                  = 0;
  BsplinePlacementPolicy policy = BsplinePlacementPolicy::Replicated;
  int distributed_ranks         = 1;
  int host_shared_ranks         = 1;
  int device_shared_ranks       = 1;
  bool use_offload              = false;

  std::string format() const
  {
    std::ostringstream oss;
    oss << "BSPLINE_FOOTPRINT"
        << " grid=" << mx << "x" << my << "x" << mz
        << " n_orb=" << num_splines
        << " n_orb_padded=" << num_splines_padded
        << " blocks=" << num_blocks
        << " bytes=" << bytes
        << " mb=" << std::fixed << std::setprecision(3) << (static_cast<double>(bytes) / static_cast<double>(1 << 20))
        << " policy=" << toString(policy)
        << " offload=" << (use_offload ? "true" : "false")
        << " distributed_ranks=" << distributed_ranks
        << " host_shared_ranks=" << host_shared_ranks
        << " device_shared_ranks=" << device_shared_ranks;
    return oss.str();
  }
};

template<typename T>
BsplineFootprintReport makeBsplineFootprintReport(const MultiBsplineBase<T>& splines,
                                                  int distributed_ranks   = 1,
                                                  int host_shared_ranks   = 1,
                                                  bool use_offload        = false,
                                                  int device_shared_ranks = 1)
{
  BsplineFootprintReport report;
  report.num_blocks          = splines.getNumBlocks();
  report.num_splines         = splines.num_splines();
  report.num_splines_padded  = splines.num_splines_padded();
  report.bytes               = splines.sizeInByte();
  report.distributed_ranks   = distributed_ranks;
  report.host_shared_ranks   = host_shared_ranks;
  report.device_shared_ranks = device_shared_ranks;
  report.use_offload         = use_offload;
  report.policy = classifyBsplinePlacementPolicy(distributed_ranks, host_shared_ranks, use_offload, device_shared_ranks);

  if (report.num_blocks > 0)
  {
    const auto& block0 = splines.getBlock(0);
    report.mx          = block0.x_grid.num;
    report.my          = block0.y_grid.num;
    report.mz          = block0.z_grid.num;
  }

  return report;
}

} // namespace qmcplusplus

#endif
