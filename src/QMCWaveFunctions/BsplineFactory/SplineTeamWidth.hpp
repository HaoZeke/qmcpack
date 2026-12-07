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

#ifndef QMCPLUSPLUS_SPLINE_TEAM_WIDTH_HPP
#define QMCPLUSPLUS_SPLINE_TEAM_WIDTH_HPP

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qmcplusplus
{
inline constexpr int kMinSplineRatioTeamWidth = 32;
inline constexpr int kMaxSplineRatioTeamWidth = 1024;

/** Return the OpenMP target team width for determinant-ratio spline kernels.
 *
 * Automatically chooses the smallest power-of-two team width in
 * [kMinSplineRatioTeamWidth, kMaxSplineRatioTeamWidth] that covers
 * @p work_per_team. When @p override_str is non-null and non-empty, parses it
 * strictly as a base-10 integer in [1, kMaxSplineRatioTeamWidth] and throws
 * std::runtime_error for malformed or out-of-range overrides so unsupported
 * launch widths (such as 2048 or 999999) are rejected rather than passed to
 * thread_limit().
 */
inline int ratioKernelTeamWidth(size_t work_per_team, const char* override_str)
{
  int width = kMinSplineRatioTeamWidth;
  while (static_cast<size_t>(width) < work_per_team && width < kMaxSplineRatioTeamWidth)
    width *= 2;

  if (override_str == nullptr || override_str[0] == '\0')
    return width;

  const char* p = override_str;
  while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
    ++p;
  if (*p == '\0')
    throw std::runtime_error("Invalid QMCPACK_SPLINE_TEAM_WIDTH='" + std::string(override_str) +
                             "': expected an integer in [1, " + std::to_string(kMaxSplineRatioTeamWidth) + "]");

  errno       = 0;
  char* end   = nullptr;
  const long v = std::strtol(p, &end, 10);
  if (end == p || errno == ERANGE)
    throw std::runtime_error("Invalid QMCPACK_SPLINE_TEAM_WIDTH='" + std::string(override_str) +
                             "': expected an integer in [1, " + std::to_string(kMaxSplineRatioTeamWidth) + "]");

  while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
    ++end;
  if (*end != '\0')
    throw std::runtime_error("Invalid QMCPACK_SPLINE_TEAM_WIDTH='" + std::string(override_str) +
                             "': trailing characters; expected an integer in [1, " +
                             std::to_string(kMaxSplineRatioTeamWidth) + "]");

  if (v < 1 || v > kMaxSplineRatioTeamWidth)
    throw std::runtime_error("Invalid QMCPACK_SPLINE_TEAM_WIDTH=" + std::to_string(v) +
                             ": team width must be in [1, " + std::to_string(kMaxSplineRatioTeamWidth) + "]");

  return static_cast<int>(v);
}

inline int ratioKernelTeamWidth(size_t work_per_team)
{
  return ratioKernelTeamWidth(work_per_team, std::getenv("QMCPACK_SPLINE_TEAM_WIDTH"));
}

} // namespace qmcplusplus

#endif // QMCPLUSPLUS_SPLINE_TEAM_WIDTH_HPP
