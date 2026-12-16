#pragma once
#include <filesystem>
#include <ibeamfit/result.h>
namespace ibeamfit::io {
/** Write a new directory of CSV sample, parameter, prediction and objective tables.
 * Never overwrites a result directory. The supplied provenance is saved verbatim. */
IBEAMLAB_API void write_result(const std::filesystem::path &, const ibeamfit::Result &,
                               std::string provenance = {});
} // namespace ibeamfit::io
