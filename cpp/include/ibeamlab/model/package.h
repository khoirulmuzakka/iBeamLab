#pragma once
#include <filesystem>
#include <ibeamlab/model/metadata.h>

namespace ibeamlab::model {
/** @brief Scientific metadata and an embedded standalone ONNX graph.
 * Formats 1 (single graph) and 2 (optional CPU graph) are checksummed and little-endian.
 * Each stores only the active
 * directional schema. ONNX external tensor files are unsupported.
 */
class IBEAMLAB_API Package {
  public:
    ModelMetadata metadata;
    std::vector<std::byte> graph; ///< Default graph, including CUDA execution.
    std::vector<std::byte> cpu_tiled_graph; ///< Optional equivalent CPU-only graph.
    /** @brief Attach an equivalent standalone CPU graph; execution is checked at inference. */
    void set_cpu_tiled_graph(const std::filesystem::path &);
    /** @brief Check metadata and graph storage; graph execution is checked at inference. */
    void validate() const;
    /** @brief Serialize format 1 without a variant, otherwise format 2; refuse to overwrite an existing file. */
    void write(const std::filesystem::path &) const;
    /** @brief Read a package and validate its envelope, checksum and metadata. */
    static Package open(const std::filesystem::path &);
    /** @brief Read standalone ONNX bytes and associate the supplied scientific contract. */
    static Package from_onnx(const std::filesystem::path &, ModelMetadata);
};
} // namespace ibeamlab::model
