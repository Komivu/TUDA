// Standard base64 (RFC 4648, '+/' alphabet, '=' padding), as Python's
// base64.b64encode, which jax uses for the Mosaic body in backend_config.
#pragma once

#include <string>
#include <string_view>

namespace tuda::pack {

std::string Base64Encode(std::string_view bytes);

}  // namespace tuda::pack
