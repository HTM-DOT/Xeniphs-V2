#pragma once

#include "common/types.h"
#include <string>

namespace xeniphs {

std::string SerializeConfigToJson(const UpscalerConfig& cfg);
bool DeserializeConfigFromJson(const std::string& json, UpscalerConfig& ioCfg);

bool SaveConfigJsonFile(const std::wstring& path, const UpscalerConfig& cfg);
bool LoadConfigJsonFile(const std::wstring& path, UpscalerConfig& ioCfg);

} // namespace xeniphs
