#include "common/preset_io.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace xeniphs {

namespace {

bool FindJsonValueStart(const std::string& json, const char* key, size_t& outPos) {
    std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) {
        ++pos;
    }
    if (pos >= json.size()) return false;
    outPos = pos;
    return true;
}

bool ParseJsonFloat(const std::string& json, const char* key, float& outVal) {
    size_t pos = 0;
    if (!FindJsonValueStart(json, key, pos)) return false;
    const char* start = json.c_str() + pos;
    char* end = nullptr;
    float v = std::strtof(start, &end);
    if (end == start) return false;
    outVal = v;
    return true;
}

bool ParseJsonUint(const std::string& json, const char* key, uint32_t& outVal) {
    size_t pos = 0;
    if (!FindJsonValueStart(json, key, pos)) return false;
    const char* start = json.c_str() + pos;
    char* end = nullptr;
    unsigned long v = std::strtoul(start, &end, 10);
    if (end == start) return false;
    outVal = static_cast<uint32_t>(v);
    return true;
}

bool ParseJsonBool(const std::string& json, const char* key, bool& outVal) {
    size_t pos = 0;
    if (!FindJsonValueStart(json, key, pos)) return false;
    if (json.compare(pos, 4, "true") == 0) {
        outVal = true;
        return true;
    }
    if (json.compare(pos, 5, "false") == 0) {
        outVal = false;
        return true;
    }
    return false;
}

bool ParseJsonString(const std::string& json, const char* key, std::string& outVal) {
    size_t pos = 0;
    if (!FindJsonValueStart(json, key, pos)) return false;
    if (json[pos] != '"') return false;
    size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    outVal = json.substr(pos + 1, end - pos - 1);
    return true;
}

const char* PresetToStr(UpscalePreset p) {
    return (p == UpscalePreset::FastEasu) ? "FastEasu" : "GameDetailCnn";
}

const char* AaToStr(AntiAliasingMode a) {
    switch (a) {
    case AntiAliasingMode::Off: return "Off";
    case AntiAliasingMode::SmaaFast: return "SmaaFast";
    case AntiAliasingMode::SmaaUltraSafe:
    default: return "SmaaUltraSafe";
    }
}

const char* SplitToStr(SplitCompareMode s) {
    switch (s) {
    case SplitCompareMode::Bilinear: return "Bilinear";
    case SplitCompareMode::Nearest: return "Nearest";
    case SplitCompareMode::Off:
    default: return "Off";
    }
}

} // namespace

std::string SerializeConfigToJson(const UpscalerConfig& cfg) {
    const auto& t = cfg.tuning;
    char buf[2048]{};
    std::snprintf(buf, sizeof(buf),
        "{\n"
        "  \"preset\": \"%s\",\n"
        "  \"aaMode\": \"%s\",\n"
        "  \"sharpness\": %.4f,\n"
        "  \"rcasMaxLobe\": %.4f,\n"
        "  \"rcasHighContrastGuard\": %.4f,\n"
        "  \"rcasNoiseSuppression\": %.4f,\n"
        "  \"cnnResidualStrength\": %.4f,\n"
        "  \"cnnEasuBlendScale\": %.4f,\n"
        "  \"cnnTextGuardStrength\": %.4f,\n"
        "  \"cnnAntiRinging\": %.4f,\n"
        "  \"smaaOverride\": %s,\n"
        "  \"smaaThreshold\": %.4f,\n"
        "  \"smaaCornerRounding\": %.4f,\n"
        "  \"smaaMaxSearchSteps\": %u,\n"
        "  \"smaaMaxDiagSteps\": %u,\n"
        "  \"smaaAaGuard\": %.4f,\n"
        "  \"smaaUiProtect\": %.4f,\n"
        "  \"bypassUpscaler\": %s,\n"
        "  \"splitMode\": \"%s\",\n"
        "  \"splitPosition\": %.4f\n"
        "}\n",
        PresetToStr(cfg.preset),
        AaToStr(cfg.aaMode),
        cfg.sharpness,
        t.rcasMaxLobe,
        t.rcasHighContrastGuard,
        t.rcasNoiseSuppression,
        t.cnnResidualStrength,
        t.cnnEasuBlendScale,
        t.cnnTextGuardStrength,
        t.cnnAntiRinging,
        t.smaaOverride ? "true" : "false",
        t.smaaThreshold,
        t.smaaCornerRounding,
        t.smaaMaxSearchSteps,
        t.smaaMaxDiagSteps,
        t.smaaAaGuard,
        t.smaaUiProtect,
        t.bypassUpscaler ? "true" : "false",
        SplitToStr(t.splitMode),
        t.splitPosition);
    return std::string(buf);
}

bool DeserializeConfigFromJson(const std::string& json, UpscalerConfig& ioCfg) {
    if (json.find('{') == std::string::npos || json.find('}') == std::string::npos) {
        return false;
    }

    bool anyParsed = false;
    std::string strVal;
    if (ParseJsonString(json, "preset", strVal)) {
        ioCfg.preset = (strVal == "FastEasu") ? UpscalePreset::FastEasu : UpscalePreset::GameDetailCnn;
        anyParsed = true;
    }
    if (ParseJsonString(json, "aaMode", strVal)) {
        if (strVal == "Off") ioCfg.aaMode = AntiAliasingMode::Off;
        else if (strVal == "SmaaFast") ioCfg.aaMode = AntiAliasingMode::SmaaFast;
        else ioCfg.aaMode = AntiAliasingMode::SmaaUltraSafe;
        anyParsed = true;
    }
    if (ParseJsonString(json, "splitMode", strVal)) {
        if (strVal == "Bilinear") ioCfg.tuning.splitMode = SplitCompareMode::Bilinear;
        else if (strVal == "Nearest") ioCfg.tuning.splitMode = SplitCompareMode::Nearest;
        else ioCfg.tuning.splitMode = SplitCompareMode::Off;
        anyParsed = true;
    }

    auto readF = [&](const char* key, float& dst, float lo, float hi) {
        float v = 0.0f;
        if (ParseJsonFloat(json, key, v)) {
            dst = std::clamp(v, lo, hi);
            anyParsed = true;
        }
    };
    auto readU = [&](const char* key, uint32_t& dst, uint32_t lo, uint32_t hi) {
        uint32_t v = 0;
        if (ParseJsonUint(json, key, v)) {
            dst = std::clamp(v, lo, hi);
            anyParsed = true;
        }
    };
    auto readB = [&](const char* key, bool& dst) {
        bool v = false;
        if (ParseJsonBool(json, key, v)) {
            dst = v;
            anyParsed = true;
        }
    };

    readF("sharpness", ioCfg.sharpness, 0.0f, 1.0f);
    readF("rcasMaxLobe", ioCfg.tuning.rcasMaxLobe, 0.05f, 0.25f);
    readF("rcasHighContrastGuard", ioCfg.tuning.rcasHighContrastGuard, 0.0f, 1.0f);
    readF("rcasNoiseSuppression", ioCfg.tuning.rcasNoiseSuppression, 0.0f, 1.0f);
    readF("cnnResidualStrength", ioCfg.tuning.cnnResidualStrength, 0.0f, 2.5f);
    readF("cnnEasuBlendScale", ioCfg.tuning.cnnEasuBlendScale, 0.0f, 2.0f);
    readF("cnnTextGuardStrength", ioCfg.tuning.cnnTextGuardStrength, 0.0f, 1.0f);
    readF("cnnAntiRinging", ioCfg.tuning.cnnAntiRinging, 0.0f, 1.0f);
    readB("smaaOverride", ioCfg.tuning.smaaOverride);
    readF("smaaThreshold", ioCfg.tuning.smaaThreshold, 0.02f, 0.30f);
    readF("smaaCornerRounding", ioCfg.tuning.smaaCornerRounding, 0.0f, 1.0f);
    readU("smaaMaxSearchSteps", ioCfg.tuning.smaaMaxSearchSteps, 4u, 32u);
    readU("smaaMaxDiagSteps", ioCfg.tuning.smaaMaxDiagSteps, 0u, 16u);
    readF("smaaAaGuard", ioCfg.tuning.smaaAaGuard, 0.0f, 2.0f);
    readF("smaaUiProtect", ioCfg.tuning.smaaUiProtect, 0.0f, 1.0f);
    readB("bypassUpscaler", ioCfg.tuning.bypassUpscaler);
    readF("splitPosition", ioCfg.tuning.splitPosition, 0.05f, 0.95f);

    return anyParsed;
}

bool SaveConfigJsonFile(const std::wstring& path, const UpscalerConfig& cfg) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    const std::string data = SerializeConfigToJson(cfg);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    return ofs.good();
}

bool LoadConfigJsonFile(const std::wstring& path, UpscalerConfig& ioCfg) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return DeserializeConfigFromJson(ss.str(), ioCfg);
}

} // namespace xeniphs
