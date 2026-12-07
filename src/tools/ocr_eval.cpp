// Xeniphs V2 - WinRT Windows.Media.Ocr Evaluator
// Reads bench_gt.json + PNG frames, crops each ground-truth region (1:1 pixels + 16px border pad),
// runs Windows.Media.Ocr::OcrEngine, and reports normalized character accuracy.

#include "common/types.h"

#include <wincodec.h>
#include <wrl/client.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Globalization.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Media.Ocr.h>
#include <winrt/Windows.Storage.Streams.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace xeniphs;

namespace {

struct CropTask {
    uint32_t frame = 0;
    std::string scenario;
    std::string id;
    std::string category;
    uint32_t fontPx = 0;
    uint32_t x = 0, y = 0, w = 0, h = 0;
    std::string expected;
};

// Minimal deterministic parser for bench_gt.json produced by xeniphs_bench
std::vector<CropTask> ParseBenchGtJson(const std::string& jsonPath) {
    std::vector<CropTask> tasks;
    std::ifstream ifs(jsonPath);
    if (!ifs) return tasks;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    size_t pos = 0;
    while (true) {
        size_t fPos = text.find("\"frame\":", pos);
        if (fPos == std::string::npos) break;
        uint32_t frameIdx = static_cast<uint32_t>(std::strtoul(text.c_str() + fPos + 8, nullptr, 10));

        size_t nextFrame = text.find("\"frame\":", fPos + 8);
        std::string block = (nextFrame == std::string::npos)
            ? text.substr(fPos)
            : text.substr(fPos, nextFrame - fPos);

        std::string scenario;
        {
            size_t sPos = block.find("\"scenario\": \"");
            if (sPos != std::string::npos) {
                sPos += 13;
                size_t sEnd = block.find('"', sPos);
                if (sEnd != std::string::npos) scenario = block.substr(sPos, sEnd - sPos);
            }
        }

        size_t cPos = 0;
        while (true) {
            size_t idPos = block.find("\"id\": \"", cPos);
            if (idPos == std::string::npos) break;
            size_t lineEnd = block.find('}', idPos);
            if (lineEnd == std::string::npos) break;
            std::string item = block.substr(idPos, lineEnd - idPos + 1);

            auto extractStr = [&](const char* key) -> std::string {
                std::string k = std::string("\"") + key + "\": \"";
                size_t p = item.find(k);
                if (p == std::string::npos) return {};
                p += k.size();
                size_t e = item.find('"', p);
                return (e == std::string::npos) ? std::string{} : item.substr(p, e - p);
            };
            auto extractU32 = [&](const char* key) -> uint32_t {
                std::string k = std::string("\"") + key + "\": ";
                size_t p = item.find(k);
                if (p == std::string::npos) return 0;
                return static_cast<uint32_t>(std::strtoul(item.c_str() + p + k.size(), nullptr, 10));
            };

            CropTask t{};
            t.frame = frameIdx;
            t.scenario = scenario;
            t.id = extractStr("id");
            t.category = extractStr("category");
            t.fontPx = extractU32("font_px");
            t.expected = extractStr("expected");

            size_t rPos = item.find("\"rect\": [");
            if (rPos != std::string::npos) {
                rPos += 9;
                sscanf_s(item.c_str() + rPos, "%u, %u, %u, %u", &t.x, &t.y, &t.w, &t.h);
            }
            if (!t.id.empty() && t.w > 0 && t.h > 0) {
                tasks.push_back(std::move(t));
            }
            cPos = lineEnd + 1;
        }

        pos = (nextFrame == std::string::npos) ? text.size() : nextFrame;
    }
    return tasks;
}

bool LoadPngBgraWic(const std::string& path, uint32_t& outW, uint32_t& outH, std::vector<uint8_t>& outBgra) {
    ComPtr<IWICImagingFactory> wic;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic)))) {
        return false;
    }
    ComPtr<IWICBitmapDecoder> dec;
    const std::wstring wpath = Utf8ToWide(path);
    if (FAILED(wic->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec))) {
        return false;
    }
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(dec->GetFrame(0, &frame))) return false;
    if (FAILED(frame->GetSize(&outW, &outH))) return false;

    ComPtr<IWICFormatConverter> conv;
    if (FAILED(wic->CreateFormatConverter(&conv))) return false;
    if (FAILED(conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA,
        WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
        return false;
    }

    outBgra.resize(static_cast<size_t>(outW) * outH * 4);
    if (FAILED(conv->CopyPixels(nullptr, outW * 4, static_cast<UINT>(outBgra.size()), outBgra.data()))) {
        return false;
    }
    return true;
}

std::string NormalizeForOcrCompare(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool prevSpace = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!out.empty() && !prevSpace) {
                out.push_back(' ');
                prevSpace = true;
            }
        } else {
            out.push_back(static_cast<char>(std::toupper(c)));
            prevSpace = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

double CharAccuracy(const std::string& gtRaw, const std::string& predRaw) {
    const std::string a = NormalizeForOcrCompare(gtRaw);
    const std::string b = NormalizeForOcrCompare(predRaw);
    if (a.empty() && b.empty()) return 1.0;
    const size_t n = a.size(), m = b.size();
    const size_t maxLen = std::max(n, m);
    if (maxLen == 0) return 1.0;

    std::vector<size_t> prev(m + 1), curr(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        curr[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            curr[j] = std::min({prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(prev, curr);
    }
    const size_t dist = prev[m];
    return std::max(0.0, 1.0 - static_cast<double>(dist) / static_cast<double>(maxLen));
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n' || c == '\r') out += " ";
        else out += c;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    winrt::init_apartment(winrt::apartment_type::multi_threaded);

    std::string manifestPath;
    std::string imagesDir;
    std::string outJsonPath;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) manifestPath = argv[++i];
        else if (std::strcmp(argv[i], "--images-dir") == 0 && i + 1 < argc) imagesDir = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) outJsonPath = argv[++i];
    }
    if (manifestPath.empty() || imagesDir.empty() || outJsonPath.empty()) {
        std::fprintf(stderr, "Usage: xeniphs_ocr --manifest bench_gt.json --images-dir dir --out ocr.json\n");
        return 1;
    }

    // Create Windows.Media.Ocr engine (prefer en-US, fallback to user profile or first available language)
    winrt::Windows::Media::Ocr::OcrEngine engine{nullptr};
    try {
        winrt::Windows::Globalization::Language enUs(L"en-US");
        if (winrt::Windows::Media::Ocr::OcrEngine::IsLanguageSupported(enUs)) {
            engine = winrt::Windows::Media::Ocr::OcrEngine::TryCreateFromLanguage(enUs);
        }
        if (!engine) {
            engine = winrt::Windows::Media::Ocr::OcrEngine::TryCreateFromUserProfileLanguages();
        }
        if (!engine) {
            auto langs = winrt::Windows::Media::Ocr::OcrEngine::AvailableRecognizerLanguages();
            if (langs.Size() > 0) {
                engine = winrt::Windows::Media::Ocr::OcrEngine::TryCreateFromLanguage(langs.GetAt(0));
            }
        }
    } catch (...) {}

    if (!engine) {
        std::fprintf(stderr, "Failed to initialize Windows.Media.Ocr::OcrEngine\n");
        return 2;
    }

    const auto tasks = ParseBenchGtJson(manifestPath);
    if (tasks.empty()) {
        std::fprintf(stderr, "No OCR tasks found in %s\n", manifestPath.c_str());
        return 3;
    }

    uint32_t loadedFrame = UINT32_MAX;
    uint32_t imgW = 0, imgH = 0;
    std::vector<uint8_t> imgBgra;

    double sumLetters = 0.0; uint32_t cntLetters = 0;
    double sumNumbers = 0.0; uint32_t cntNumbers = 0;

    std::filesystem::path outP(outJsonPath);
    if (outP.has_parent_path()) std::filesystem::create_directories(outP.parent_path());
    FILE* fp = nullptr;
    if (fopen_s(&fp, outJsonPath.c_str(), "w") != 0 || !fp) return 4;

    std::fprintf(fp, "{\n  \"recognizer_lang\": \"%s\",\n  \"results\": [\n",
        WideToUtf8(engine.RecognizerLanguage().LanguageTag().c_str()).c_str());

    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto& t = tasks[i];
        if (t.frame != loadedFrame) {
            char imgPath[512]{};
            std::snprintf(imgPath, sizeof(imgPath), "%s/frame_%04u.png", imagesDir.c_str(), t.frame);
            if (!LoadPngBgraWic(imgPath, imgW, imgH, imgBgra)) {
                std::fprintf(stderr, "Failed to load %s\n", imgPath);
                std::fclose(fp);
                return 5;
            }
            loadedFrame = t.frame;
        }

        const uint32_t x0 = std::min(t.x, imgW);
        const uint32_t y0 = std::min(t.y, imgH);
        const uint32_t x1 = std::min(t.x + t.w, imgW);
        const uint32_t y1 = std::min(t.y + t.h, imgH);
        const uint32_t cw = (x1 > x0) ? (x1 - x0) : 1;
        const uint32_t ch = (y1 > y0) ? (y1 - y0) : 1;

        // 32px border padding with crop's top-left corner background color (strictly 1:1 pixels, no rescaling!)
        constexpr uint32_t pad = 32;
        const uint32_t pw = cw + pad * 2;
        const uint32_t ph = ch + pad * 2;
        const size_t bgIdx = (static_cast<size_t>(y0) * imgW + x0) * 4;
        const uint8_t bgB = imgBgra[bgIdx + 0];
        const uint8_t bgG = imgBgra[bgIdx + 1];
        const uint8_t bgR = imgBgra[bgIdx + 2];

        winrt::Windows::Storage::Streams::Buffer buf(pw * ph * 4);
        buf.Length(pw * ph * 4);
        uint8_t* dst = buf.data();
        for (uint32_t py = 0; py < ph; ++py) {
            for (uint32_t px = 0; px < pw; ++px) {
                const size_t di = (static_cast<size_t>(py) * pw + px) * 4;
                dst[di + 0] = bgB;
                dst[di + 1] = bgG;
                dst[di + 2] = bgR;
                dst[di + 3] = 255;
            }
        }
        for (uint32_t cy = 0; cy < ch; ++cy) {
            const uint8_t* srcRow = imgBgra.data() + (static_cast<size_t>(y0 + cy) * imgW + x0) * 4;
            uint8_t* dstRow = dst + (static_cast<size_t>(pad + cy) * pw + pad) * 4;
            std::memcpy(dstRow, srcRow, static_cast<size_t>(cw) * 4);
        }

        auto sb = winrt::Windows::Graphics::Imaging::SoftwareBitmap::CreateCopyFromBuffer(
            buf,
            winrt::Windows::Graphics::Imaging::BitmapPixelFormat::Bgra8,
            static_cast<int32_t>(pw),
            static_cast<int32_t>(ph),
            winrt::Windows::Graphics::Imaging::BitmapAlphaMode::Premultiplied);

        std::string recognized;
        try {
            auto res = engine.RecognizeAsync(sb).get();
            recognized = WideToUtf8(res.Text().c_str());
        } catch (...) {}

        const double acc = CharAccuracy(t.expected, recognized);
        if (t.category == "letters") {
            sumLetters += acc;
            ++cntLetters;
        } else {
            sumNumbers += acc;
            ++cntNumbers;
        }

        std::fprintf(fp,
            "    {\"frame\": %u, \"id\": \"%s\", \"category\": \"%s\", \"font_px\": %u, \"expected\": \"%s\", \"recognized\": \"%s\", \"accuracy\": %.4f}%s\n",
            t.frame, t.id.c_str(), t.category.c_str(), t.fontPx,
            EscapeJson(t.expected).c_str(), EscapeJson(recognized).c_str(), acc,
            (i + 1 < tasks.size()) ? "," : "");
    }

    const double lettersAcc = cntLetters ? (sumLetters / cntLetters) : 0.0;
    const double numbersAcc = cntNumbers ? (sumNumbers / cntNumbers) : 0.0;
    const double overallAcc = (cntLetters + cntNumbers)
        ? ((sumLetters + sumNumbers) / (cntLetters + cntNumbers))
        : 0.0;

    std::fprintf(fp,
        "  ],\n"
        "  \"summary\": {\n"
        "    \"letters_count\": %u,\n"
        "    \"letters_accuracy\": %.4f,\n"
        "    \"numbers_count\": %u,\n"
        "    \"numbers_accuracy\": %.4f,\n"
        "    \"overall_accuracy\": %.4f\n"
        "  }\n}\n",
        cntLetters, lettersAcc, cntNumbers, numbersAcc, overallAcc);
    std::fclose(fp);

    std::printf("OCR [%s]: Letters=%.2f%% (%u), Numbers=%.2f%% (%u), Overall=%.2f%%\n",
        imagesDir.c_str(), lettersAcc * 100.0, cntLetters, numbersAcc * 100.0, cntNumbers, overallAcc * 100.0);
    return 0;
}
