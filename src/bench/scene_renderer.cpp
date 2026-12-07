#include "bench/scene_renderer.h"
#include "kShaderBenchVs.h"
#include "kShaderBenchPs.h"

#include <wincodec.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

namespace {

struct alignas(16) BenchCB {
    uint32_t width;
    uint32_t height;
    uint32_t frameIdx;
    uint32_t scenarioId;
};

D2D1_COLOR_F HexColor(uint32_t rgb, float a = 1.0f) {
    return D2D1::ColorF(
        static_cast<float>((rgb >> 16) & 0xFF) / 255.0f,
        static_cast<float>((rgb >> 8) & 0xFF) / 255.0f,
        static_cast<float>(rgb & 0xFF) / 255.0f,
        a);
}

struct LetterLineSpec {
    const char* id;
    uint32_t fontPx;
    float y;
    float h;
    const wchar_t* wtext;
    const char* text;
};

constexpr LetterLineSpec kDarkLines[] = {
    {"dark_10px", 10, 82.0f,  26.0f, L"10PX UI CAPTION: Crisp subpixel clarity without ringing", "10PX UI CAPTION: Crisp subpixel clarity without ringing"},
    {"dark_12px", 12, 124.0f, 34.0f, L"12PX BODY: The quick brown fox jumps over 42 lazy dogs", "12PX BODY: The quick brown fox jumps over 42 lazy dogs"},
    {"dark_16px", 16, 174.0f, 40.0f, L"16PX LABEL: Dual GPU Iris Xe 96 EU Offload Pipeline", "16PX LABEL: Dual GPU Iris Xe 96 EU Offload Pipeline"},
    {"dark_24px", 24, 232.0f, 52.0f, L"24PX HEADER: Sharp Letters 1080p", "24PX HEADER: Sharp Letters 1080p"},
    {"dark_36px", 36, 304.0f, 70.0f, L"36PX TITLE: XENIPHS UPSCALER", "36PX TITLE: XENIPHS UPSCALER"},
};

constexpr LetterLineSpec kLightLines[] = {
    {"light_10px", 10, 582.0f, 26.0f, L"10PX LIGHT: Contrast adaptive sharpening preserves thin stems", "10PX LIGHT: Contrast adaptive sharpening preserves thin stems"},
    {"light_12px", 12, 624.0f, 34.0f, L"12PX LIGHT: Pack my box with five dozen liquor jugs", "12PX LIGHT: Pack my box with five dozen liquor jugs"},
    {"light_16px", 16, 674.0f, 40.0f, L"16PX LIGHT: Zero haloing on dark ink over bright paper", "16PX LIGHT: Zero haloing on dark ink over bright paper"},
    {"light_24px", 24, 732.0f, 52.0f, L"24PX LIGHT: Clean Edge Reconstruction", "24PX LIGHT: Clean Edge Reconstruction"},
    {"light_36px", 36, 804.0f, 70.0f, L"36PX LIGHT: CLEAR TEXT", "36PX LIGHT: CLEAR TEXT"},
};

constexpr const wchar_t* kNumGrid[5][4] = {
    {L"1920.0", L"0.9412", L"+12.50%", L"-4.25"},
    {L"1280.0", L"0.9588", L"+60.00%", L"-0.87"},
    {L"1080.0", L"0.9735", L"+99.95%", L"-9.12"},
    {L"0720.0", L"0.9124", L"+01.50%", L"-3.04"},
    {L"0060.0", L"0.9840", L"+16.67%", L"-7.89"},
};

constexpr const char* kNumGridAscii[5][4] = {
    {"1920.0", "0.9412", "+12.50%", "-4.25"},
    {"1280.0", "0.9588", "+60.00%", "-0.87"},
    {"1080.0", "0.9735", "+99.95%", "-9.12"},
    {"0720.0", "0.9124", "+01.50%", "-3.04"},
    {"0060.0", "0.9840", "+16.67%", "-7.89"},
};

} // namespace

bool SaveBgraPngWic(const std::string& path, uint32_t width, uint32_t height, const uint8_t* bgraData) {
    if (!bgraData || width == 0 || height == 0) return false;

    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    ComPtr<IWICImagingFactory> wic;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic)))) {
        return false;
    }

    ComPtr<IWICStream> stream;
    if (FAILED(wic->CreateStream(&stream))) return false;
    const std::wstring wpath = Utf8ToWide(path);
    if (FAILED(stream->InitializeFromFilename(wpath.c_str(), GENERIC_WRITE))) return false;

    ComPtr<IWICBitmapEncoder> encoder;
    if (FAILED(wic->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder))) return false;
    if (FAILED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache))) return false;

    ComPtr<IWICBitmapFrameEncode> frame;
    if (FAILED(encoder->CreateNewFrame(&frame, nullptr))) return false;
    if (FAILED(frame->Initialize(nullptr))) return false;
    if (FAILED(frame->SetSize(width, height))) return false;

    WICPixelFormatGUID pf = GUID_WICPixelFormat32bppBGRA;
    if (FAILED(frame->SetPixelFormat(&pf))) return false;

    const UINT stride = width * 4;
    const UINT bufSize = stride * height;
    if (FAILED(frame->WritePixels(height, stride, bufSize, const_cast<BYTE*>(bgraData)))) return false;
    if (FAILED(frame->Commit())) return false;
    if (FAILED(encoder->Commit())) return false;
    return true;
}

SceneRenderer::~SceneRenderer() {
    Shutdown();
}

uint32_t SceneRenderer::ScenarioForFrame(uint32_t frameIdx, uint32_t totalFrames) {
    if (totalFrames < 6) return frameIdx % 6;
    const uint32_t bucket = totalFrames / 6;
    uint32_t s = frameIdx / bucket;
    return std::min<uint32_t>(s, 5u);
}

const char* SceneRenderer::ScenarioName(uint32_t scenarioId) {
    switch (scenarioId) {
    case 0: return "Motion";
    case 1: return "3D_Shapes";
    case 2: return "Letters";
    case 3: return "Numbers";
    case 4: return "Distant_Detail";
    case 5: return "Aliasing_Stress";
    default: return "Unknown";
    }
}

std::vector<OcrCropGT> SceneRenderer::GetOcrGroundTruthForFrame(uint32_t frameIdx, uint32_t totalFrames) {
    std::vector<OcrCropGT> crops;
    const uint32_t scenario = ScenarioForFrame(frameIdx, totalFrames);
    if (scenario == 2) {
        for (const auto& l : kDarkLines) {
            if (l.fontPx >= 12) {
                crops.push_back({l.id, "letters", l.fontPx, 52, static_cast<uint32_t>(l.y) - 4, 1040, static_cast<uint32_t>(l.h) + 8, l.text});
            }
        }
        for (const auto& l : kLightLines) {
            if (l.fontPx >= 12) {
                crops.push_back({l.id, "letters", l.fontPx, 52, static_cast<uint32_t>(l.y) - 4, 1040, static_cast<uint32_t>(l.h) + 8, l.text});
            }
        }
    } else if (scenario == 3) {
        char buf[64]{};
        std::snprintf(buf, sizeof(buf), "FRAME %04u", frameIdx);
        crops.push_back({"hud_frame", "numbers", 28, 60, 56, 360, 64, buf});

        const double sec = static_cast<double>(frameIdx) / 60.0;
        const int mins = static_cast<int>(sec) / 60;
        const double rem = sec - mins * 60.0;
        std::snprintf(buf, sizeof(buf), "TIME %02d:%06.3f", mins, rem);
        crops.push_back({"hud_time", "numbers", 28, 460, 56, 440, 64, buf});
        crops.push_back({"hud_fps", "numbers", 28, 950, 56, 360, 64, "60.00 FPS"});
        crops.push_back({"hud_ms", "numbers", 28, 1340, 56, 360, 64, "16.67 MS"});

        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 4; ++c) {
                char id[32]{};
                std::snprintf(id, sizeof(id), "grid_r%d_c%d", r, c);
                uint32_t gx = 78 + static_cast<uint32_t>(c) * 230;
                uint32_t gy = 256 + static_cast<uint32_t>(r) * 140;
                crops.push_back({id, "numbers", 22, gx, gy, 196, 72, kNumGridAscii[r][c]});
            }
        }
    }
    return crops;
}

bool SceneRenderer::Init(IDXGIAdapter1* adapter, uint32_t width, uint32_t height, bool createNtShared) {
    Shutdown();
    if (!adapter || width == 0 || height == 0) return false;
    width_ = width;
    height_ = height;

    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    D3D_FEATURE_LEVEL outFl{};
    if (!HrOk(D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, &fl, 1,
        D3D11_SDK_VERSION, &d3d11Device_, &outFl, &d3d11Ctx_), "SceneD3D11CreateDevice")) {
        return false;
    }

    D3D11_TEXTURE2D_DESC td{};
    td.Width = width_;
    td.Height = height_;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    if (createNtShared) {
        td.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    }
    if (!HrOk(d3d11Device_->CreateTexture2D(&td, nullptr, &rtTex_), "SceneCreateRT")) return false;

    if (createNtShared) {
        ComPtr<IDXGIResource1> res1;
        if (!HrOk(rtTex_.As(&res1), "SceneAsIDXGIResource1")) return false;
        if (!HrOk(res1->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
            nullptr, &sharedNtHandle_), "SceneCreateSharedHandle")) {
            return false;
        }
    }

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.MiscFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (!HrOk(d3d11Device_->CreateTexture2D(&sd, nullptr, &stagingTex_), "SceneCreateStaging")) return false;

    if (!HrOk(d3d11Device_->CreateRenderTargetView(rtTex_.Get(), nullptr, &rtv_), "SceneCreateRTV")) return false;

    // Shaders & CB
    if (!HrOk(d3d11Device_->CreateVertexShader(kShaderBenchVs, kShaderBenchVs_size, nullptr, &vs_), "SceneVS")) return false;
    if (!HrOk(d3d11Device_->CreatePixelShader(kShaderBenchPs, kShaderBenchPs_size, nullptr, &ps_), "ScenePS")) return false;

    D3D11_BUFFER_DESC cbd{};
    cbd.ByteWidth = sizeof(BenchCB);
    cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (!HrOk(d3d11Device_->CreateBuffer(&cbd, nullptr, &cb_), "SceneCB")) return false;

    // D2D1 + DirectWrite
    if (!HrOk(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, IID_PPV_ARGS(&d2dFactory_)), "D2D1CreateFactory")) return false;
    ComPtr<IDXGIDevice> dxgiDev;
    if (!HrOk(d3d11Device_.As(&dxgiDev), "SceneAsDXGIDevice")) return false;
    if (!HrOk(d2dFactory_->CreateDevice(dxgiDev.Get(), &d2dDevice_), "D2DCreateDevice")) return false;
    if (!HrOk(d2dDevice_->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, &d2dCtx_), "D2DCreateCtx")) return false;

    ComPtr<IDXGISurface> surface;
    if (!HrOk(rtTex_.As(&surface), "SceneAsDXGISurface")) return false;
    D2D1_BITMAP_PROPERTIES1 bp = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
        96.0f, 96.0f);
    if (!HrOk(d2dCtx_->CreateBitmapFromDxgiSurface(surface.Get(), &bp, &d2dTargetBitmap_), "D2DBitmapFromSurface")) return false;
    d2dCtx_->SetTarget(d2dTargetBitmap_.Get());
    d2dCtx_->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
    if (!HrOk(d2dCtx_->CreateSolidColorBrush(D2D1::ColorF(1, 1, 1, 1), &brush_), "D2DBrush")) return false;

    if (!HrOk(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
        reinterpret_cast<IUnknown**>(dwrite_.GetAddressOf())), "DWriteFactory")) {
        return false;
    }

    auto makeFmt = [&](const wchar_t* family, DWRITE_FONT_WEIGHT weight, float px, ComPtr<IDWriteTextFormat>& outFmt) {
        return HrOk(dwrite_->CreateTextFormat(family, nullptr, weight, DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL, px, L"en-US", &outFmt), "CreateTextFormat");
    };

    if (!makeFmt(L"Verdana",  DWRITE_FONT_WEIGHT_NORMAL,    10.0f, fmt10_)) return false;
    if (!makeFmt(L"Verdana",  DWRITE_FONT_WEIGHT_NORMAL,    12.0f, fmt12_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 16.0f, fmt16_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 24.0f, fmt24_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD,      36.0f, fmt36_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_NORMAL,    18.0f, fmtPara_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD,      28.0f, fmtMono28_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 22.0f, fmtMono22_)) return false;
    if (!makeFmt(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 14.0f, fmtMono14_)) return false;

    auto fmtForPx = [&](uint32_t px) -> IDWriteTextFormat* {
        if (px <= 10) return fmt10_.Get();
        if (px <= 12) return fmt12_.Get();
        if (px <= 16) return fmt16_.Get();
        if (px <= 24) return fmt24_.Get();
        return fmt36_.Get();
    };
    for (const auto& l : kDarkLines) {
        ComPtr<IDWriteTextLayout> lay;
        if (FAILED(dwrite_->CreateTextLayout(l.wtext, static_cast<UINT32>(wcslen(l.wtext)), fmtForPx(l.fontPx), 1030.0f, l.h + 12.0f, &lay))) return false;
        darkLayouts_.push_back(lay);
    }
    for (const auto& l : kLightLines) {
        ComPtr<IDWriteTextLayout> lay;
        if (FAILED(dwrite_->CreateTextLayout(l.wtext, static_cast<UINT32>(wcslen(l.wtext)), fmtForPx(l.fontPx), 1030.0f, l.h + 12.0f, &lay))) return false;
        lightLayouts_.push_back(lay);
    }
    const wchar_t* paraLines[] = {
        L"XENIPHS V2 SCROLLING TEXT BENCHMARK",
        L"Edge-directed 12-tap EASU reconstructs diagonal glyph",
        L"strokes cleanly without staircase aliasing or smear.",
        L"Contrast-adaptive RCAS sharpens thin stems and serifs",
        L"while strict neighborhood clamping suppresses haloing.",
        L"Dual-GPU offload renders source frames on GTX 1650",
        L"and runs FP16 compute upscaling on Intel Iris Xe 96 EU.",
        L"Locked 60 Hz frame pacing guarantees smooth scrolling",
        L"paragraphs at 1920x1080 with zero frames above 20 ms.",
        L"Verify legibility at 10px, 12px, 16px, 24px, and 36px.",
    };
    for (const wchar_t* pl : paraLines) {
        ComPtr<IDWriteTextLayout> lay;
        if (FAILED(dwrite_->CreateTextLayout(pl, static_cast<UINT32>(wcslen(pl)), fmtPara_.Get(), 682.0f, 36.0f, &lay))) return false;
        paraLayouts_.push_back(lay);
    }
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 4; ++c) {
            const wchar_t* s = kNumGrid[r][c];
            if (FAILED(dwrite_->CreateTextLayout(s, static_cast<UINT32>(wcslen(s)), fmtMono22_.Get(), 188.0f, 50.0f, &gridLayouts_[r][c]))) return false;
        }
    }
    if (FAILED(dwrite_->CreateTextLayout(L"60.00 FPS", 9, fmtMono28_.Get(), 334.0f, 52.0f, &fpsLayout_))) return false;
    if (FAILED(dwrite_->CreateTextLayout(L"16.67 MS", 8, fmtMono28_.Get(), 364.0f, 52.0f, &msLayout_))) return false;
    if (FAILED(dwrite_->CreateTextLayout(L"DIAL A (FAST)", 13, fmtMono22_.Get(), 240.0f, 36.0f, &dialALayout_))) return false;
    if (FAILED(dwrite_->CreateTextLayout(L"DIAL B (FINE)", 13, fmtMono22_.Get(), 240.0f, 36.0f, &dialBLayout_))) return false;

    return true;
}

void SceneRenderer::Shutdown() {
    if (sharedNtHandle_) {
        CloseHandle(sharedNtHandle_);
        sharedNtHandle_ = nullptr;
    }
    dialBLayout_.Reset();
    dialALayout_.Reset();
    msLayout_.Reset();
    fpsLayout_.Reset();
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 4; ++c)
            gridLayouts_[r][c].Reset();
    paraLayouts_.clear();
    lightLayouts_.clear();
    darkLayouts_.clear();
    fmtMono14_.Reset();
    fmtMono22_.Reset();
    fmtMono28_.Reset();
    fmtPara_.Reset();
    fmt36_.Reset();
    fmt24_.Reset();
    fmt16_.Reset();
    fmt12_.Reset();
    fmt10_.Reset();
    dwrite_.Reset();
    brush_.Reset();
    d2dTargetBitmap_.Reset();
    d2dCtx_.Reset();
    d2dDevice_.Reset();
    d2dFactory_.Reset();
    cb_.Reset();
    ps_.Reset();
    vs_.Reset();
    rtv_.Reset();
    stagingTex_.Reset();
    rtTex_.Reset();
    d3d11Ctx_.Reset();
    d3d11Device_.Reset();
}

bool SceneRenderer::RenderShaderScenario(uint32_t frameIdx, uint32_t scenarioId) {
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(d3d11Ctx_->Map(cb_.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return false;
    auto* cb = reinterpret_cast<BenchCB*>(ms.pData);
    cb->width = width_;
    cb->height = height_;
    cb->frameIdx = frameIdx;
    cb->scenarioId = scenarioId;
    d3d11Ctx_->Unmap(cb_.Get(), 0);

    D3D11_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(width_), static_cast<float>(height_), 0.0f, 1.0f};
    ID3D11RenderTargetView* rtvs[] = {rtv_.Get()};
    ID3D11Buffer* cbs[] = {cb_.Get()};
    d3d11Ctx_->OMSetRenderTargets(1, rtvs, nullptr);
    d3d11Ctx_->RSSetViewports(1, &vp);
    d3d11Ctx_->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    d3d11Ctx_->IASetInputLayout(nullptr);
    d3d11Ctx_->VSSetShader(vs_.Get(), nullptr, 0);
    d3d11Ctx_->PSSetShader(ps_.Get(), nullptr, 0);
    d3d11Ctx_->PSSetConstantBuffers(0, 1, cbs);
    d3d11Ctx_->Draw(3, 0);
    d3d11Ctx_->OMSetRenderTargets(0, nullptr, nullptr);
    return true;
}

bool SceneRenderer::RenderLettersScenario(uint32_t localFrame) {
    d2dCtx_->BeginDraw();
    d2dCtx_->SetTransform(D2D1::Matrix3x2F::Scale(
        static_cast<float>(width_) / 1920.0f,
        static_cast<float>(height_) / 1080.0f));
    d2dCtx_->Clear(HexColor(0x0E1218));

    // Dark panel (top-left)
    brush_->SetColor(HexColor(0x161B24));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(36, 30, 1116, 516), 12, 12), brush_.Get());

    // Light panel (bottom-left)
    brush_->SetColor(HexColor(0xF3F6FA));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(36, 540, 1116, 1044), 12, 12), brush_.Get());

    brush_->SetColor(HexColor(0xF2F6FC));
    for (size_t i = 0; i < std::size(kDarkLines); ++i) {
        d2dCtx_->DrawTextLayout(D2D1::Point2F(60.0f, kDarkLines[i].y), darkLayouts_[i].Get(), brush_.Get());
    }

    brush_->SetColor(HexColor(0x141820));
    for (size_t i = 0; i < std::size(kLightLines); ++i) {
        d2dCtx_->DrawTextLayout(D2D1::Point2F(60.0f, kLightLines[i].y), lightLayouts_[i].Get(), brush_.Get());
    }

    // Right panel: smoothly scrolling paragraph
    D2D1_RECT_F scrollPanel = D2D1::RectF(1148, 30, 1884, 1044);
    brush_->SetColor(HexColor(0x181E29));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(scrollPanel, 12, 12), brush_.Get());

    d2dCtx_->PushAxisAlignedClip(D2D1::RectF(1164, 48, 1868, 1026), D2D1_ANTIALIAS_MODE_ALIASED);
    const float scrollY = std::fmod(static_cast<float>(localFrame) * 1.6f, 640.0f);
    for (int rep = 0; rep < 3; ++rep) {
        for (size_t i = 0; i < paraLayouts_.size(); ++i) {
            float y = 60.0f + static_cast<float>(rep * 420 + static_cast<int>(i) * 38) - scrollY;
            brush_->SetColor(i == 0 ? HexColor(0x5EEAD4) : HexColor(0xE2E8F0));
            d2dCtx_->DrawTextLayout(D2D1::Point2F(1176.0f, y), paraLayouts_[i].Get(), brush_.Get());
        }
    }
    d2dCtx_->PopAxisAlignedClip();

    return SUCCEEDED(d2dCtx_->EndDraw());
}

bool SceneRenderer::RenderNumbersScenario(uint32_t localFrame, uint32_t globalFrame) {
    d2dCtx_->BeginDraw();
    d2dCtx_->SetTransform(D2D1::Matrix3x2F::Scale(
        static_cast<float>(width_) / 1920.0f,
        static_cast<float>(height_) / 1080.0f));
    d2dCtx_->Clear(HexColor(0x0D1117));

    // Top 60 Hz ticking HUD bar
    brush_->SetColor(HexColor(0x161D28));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(40, 36, 1880, 148), 12, 12), brush_.Get());

    wchar_t hudBuf[64]{};
    brush_->SetColor(HexColor(0xF8FAFC));
    std::swprintf(hudBuf, 64, L"FRAME %04u", globalFrame);
    d2dCtx_->DrawTextW(hudBuf, static_cast<UINT32>(wcslen(hudBuf)), fmtMono28_.Get(), D2D1::RectF(76, 68, 430, 120), brush_.Get());

    const double sec = static_cast<double>(globalFrame) / 60.0;
    const int mins = static_cast<int>(sec) / 60;
    const double rem = sec - mins * 60.0;
    std::swprintf(hudBuf, 64, L"TIME %02d:%06.3f", mins, rem);
    d2dCtx_->DrawTextW(hudBuf, static_cast<UINT32>(wcslen(hudBuf)), fmtMono28_.Get(), D2D1::RectF(476, 68, 910, 120), brush_.Get());

    brush_->SetColor(HexColor(0x4ADE80));
    d2dCtx_->DrawTextLayout(D2D1::Point2F(966, 68), fpsLayout_.Get(), brush_.Get());
    brush_->SetColor(HexColor(0x38BDF8));
    d2dCtx_->DrawTextLayout(D2D1::Point2F(1356, 68), msLayout_.Get(), brush_.Get());

    // Tabular 5x4 numeric grid (bottom-left)
    brush_->SetColor(HexColor(0x161D28));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(40, 184, 1040, 1036), 12, 12), brush_.Get());

    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 4; ++c) {
            float x = 70.0f + static_cast<float>(c) * 230.0f;
            float y = 240.0f + static_cast<float>(r) * 140.0f;
            brush_->SetColor(HexColor(0x1E2736));
            d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(x, y, x + 212.0f, y + 104.0f), 8, 8), brush_.Get());
            brush_->SetColor(HexColor(0xF1F5F9));
            d2dCtx_->DrawTextLayout(D2D1::Point2F(x + 18.0f, y + 34.0f), gridLayouts_[r][c].Get(), brush_.Get());
        }
    }

    // Precision analog dials (bottom-right)
    brush_->SetColor(HexColor(0x161D28));
    d2dCtx_->FillRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(1076, 184, 1880, 1036), 12, 12), brush_.Get());

    auto drawDial = [&](float cx, float cy, float radius, float angleRad, const wchar_t* label) {
        brush_->SetColor(HexColor(0x232E40));
        d2dCtx_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), radius, radius), brush_.Get());
        brush_->SetColor(HexColor(0x94A3B8));
        d2dCtx_->DrawEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), radius, radius), brush_.Get(), 2.5f);

        for (int i = 0; i < 60; ++i) {
            const float a = static_cast<float>(i) * (6.2831853f / 60.0f) - 1.5707963f;
            const bool major = (i % 5 == 0);
            const float r0 = radius - (major ? 22.0f : 11.0f);
            const float r1 = radius - 3.0f;
            brush_->SetColor(major ? HexColor(0xF8FAFC) : HexColor(0x64748B));
            d2dCtx_->DrawLine(
                D2D1::Point2F(cx + std::cos(a) * r0, cy + std::sin(a) * r0),
                D2D1::Point2F(cx + std::cos(a) * r1, cy + std::sin(a) * r1),
                brush_.Get(), major ? 2.5f : 1.2f);
            if (major && (i % 10 == 0)) {
                wchar_t num[8]{};
                std::swprintf(num, 8, L"%d", i * 6);
                const float rt = radius - 44.0f;
                brush_->SetColor(HexColor(0xCBD5E1));
                d2dCtx_->DrawTextW(num, static_cast<UINT32>(wcslen(num)), fmtMono14_.Get(),
                    D2D1::RectF(cx + std::cos(a) * rt - 20.0f, cy + std::sin(a) * rt - 10.0f,
                                cx + std::cos(a) * rt + 20.0f, cy + std::sin(a) * rt + 10.0f),
                    brush_.Get());
            }
        }

        // Rotating needle
        brush_->SetColor(HexColor(0xF97316));
        d2dCtx_->DrawLine(
            D2D1::Point2F(cx, cy),
            D2D1::Point2F(cx + std::cos(angleRad) * (radius - 28.0f), cy + std::sin(angleRad) * (radius - 28.0f)),
            brush_.Get(), 4.0f);
        brush_->SetColor(HexColor(0xF8FAFC));
        d2dCtx_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), 8.0f, 8.0f), brush_.Get());
        d2dCtx_->DrawTextW(label, static_cast<UINT32>(wcslen(label)), fmtMono22_.Get(),
            D2D1::RectF(cx - 120.0f, cy + radius + 16.0f, cx + 120.0f, cy + radius + 52.0f), brush_.Get());
    };

    const float t = static_cast<float>(localFrame) / 60.0f;
    drawDial(1478.0f, 410.0f, 165.0f, t * 2.4f - 1.5707963f, L"DIAL A (FAST)");
    drawDial(1478.0f, 800.0f, 165.0f, t * 0.7f - 1.5707963f, L"DIAL B (FINE)");

    return SUCCEEDED(d2dCtx_->EndDraw());
}

bool SceneRenderer::RenderFrame(uint32_t frameIdx, uint32_t totalFrames) {
    const uint32_t bucket = std::max<uint32_t>(1, totalFrames / 6);
    const uint32_t scenario = ScenarioForFrame(frameIdx, totalFrames);
    const uint32_t localFrame = frameIdx - scenario * bucket;

    if (scenario == 2) {
        return RenderLettersScenario(localFrame);
    } else if (scenario == 3) {
        return RenderNumbersScenario(localFrame, frameIdx);
    } else {
        return RenderShaderScenario(frameIdx, scenario);
    }
}

bool SceneRenderer::SavePng(const std::string& path) {
    d3d11Ctx_->CopyResource(stagingTex_.Get(), rtTex_.Get());
    D3D11_MAPPED_SUBRESOURCE ms{};
    if (FAILED(d3d11Ctx_->Map(stagingTex_.Get(), 0, D3D11_MAP_READ, 0, &ms))) return false;

    std::vector<uint8_t> packed(static_cast<size_t>(width_) * height_ * 4);
    const auto* src = reinterpret_cast<const uint8_t*>(ms.pData);
    const size_t rowBytes = static_cast<size_t>(width_) * 4;
    for (uint32_t y = 0; y < height_; ++y) {
        std::memcpy(packed.data() + y * rowBytes, src + static_cast<size_t>(y) * ms.RowPitch, rowBytes);
    }
    d3d11Ctx_->Unmap(stagingTex_.Get(), 0);
    return SaveBgraPngWic(path, width_, height_, packed.data());
}

} // namespace xeniphs
