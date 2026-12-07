#pragma once

#include "common/types.h"
#include <d3d11_4.h>
#include <d2d1_3.h>
#include <dwrite_3.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <string>
#include <vector>

namespace xeniphs {

struct OcrCropGT {
    std::string id;
    std::string category; // "letters" or "numbers"
    uint32_t fontPx = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    std::string expectedText;
};

class SceneRenderer {
public:
    SceneRenderer() = default;
    ~SceneRenderer();

    SceneRenderer(const SceneRenderer&) = delete;
    SceneRenderer& operator=(const SceneRenderer&) = delete;

    bool Init(IDXGIAdapter1* adapter, uint32_t width, uint32_t height, bool createNtShared);
    void Shutdown();

    bool RenderFrame(uint32_t frameIdx, uint32_t totalFrames);

    ID3D11Device* D3D11Device() const { return d3d11Device_.Get(); }
    ID3D11Texture2D* RenderTargetTex() const { return rtTex_.Get(); }
    HANDLE SharedNtHandle() const { return sharedNtHandle_; }

    // Saves the rendered target to a lossless PNG file via WIC (for evaluation / critic frames).
    bool SavePng(const std::string& path);

    // Returns expected ground-truth OCR crops in 1920x1080 coordinates for a given frameIdx.
    static std::vector<OcrCropGT> GetOcrGroundTruthForFrame(uint32_t frameIdx, uint32_t totalFrames);

    // Maps global frameIdx [0, totalFrames) -> scenarioId [0..5]:
    // Motion, 3D Shapes, Letters, Numbers, Distant Detail, Aliasing Stress.
    static uint32_t ScenarioForFrame(uint32_t frameIdx, uint32_t totalFrames);
    static const char* ScenarioName(uint32_t scenarioId);

private:
    bool RenderShaderScenario(uint32_t frameIdx, uint32_t scenarioId);
    bool RenderLettersScenario(uint32_t localFrame);
    bool RenderNumbersScenario(uint32_t localFrame, uint32_t globalFrame);

    uint32_t width_ = 1280;
    uint32_t height_ = 720;

    Microsoft::WRL::ComPtr<ID3D11Device> d3d11Device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> d3d11Ctx_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> rtTex_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> stagingTex_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv_;
    HANDLE sharedNtHandle_ = nullptr;

    // Shader pipeline for Scenarios 0 & 1
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vs_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> ps_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> cb_;

    // Direct2D / DirectWrite for Scenarios 2 & 3
    Microsoft::WRL::ComPtr<ID2D1Factory1> d2dFactory_;
    Microsoft::WRL::ComPtr<ID2D1Device> d2dDevice_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> d2dCtx_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> d2dTargetBitmap_;
    Microsoft::WRL::ComPtr<ID2D1SolidColorBrush> brush_;
    Microsoft::WRL::ComPtr<IDWriteFactory> dwrite_;

    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmt10_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmt12_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmt16_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmt24_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmt36_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtPara_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtMono28_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtMono22_;
    Microsoft::WRL::ComPtr<IDWriteTextFormat> fmtMono14_;

    // Pre-baked text layouts for zero per-frame CPU layout allocation
    std::vector<Microsoft::WRL::ComPtr<IDWriteTextLayout>> darkLayouts_;
    std::vector<Microsoft::WRL::ComPtr<IDWriteTextLayout>> lightLayouts_;
    std::vector<Microsoft::WRL::ComPtr<IDWriteTextLayout>> paraLayouts_;
    Microsoft::WRL::ComPtr<IDWriteTextLayout> gridLayouts_[5][4];
    Microsoft::WRL::ComPtr<IDWriteTextLayout> fpsLayout_;
    Microsoft::WRL::ComPtr<IDWriteTextLayout> msLayout_;
    Microsoft::WRL::ComPtr<IDWriteTextLayout> dialALayout_;
    Microsoft::WRL::ComPtr<IDWriteTextLayout> dialBLayout_;
};

bool SaveBgraPngWic(const std::string& path, uint32_t width, uint32_t height, const uint8_t* bgraData);

} // namespace xeniphs
