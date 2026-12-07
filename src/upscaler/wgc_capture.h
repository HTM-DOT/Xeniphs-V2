#pragma once

#include "common/types.h"
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <array>
#include <atomic>
#include <cstdint>

namespace xeniphs {

// Read-only check comparing current thread desktop name against active input desktop name.
bool IsRunningOnInputDesktop();

class WgcCapture {
public:
    static constexpr uint32_t kRingSize = 2;

    WgcCapture() = default;
    ~WgcCapture();

    WgcCapture(const WgcCapture&) = delete;
    WgcCapture& operator=(const WgcCapture&) = delete;

    bool Init(
        IDXGIAdapter1* adapter,
        ID3D12Device* d3d12Device,
        HWND targetHwnd,
        bool captureCursor);

    // Initializes the D3D11 device + NT-shared texture/fence ring without creating a WGC session.
    bool InitSharedRingOnly(
        IDXGIAdapter1* adapter,
        ID3D12Device* d3d12Device,
        uint32_t width,
        uint32_t height);

    void Shutdown();

    void SetCursorCaptureEnabled(bool allowOsCursorBake);
    bool IsCursorCaptureEnabled() const { return cursorEnabled_; }

    // Drains pending WGC frames, copies latest client area into shared ring slot.
    bool AcquireLatestFrame(
        uint32_t& outSlot,
        ID3D12Resource*& outD3d12Tex,
        uint32_t& outClientWidth,
        uint32_t& outClientHeight,
        uint64_t& outFenceValue,
        bool& outHasValidFrame,
        double& outCopyMs);

    // Copies cropBox from a caller-provided D3D11 texture (on the same D3D11 device) into the shared ring.
    bool CopyFromD3D11Texture(
        ID3D11Texture2D* srcTex,
        const D3D11_BOX& cropBox,
        uint32_t& outSlot,
        ID3D12Resource*& outD3d12Tex,
        uint64_t& outFenceValue,
        double& outCopyMs);

    ID3D11Device* D3D11Device() const { return d3d11Device_.Get(); }
    ID3D12Fence* SharedFence() const { return d3d12SharedFence_.Get(); }
    bool IsTargetClosed() const { return targetClosed_.load(std::memory_order_acquire); }

private:
    bool InitD3D11AndFence(IDXGIAdapter1* adapter, ID3D12Device* d3d12Device);
    bool RecreateRingTextures(uint32_t width, uint32_t height);

    HWND targetHwnd_ = nullptr;
    ID3D12Device* d3d12Device_ = nullptr; // non-owning
    bool cursorEnabled_ = true;

    Microsoft::WRL::ComPtr<ID3D11Device> d3d11Device_;
    Microsoft::WRL::ComPtr<ID3D11Device5> d3d11Device5_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> d3d11Ctx_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> d3d11Ctx4_;

    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice winrtDevice_{nullptr};
    winrt::Windows::Graphics::Capture::GraphicsCaptureItem captureItem_{nullptr};
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool framePool_{nullptr};
    winrt::Windows::Graphics::Capture::GraphicsCaptureSession session_{nullptr};
    winrt::event_token closedToken_{};
    std::atomic<bool> targetClosed_{false};

    int32_t poolWidth_ = 0;
    int32_t poolHeight_ = 0;

    std::array<Microsoft::WRL::ComPtr<ID3D11Texture2D>, kRingSize> d3d11Ring_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kRingSize> d3d12Ring_;
    uint32_t ringWidth_ = 0;
    uint32_t ringHeight_ = 0;
    uint32_t nextSlot_ = 0;
    uint32_t lastValidSlot_ = 0;
    bool hasValidFrame_ = false;

    Microsoft::WRL::ComPtr<ID3D12Fence> d3d12SharedFence_;
    Microsoft::WRL::ComPtr<ID3D11Fence> d3d11SharedFence_;
    uint64_t nextFenceValue_ = 1;
    uint64_t lastSignaledFence_ = 0;
    double qpcFreqMs_ = 1.0;
};

} // namespace xeniphs
