#include "upscaler/wgc_capture.h"

#include <dwmapi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Graphics.DirectX.h>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

bool IsRunningOnInputDesktop() {
    HDESK hThreadDesk = GetThreadDesktop(GetCurrentThreadId());
    HDESK hInputDesk = OpenInputDesktop(0, FALSE, DESKTOP_READOBJECTS);
    if (!hThreadDesk || !hInputDesk) {
        if (hInputDesk) CloseDesktop(hInputDesk);
        return false;
    }
    wchar_t threadName[128]{};
    wchar_t inputName[128]{};
    DWORD need1 = 0, need2 = 0;
    const BOOL ok1 = GetUserObjectInformationW(hThreadDesk, UOI_NAME, threadName, sizeof(threadName), &need1);
    const BOOL ok2 = GetUserObjectInformationW(hInputDesk, UOI_NAME, inputName, sizeof(inputName), &need2);
    CloseDesktop(hInputDesk);
    if (!ok1 || !ok2) return false;
    return _wcsicmp(threadName, inputName) == 0;
}

WgcCapture::~WgcCapture() {
    Shutdown();
}

bool WgcCapture::InitD3D11AndFence(IDXGIAdapter1* adapter, ID3D12Device* d3d12Device) {
    if (!adapter || !d3d12Device) return false;
    d3d12Device_ = d3d12Device;

    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);
    qpcFreqMs_ = 1000.0 / static_cast<double>(std::max<LONGLONG>(1, freq.QuadPart));

    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    D3D_FEATURE_LEVEL outFl{};
    if (!HrOk(D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, &fl, 1,
        D3D11_SDK_VERSION, &d3d11Device_, &outFl, &d3d11Ctx_), "WgcD3D11CreateDevice")) {
        return false;
    }
    if (!HrOk(d3d11Device_.As(&d3d11Device5_), "D3D11Device5")) return false;
    if (!HrOk(d3d11Ctx_.As(&d3d11Ctx4_), "D3D11DeviceContext4")) return false;

    if (!HrOk(d3d12Device_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&d3d12SharedFence_)), "CreateSharedFence")) {
        return false;
    }
    HANDLE fenceHandle = nullptr;
    if (!HrOk(d3d12Device_->CreateSharedHandle(d3d12SharedFence_.Get(), nullptr, GENERIC_ALL, nullptr, &fenceHandle), "CreateFenceSharedHandle")) {
        return false;
    }
    HRESULT hrOpen = d3d11Device5_->OpenSharedFence(fenceHandle, IID_PPV_ARGS(&d3d11SharedFence_));
    CloseHandle(fenceHandle);
    return HrOk(hrOpen, "OpenSharedFence");
}

bool WgcCapture::InitSharedRingOnly(
    IDXGIAdapter1* adapter,
    ID3D12Device* d3d12Device,
    uint32_t width,
    uint32_t height)
{
    Shutdown();
    if (!InitD3D11AndFence(adapter, d3d12Device)) return false;
    return RecreateRingTextures(width, height);
}

bool WgcCapture::Init(
    IDXGIAdapter1* adapter,
    ID3D12Device* d3d12Device,
    HWND targetHwnd,
    bool captureCursor)
{
    Shutdown();
    if (!adapter || !d3d12Device || !targetHwnd || !IsWindow(targetHwnd)) {
        return false;
    }

    targetHwnd_ = targetHwnd;
    // Enforce cursor duplication guard: never bake OS cursor when live cursor is visible or game renders software cursor.
    cursorEnabled_ = ShouldEnableWgcCursorCapture(QueryOsCursorShowing(), true, captureCursor);
    targetClosed_.store(false, std::memory_order_release);

    if (!InitD3D11AndFence(adapter, d3d12Device)) {
        Shutdown();
        return false;
    }

    ComPtr<IDXGIDevice> dxgiDev;
    if (!HrOk(d3d11Device_.As(&dxgiDev), "AsDXGIDevice")) return false;
    winrt::com_ptr<IInspectable> insp;
    if (!HrOk(CreateDirect3D11DeviceFromDXGIDevice(dxgiDev.Get(), insp.put()), "CreateDirect3D11DeviceFromDXGIDevice")) {
        return false;
    }
    winrtDevice_ = insp.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();

    try {
        auto interop = winrt::get_activation_factory<
            winrt::Windows::Graphics::Capture::GraphicsCaptureItem,
            IGraphicsCaptureItemInterop>();
        if (!HrOk(interop->CreateForWindow(
                targetHwnd_,
                winrt::guid_of<winrt::Windows::Graphics::Capture::GraphicsCaptureItem>(),
                winrt::put_abi(captureItem_)), "CreateForWindow")) {
            return false;
        }

        auto itemSize = captureItem_.Size();
        if (itemSize.Width <= 0 || itemSize.Height <= 0) {
            std::fprintf(stderr, "[Xeniphs] WGC itemSize=0x0 (window non-composited or non-input desktop)\n");
            Shutdown();
            return false;
        }
        poolWidth_ = itemSize.Width;
        poolHeight_ = itemSize.Height;

        closedToken_ = captureItem_.Closed([this](auto&&, auto&&) {
            targetClosed_.store(true, std::memory_order_release);
        });

        framePool_ = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::CreateFreeThreaded(
            winrtDevice_,
            winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            itemSize);

        session_ = framePool_.CreateCaptureSession(captureItem_);
        if (winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(
                L"Windows.Graphics.Capture.GraphicsCaptureSession", L"IsBorderRequired")) {
            session_.IsBorderRequired(false);
        }
        if (winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(
                L"Windows.Graphics.Capture.GraphicsCaptureSession", L"IsCursorCaptureEnabled")) {
            session_.IsCursorCaptureEnabled(cursorEnabled_);
        }
        session_.StartCapture();
    } catch (const winrt::hresult_error& e) {
        std::fprintf(stderr, "[Xeniphs] WgcCapture::Init WinRT error 0x%08X: %s\n",
            static_cast<unsigned>(e.code()), WideToUtf8(e.message().c_str()).c_str());
        Shutdown();
        return false;
    } catch (...) {
        std::fprintf(stderr, "[Xeniphs] WgcCapture::Init unknown exception\n");
        Shutdown();
        return false;
    }

    return true;
}

void WgcCapture::Shutdown() {
    if (captureItem_ && closedToken_.value != 0) {
        try { captureItem_.Closed(closedToken_); } catch (...) {}
        closedToken_ = {};
    }
    if (session_) {
        try { session_.Close(); } catch (...) {}
        session_ = nullptr;
    }
    if (framePool_) {
        try { framePool_.Close(); } catch (...) {}
        framePool_ = nullptr;
    }
    captureItem_ = nullptr;
    winrtDevice_ = nullptr;

    for (auto& t : d3d12Ring_) t.Reset();
    for (auto& t : d3d11Ring_) t.Reset();
    d3d11SharedFence_.Reset();
    d3d12SharedFence_.Reset();
    d3d11Ctx4_.Reset();
    d3d11Ctx_.Reset();
    d3d11Device5_.Reset();
    d3d11Device_.Reset();

    d3d12Device_ = nullptr;
    targetHwnd_ = nullptr;
    ringWidth_ = 0;
    ringHeight_ = 0;
    poolWidth_ = 0;
    poolHeight_ = 0;
    hasValidFrame_ = false;
}

void WgcCapture::SetCursorCaptureEnabled(bool allowOsCursorBake) {
    const bool effective = ShouldEnableWgcCursorCapture(QueryOsCursorShowing(), true, allowOsCursorBake);
    cursorEnabled_ = effective;
    if (session_) {
        try {
            if (winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(
                    L"Windows.Graphics.Capture.GraphicsCaptureSession", L"IsCursorCaptureEnabled")) {
                session_.IsCursorCaptureEnabled(effective);
            }
        } catch (...) {}
    }
}

bool WgcCapture::RecreateRingTextures(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0 || !d3d11Device_ || !d3d12Device_) return false;

    for (uint32_t i = 0; i < kRingSize; ++i) {
        d3d12Ring_[i].Reset();
        d3d11Ring_[i].Reset();

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = width;
        desc.Height = height;
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

        if (!HrOk(d3d11Device_->CreateTexture2D(&desc, nullptr, &d3d11Ring_[i]), "CreateWgcSharedTex")) {
            return false;
        }

        ComPtr<IDXGIResource1> dxgiRes;
        if (!HrOk(d3d11Ring_[i].As(&dxgiRes), "WgcTexAsIDXGIResource1")) return false;
        HANDLE sharedHandle = nullptr;
        if (!HrOk(dxgiRes->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE,
            nullptr, &sharedHandle), "CreateWgcTexSharedHandle")) {
            return false;
        }
        HRESULT hrOpen = d3d12Device_->OpenSharedHandle(sharedHandle, IID_PPV_ARGS(&d3d12Ring_[i]));
        CloseHandle(sharedHandle);
        if (!HrOk(hrOpen, "OpenSharedWgcTexInD3D12")) return false;
    }

    ringWidth_ = width;
    ringHeight_ = height;
    hasValidFrame_ = false;
    return true;
}

bool WgcCapture::CopyFromD3D11Texture(
    ID3D11Texture2D* srcTex,
    const D3D11_BOX& cropBox,
    uint32_t& outSlot,
    ID3D12Resource*& outD3d12Tex,
    uint64_t& outFenceValue,
    double& outCopyMs)
{
    outCopyMs = 0.0;
    if (!srcTex || !d3d11Ctx_ || !d3d11Ctx4_ || !d3d11SharedFence_) return false;
    if (cropBox.right <= cropBox.left || cropBox.bottom <= cropBox.top) return false;

    const uint32_t cw = cropBox.right - cropBox.left;
    const uint32_t ch = cropBox.bottom - cropBox.top;
    if (cw != ringWidth_ || ch != ringHeight_) {
        if (!RecreateRingTextures(cw, ch)) return false;
    }

    LARGE_INTEGER t0{}, t1{};
    QueryPerformanceCounter(&t0);

    const uint32_t slot = nextSlot_;
    nextSlot_ = (nextSlot_ + 1) % kRingSize;

    d3d11Ctx_->CopySubresourceRegion(d3d11Ring_[slot].Get(), 0, 0, 0, 0, srcTex, 0, &cropBox);
    const uint64_t fv = nextFenceValue_++;
    d3d11Ctx4_->Signal(d3d11SharedFence_.Get(), fv);
    d3d11Ctx_->Flush();

    QueryPerformanceCounter(&t1);
    outCopyMs = static_cast<double>(t1.QuadPart - t0.QuadPart) * qpcFreqMs_;

    lastValidSlot_ = slot;
    lastSignaledFence_ = fv;
    hasValidFrame_ = true;

    outSlot = slot;
    outD3d12Tex = d3d12Ring_[slot].Get();
    outFenceValue = fv;
    return true;
}

bool WgcCapture::AcquireLatestFrame(
    uint32_t& outSlot,
    ID3D12Resource*& outD3d12Tex,
    uint32_t& outClientWidth,
    uint32_t& outClientHeight,
    uint64_t& outFenceValue,
    bool& outHasValidFrame,
    double& outCopyMs)
{
    outCopyMs = 0.0;
    outHasValidFrame = hasValidFrame_;
    if (!framePool_ || !targetHwnd_ || !IsWindow(targetHwnd_) || targetClosed_.load(std::memory_order_acquire)) {
        return false;
    }

    winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame latest{nullptr};
    try {
        while (auto f = framePool_.TryGetNextFrame()) {
            if (latest) latest.Close();
            latest = std::move(f);
        }
    } catch (...) {
        return false;
    }

    if (!latest) {
        if (hasValidFrame_) {
            outSlot = lastValidSlot_;
            outD3d12Tex = d3d12Ring_[lastValidSlot_].Get();
            outClientWidth = ringWidth_;
            outClientHeight = ringHeight_;
            outFenceValue = lastSignaledFence_;
        }
        return false;
    }

    bool copied = false;
    try {
        const auto contentSize = latest.ContentSize();
        if (contentSize.Width != poolWidth_ || contentSize.Height != poolHeight_) {
            if (contentSize.Width > 0 && contentSize.Height > 0) {
                framePool_.Recreate(
                    winrtDevice_,
                    winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
                    2,
                    contentSize);
                poolWidth_ = contentSize.Width;
                poolHeight_ = contentSize.Height;
            }
        }

        auto surface = latest.Surface();
        auto access = surface.as<Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
        ComPtr<ID3D11Texture2D> srcTex;
        if (SUCCEEDED(access->GetInterface(IID_PPV_ARGS(&srcTex))) && srcTex) {
            D3D11_TEXTURE2D_DESC srcDesc{};
            srcTex->GetDesc(&srcDesc);

            RECT dwmRect{};
            if (FAILED(DwmGetWindowAttribute(targetHwnd_, DWMWA_EXTENDED_FRAME_BOUNDS, &dwmRect, sizeof(dwmRect)))) {
                GetWindowRect(targetHwnd_, &dwmRect);
            }
            RECT clientLocal{};
            GetClientRect(targetHwnd_, &clientLocal);
            POINT topLeft{clientLocal.left, clientLocal.top};
            POINT botRight{clientLocal.right, clientLocal.bottom};
            ClientToScreen(targetHwnd_, &topLeft);
            ClientToScreen(targetHwnd_, &botRight);
            RECT clientScreen{topLeft.x, topLeft.y, botRight.x, botRight.y};

            D3D11_BOX cropBox{};
            uint32_t cw = 0, ch = 0;
            if (ComputeClientCropBox(dwmRect, clientScreen, srcDesc.Width, srcDesc.Height, cropBox, cw, ch)) {
                if (CopyFromD3D11Texture(srcTex.Get(), cropBox, outSlot, outD3d12Tex, outFenceValue, outCopyMs)) {
                    outClientWidth = cw;
                    outClientHeight = ch;
                    outHasValidFrame = true;
                    copied = true;
                }
            }
        }
        latest.Close();
    } catch (...) {
        try { latest.Close(); } catch (...) {}
        return false;
    }

    return copied;
}

} // namespace xeniphs
