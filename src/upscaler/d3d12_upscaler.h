#pragma once

#include "common/types.h"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dcomp.h>
#include <wrl/client.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xeniphs {

struct GpuTimingResult {
    double gpuUpscaleMs = 0.0;
    double smaaMs = 0.0;
    double localMemMB = 0.0;
    double sharedMemMB = 0.0;
};

class D3D12Upscaler {
public:
    static constexpr uint32_t kFrameSlots = 3;
    static constexpr uint32_t kInputSlots = 4;

    D3D12Upscaler() = default;
    ~D3D12Upscaler();

    D3D12Upscaler(const D3D12Upscaler&) = delete;
    D3D12Upscaler& operator=(const D3D12Upscaler&) = delete;

    // If overlayHwnd != nullptr, creates DirectComposition flip-discard waitable swap chain.
    // Always creates offscreen 1080p target + readback buffer for deterministic tests/bench dumps.
    bool Init(
        IDXGIAdapter1* adapter,
        const AdapterInfo& adapterInfo,
        uint32_t outputWidth,
        uint32_t outputHeight,
        HWND overlayHwnd,
        bool allowHeadlessReadback = true);

    void Shutdown();

    ID3D12Device* Device() const { return device_.Get(); }
    ID3D12CommandQueue* Queue() const { return queue_.Get(); }
    IDXGIAdapter1* Adapter() const { return adapter_.Get(); }
    const AdapterInfo& GetAdapterInfo() const { return adapterInfo_; }
    bool SupportsNativeFp16() const { return supportsFp16_; }
    HANDLE WaitableSwapChainObject() const { return frameLatencyWaitable_; }
    bool QueryLastPresentSyncQpc(int64_t& outSyncQpc, uint32_t& outRefreshCount) const;
    uint32_t OutputWidth() const { return outWidth_; }
    uint32_t OutputHeight() const { return outHeight_; }

    // Binds an input texture to a preallocated SRV slot [0..3] (call only on init/resize, zero per-frame alloc).
    void BindInputSlot(uint32_t slotIndex, ID3D12Resource* resource, DXGI_FORMAT srvFormat = DXGI_FORMAT_B8G8R8A8_UNORM);

    // Executes EASU -> RCAS (-> optional HUD) on input slot.
    // Optionally waits on an external shared fence before reading input, and presents or captures offscreen BGRA8.
    bool ProcessFrame(
        uint32_t inputSlotIndex,
        ID3D12Resource* inputResource,
        uint32_t srcWidth,
        uint32_t srcHeight,
        const UpscalerConfig& cfg,
        D3D12_RESOURCE_STATES inputStateBeforeAfter,
        ID3D12Fence* extWaitFence,
        uint64_t extWaitValue,
        bool presentToSwapChain,
        bool copyToReadback,
        const char* hudText,
        GpuTimingResult& outTiming);

    // Copies the last readback frame (BGRA8, row-packed) into dstBGRA (must hold outWidth * outHeight * 4 bytes).
    bool ReadbackLastFrameBGRA(std::vector<uint8_t>& outBGRA);
    bool ReadbackLastFrameBGRA(uint8_t* dstBGRA, size_t dstBytes);

    // Helper for unit tests: upload a BGRA8 buffer into an internal preallocated input texture (slot 0).
    ID3D12Resource* EnsureTestInputTexture(uint32_t width, uint32_t height, const uint8_t* bgraData);

    void WaitIdle();

private:
    bool CreateRootSignaturesAndPipelines();
    bool CreateIntermediateAndHudResources();
    bool EnsureSmaaResources(uint32_t srcW, uint32_t srcH);
    bool EnsureCnnResources(uint32_t srcW, uint32_t srcH);
    bool CreateSwapChainAndDComp(HWND overlayHwnd);
    void UpdateHudVertices(const char* text);
    void WaitForFenceValue(uint64_t value);

    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter_;
    AdapterInfo adapterInfo_{};
    bool supportsFp16_ = false;
    uint32_t outWidth_ = 1920;
    uint32_t outHeight_ = 1080;

    Microsoft::WRL::ComPtr<ID3D12Device> device_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmdList_;
    std::array<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>, kFrameSlots> allocators_;
    std::array<uint64_t, kFrameSlots> slotFenceValues_{};
    uint32_t frameSlot_ = 0;

    Microsoft::WRL::ComPtr<ID3D12Fence> fence_;
    HANDLE fenceEvent_ = nullptr;
    uint64_t nextFenceValue_ = 1;
    uint64_t timestampFreq_ = 1;

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srvUavHeap_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtvHeap_;
    uint32_t srvDescSize_ = 0;
    uint32_t rtvDescSize_ = 0;

    std::array<ID3D12Resource*, kInputSlots> boundInputs_{};

    // Root signatures & PSOs
    Microsoft::WRL::ComPtr<ID3D12RootSignature> easuRootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> easuPsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> easuPsoFp32_;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> smaaRootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaEdgePsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaEdgePsoFp32_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaWeightsPsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaWeightsPsoFp32_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaBlendPsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> smaaBlendPsoFp32_;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> rcasRootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> rcasPsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> rcasPsoFp32_;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> hudRootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> hudPso_;

    // Preallocated SMAA 720p resources + LUT
    uint32_t smaaCapW_ = 0;
    uint32_t smaaCapH_ = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> smaaAreaTex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> smaaEdgesTex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> smaaBlendTex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> smaaOutTex_;
    D3D12_RESOURCE_STATES smaaEdgesState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    D3D12_RESOURCE_STATES smaaBlendState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    D3D12_RESOURCE_STATES smaaOutState_   = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    // Game Detail CNN FP16/FP32 pipelines & preallocated 720p feature buffers
    Microsoft::WRL::ComPtr<ID3D12RootSignature> cnnRootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL1PsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL1PsoFp32_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL2PsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL2PsoFp32_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL3PsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnL3PsoFp32_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnReconPsoFp16_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> cnnReconPsoFp32_;

    Microsoft::WRL::ComPtr<ID3D12Resource> cnnWeightsCb_;
    uint32_t cnnCapW_ = 0;
    uint32_t cnnCapH_ = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> cnnFeat1_;
    Microsoft::WRL::ComPtr<ID3D12Resource> cnnFeat2_;
    D3D12_RESOURCE_STATES cnnFeat1State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    D3D12_RESOURCE_STATES cnnFeat2State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    // Preallocated intermediate + offscreen + readback
    Microsoft::WRL::ComPtr<ID3D12Resource> intermediateTex_;
    D3D12_RESOURCE_STATES intermediateState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    Microsoft::WRL::ComPtr<ID3D12Resource> offscreenOut_;
    D3D12_RESOURCE_STATES offscreenState_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
    Microsoft::WRL::ComPtr<ID3D12Resource> readbackBuf_;
    uint32_t readbackRowPitch_ = 0;

    // Timestamps (2 per slot: start, end)
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> queryHeap_;
    Microsoft::WRL::ComPtr<ID3D12Resource> queryReadback_;
    uint64_t* queryMapped_ = nullptr;
    std::array<bool, kFrameSlots> slotHasTimestamps_{};

    // HUD resources
    Microsoft::WRL::ComPtr<ID3D12Resource> hudFontTex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> hudVertexBuf_;
    void* hudVertexMapped_ = nullptr;
    uint32_t hudVertexCount_ = 0;

    // Swap chain & DirectComposition
    Microsoft::WRL::ComPtr<IDXGISwapChain3> swapChain_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kFrameSlots> backBuffers_;
    HANDLE frameLatencyWaitable_ = nullptr;
    Microsoft::WRL::ComPtr<IDCompositionDevice> dcompDevice_;
    Microsoft::WRL::ComPtr<IDCompositionTarget> dcompTarget_;
    Microsoft::WRL::ComPtr<IDCompositionVisual> dcompVisual_;

    // Optional reusable test input texture
    Microsoft::WRL::ComPtr<ID3D12Resource> testInputTex_;
    Microsoft::WRL::ComPtr<ID3D12Resource> testInputUpload_;
    uint32_t testInputW_ = 0;
    uint32_t testInputH_ = 0;
};

} // namespace xeniphs
