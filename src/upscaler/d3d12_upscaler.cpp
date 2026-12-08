#include "upscaler/d3d12_upscaler.h"
#include "upscaler/hud_font.h"
#include "upscaler/smaa_luts.h"
#include "upscaler/cnn_weights.h"
#include "common/gpu_selector.h"

#include "kShaderEasuFp16.h"
#include "kShaderEasuFp32.h"
#include "kShaderSmaaEdgeFp16.h"
#include "kShaderSmaaEdgeFp32.h"
#include "kShaderSmaaWeightsFp16.h"
#include "kShaderSmaaWeightsFp32.h"
#include "kShaderSmaaBlendFp16.h"
#include "kShaderSmaaBlendFp32.h"
#include "kShaderCnnL1Fp16.h"
#include "kShaderCnnL1Fp32.h"
#include "kShaderCnnL2Fp16.h"
#include "kShaderCnnL2Fp32.h"
#include "kShaderCnnL3Fp16.h"
#include "kShaderCnnL3Fp32.h"
#include "kShaderCnnReconFp16.h"
#include "kShaderCnnReconFp32.h"
#include "kShaderRcasVs.h"
#include "kShaderRcasFp16.h"
#include "kShaderRcasFp32.h"
#include "kShaderHudVs.h"
#include "kShaderHudPs.h"

#include <algorithm>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

namespace {

constexpr uint32_t kHudMaxQuads = 256;
constexpr uint32_t kHudMaxVertices = kHudMaxQuads * 6;
constexpr uint32_t kFontGlyphCount = 95; // ASCII 32..126
constexpr uint32_t kFontTexW = kFontGlyphCount * 8;
constexpr uint32_t kFontTexH = 8;

struct HudVertex {
    float x, y;
    float u, v;
    float r, g, b, a;
};

struct EasuCB {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    float invSrcW;
    float invSrcH;
    float srcOverDstX;
    float srcOverDstY;
    float residualStrength;
    float easuBlendScale;
    float textGuardStrength;
    float antiRinging;
};

struct RcasCB {
    int32_t dstOffX;
    int32_t dstOffY;
    int32_t dstW;
    int32_t dstH;
    uint32_t srcW;
    uint32_t srcH;
    float sharpness;
    float maxLobe;
    float highContrastGuard;
    float noiseSuppression;
    uint32_t compareMode;
    float splitPos;
    uint32_t rawSrcW;
    uint32_t rawSrcH;
    float pad0;
    float pad1;
};

struct SmaaCB {
    uint32_t srcW;
    uint32_t srcH;
    float invSrcW;
    float invSrcH;
    float threshold;
    float cornerRounding;
    uint32_t maxSearchSteps;
    uint32_t flagsAndDiag;
    float aaGuard;
    float uiProtect;
};

struct HudCB {
    float invVpW;
    float invVpH;
    float pad0;
    float pad1;
};

uint32_t AlignUp(uint32_t v, uint32_t align) {
    return (v + align - 1) & ~(align - 1);
}

D3D12_RESOURCE_BARRIER TransitionBarrier(
    ID3D12Resource* res,
    D3D12_RESOURCE_STATES before,
    D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

D3D12_HEAP_PROPERTIES HeapProps(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES p{};
    p.Type = type;
    p.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    p.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    return p;
}

D3D12_RESOURCE_DESC Tex2DDesc(DXGI_FORMAT fmt, uint32_t w, uint32_t h, D3D12_RESOURCE_FLAGS flags) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = flags;
    return d;
}

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

} // namespace

D3D12Upscaler::~D3D12Upscaler() {
    Shutdown();
}

bool D3D12Upscaler::Init(
    IDXGIAdapter1* adapter,
    const AdapterInfo& adapterInfo,
    uint32_t outputWidth,
    uint32_t outputHeight,
    HWND overlayHwnd,
    bool allowHeadlessReadback)
{
    Shutdown();
    if (!adapter || outputWidth == 0 || outputHeight == 0) return false;

    adapter_ = adapter;
    adapterInfo_ = adapterInfo;
    outWidth_ = outputWidth;
    outHeight_ = outputHeight;

    if (!HrOk(D3D12CreateDevice(adapter_.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)), "D3D12CreateDevice")) {
        return false;
    }

    supportsFp16_ = CheckNativeFp16Support(device_.Get());

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (!HrOk(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)), "CreateCommandQueue")) {
        return false;
    }
    queue_->GetTimestampFrequency(&timestampFreq_);
    if (timestampFreq_ == 0) timestampFreq_ = 1;

    for (uint32_t i = 0; i < kFrameSlots; ++i) {
        if (!HrOk(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators_[i])), "CreateCommandAllocator")) {
            return false;
        }
        slotFenceValues_[i] = 0;
        slotHasTimestamps_[i] = false;
    }

    if (!HrOk(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators_[0].Get(), nullptr, IID_PPV_ARGS(&cmdList_)), "CreateCommandList")) {
        return false;
    }
    cmdList_->Close();

    if (!HrOk(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence")) {
        return false;
    }
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) return false;
    nextFenceValue_ = 1;

    D3D12_DESCRIPTOR_HEAP_DESC srvDesc{};
    srvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    srvDesc.NumDescriptors = 48;
    srvDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (!HrOk(device_->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&srvUavHeap_)), "CreateDescriptorHeap SRV")) {
        return false;
    }
    srvDescSize_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_DESCRIPTOR_HEAP_DESC rtvDesc{};
    rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtvDesc.NumDescriptors = 4;
    if (!HrOk(device_->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&rtvHeap_)), "CreateDescriptorHeap RTV")) {
        return false;
    }
    rtvDescSize_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    if (!CreateRootSignaturesAndPipelines()) return false;
    if (!CreateIntermediateAndHudResources()) return false;
    if (!EnsureSmaaResources(1280, 720)) return false;
    if (!EnsureCnnResources(1280, 720)) return false;

    if (allowHeadlessReadback) {
        auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto outDesc = Tex2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, outWidth_, outHeight_, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        D3D12_CLEAR_VALUE cv{};
        cv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        cv.Color[3] = 1.0f;
        if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &outDesc,
            D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&offscreenOut_)), "CreateOffscreenOut")) {
            return false;
        }
        offscreenState_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
        D3D12_CPU_DESCRIPTOR_HANDLE rtvH = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
        rtvH.ptr += 3 * rtvDescSize_;
        device_->CreateRenderTargetView(offscreenOut_.Get(), nullptr, rtvH);

        readbackRowPitch_ = AlignUp(outWidth_ * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        auto hpRead = HeapProps(D3D12_HEAP_TYPE_READBACK);
        auto rbDesc = BufferDesc(static_cast<uint64_t>(readbackRowPitch_) * outHeight_);
        if (!HrOk(device_->CreateCommittedResource(&hpRead, D3D12_HEAP_FLAG_NONE, &rbDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readbackBuf_)), "CreateReadbackBuf")) {
            return false;
        }
    }

    if (overlayHwnd != nullptr) {
        if (!CreateSwapChainAndDComp(overlayHwnd)) return false;
    }

    return true;
}

void D3D12Upscaler::Shutdown() {
    WaitIdle();

    if (queryMapped_ && queryReadback_) {
        queryReadback_->Unmap(0, nullptr);
        queryMapped_ = nullptr;
    }
    if (hudVertexMapped_ && hudVertexBuf_) {
        hudVertexBuf_->Unmap(0, nullptr);
        hudVertexMapped_ = nullptr;
    }
    if (frameLatencyWaitable_) {
        CloseHandle(frameLatencyWaitable_);
        frameLatencyWaitable_ = nullptr;
    }
    if (fenceEvent_) {
        CloseHandle(fenceEvent_);
        fenceEvent_ = nullptr;
    }

    dcompVisual_.Reset();
    dcompTarget_.Reset();
    dcompDevice_.Reset();
    for (auto& bb : backBuffers_) bb.Reset();
    swapChain_.Reset();

    testInputUpload_.Reset();
    testInputTex_.Reset();
    hudVertexBuf_.Reset();
    hudFontTex_.Reset();
    queryReadback_.Reset();
    queryHeap_.Reset();
    readbackBuf_.Reset();
    offscreenOut_.Reset();
    intermediateTex_.Reset();

    cnnFeat2_.Reset();
    cnnFeat1_.Reset();
    cnnWeightsCb_.Reset();
    cnnCapW_ = 0;
    cnnCapH_ = 0;

    smaaOutTex_.Reset();
    smaaBlendTex_.Reset();
    smaaEdgesTex_.Reset();
    smaaAreaTex_.Reset();
    smaaCapW_ = 0;
    smaaCapH_ = 0;

    hudPso_.Reset();
    hudRootSig_.Reset();
    rcasPsoFp32_.Reset();
    rcasPsoFp16_.Reset();
    rcasRootSig_.Reset();
    cnnReconPsoFp32_.Reset();
    cnnReconPsoFp16_.Reset();
    cnnL3PsoFp32_.Reset();
    cnnL3PsoFp16_.Reset();
    cnnL2PsoFp32_.Reset();
    cnnL2PsoFp16_.Reset();
    cnnL1PsoFp32_.Reset();
    cnnL1PsoFp16_.Reset();
    cnnRootSig_.Reset();
    smaaBlendPsoFp32_.Reset();
    smaaBlendPsoFp16_.Reset();
    smaaWeightsPsoFp32_.Reset();
    smaaWeightsPsoFp16_.Reset();
    smaaEdgePsoFp32_.Reset();
    smaaEdgePsoFp16_.Reset();
    smaaRootSig_.Reset();
    easuPsoFp32_.Reset();
    easuPsoFp16_.Reset();
    easuRootSig_.Reset();

    rtvHeap_.Reset();
    srvUavHeap_.Reset();
    fence_.Reset();
    cmdList_.Reset();
    for (auto& a : allocators_) a.Reset();
    queue_.Reset();
    device_.Reset();
    adapter_.Reset();
    boundInputs_.fill(nullptr);
}

bool D3D12Upscaler::CreateRootSignaturesAndPipelines() {
    // 1. EASU Compute Root Signature: [0] 8 root constants b0, [1] table t0, [2] table u0
    {
        D3D12_DESCRIPTOR_RANGE1 rSrv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rUav{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};

        D3D12_ROOT_PARAMETER1 params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 12};
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &rSrv};
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &rUav};

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 3;
        rsd.Desc_1_1.pParameters = params;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (!HrOk(D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob), "SerializeEasuRS")) return false;
        if (!HrOk(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&easuRootSig_)), "CreateEasuRS")) return false;

        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = easuRootSig_.Get();
        pso.CS = {kShaderEasuFp32, kShaderEasuFp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&easuPsoFp32_)), "CreateEasuFp32PSO")) return false;

        if (supportsFp16_) {
            pso.CS = {kShaderEasuFp16, kShaderEasuFp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&easuPsoFp16_)), "CreateEasuFp16PSO")) {
                supportsFp16_ = false;
            }
        }
    }

    // 1b. SMAA Compute Root Signature: [0] 8 constants b0, [1] t0, [2] t1, [3] t2, [4] u0, static s0 linear clamp
    {
        D3D12_DESCRIPTOR_RANGE1 rT0{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rT1{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rT2{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rU0{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};

        D3D12_ROOT_PARAMETER1 params[5]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 10};
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &rT0};
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &rT1};
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable = {1, &rT2};
        params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[4].DescriptorTable = {1, &rU0};

        D3D12_STATIC_SAMPLER_DESC samp{};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ShaderRegister = 0;

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 5;
        rsd.Desc_1_1.pParameters = params;
        rsd.Desc_1_1.NumStaticSamplers = 1;
        rsd.Desc_1_1.pStaticSamplers = &samp;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (!HrOk(D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob), "SerializeSmaaRS")) return false;
        if (!HrOk(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&smaaRootSig_)), "CreateSmaaRS")) return false;

        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = smaaRootSig_.Get();

        pso.CS = {kShaderSmaaEdgeFp32, kShaderSmaaEdgeFp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaEdgePsoFp32_)), "CreateSmaaEdgeFp32")) return false;
        pso.CS = {kShaderSmaaWeightsFp32, kShaderSmaaWeightsFp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaWeightsPsoFp32_)), "CreateSmaaWeightsFp32")) return false;
        pso.CS = {kShaderSmaaBlendFp32, kShaderSmaaBlendFp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaBlendPsoFp32_)), "CreateSmaaBlendFp32")) return false;

        if (supportsFp16_) {
            pso.CS = {kShaderSmaaEdgeFp16, kShaderSmaaEdgeFp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaEdgePsoFp16_)), "CreateSmaaEdgeFp16")) supportsFp16_ = false;
            pso.CS = {kShaderSmaaWeightsFp16, kShaderSmaaWeightsFp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaWeightsPsoFp16_)), "CreateSmaaWeightsFp16")) supportsFp16_ = false;
            pso.CS = {kShaderSmaaBlendFp16, kShaderSmaaBlendFp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&smaaBlendPsoFp16_)), "CreateSmaaBlendFp16")) supportsFp16_ = false;
        }
    }

    // 1c. Game Detail CNN Compute Root Signature:
    // [0] 8 constants b0, [1] CBV b1 (weights), [2] SRV t0, [3] SRV t1, [4] UAV u0
    {
        D3D12_DESCRIPTOR_RANGE1 rT0{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rT1{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rU0{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};

        D3D12_ROOT_PARAMETER1 params[5]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 12};
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[1].Descriptor = {1, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC};
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &rT0};
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[3].DescriptorTable = {1, &rT1};
        params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[4].DescriptorTable = {1, &rU0};

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 5;
        rsd.Desc_1_1.pParameters = params;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (!HrOk(D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob), "SerializeCnnRS")) return false;
        if (!HrOk(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&cnnRootSig_)), "CreateCnnRS")) return false;

        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = cnnRootSig_.Get();

        pso.CS = {kShaderCnnL1Fp32, kShaderCnnL1Fp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL1PsoFp32_)), "CreateCnnL1Fp32")) return false;
        pso.CS = {kShaderCnnL2Fp32, kShaderCnnL2Fp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL2PsoFp32_)), "CreateCnnL2Fp32")) return false;
        pso.CS = {kShaderCnnL3Fp32, kShaderCnnL3Fp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL3PsoFp32_)), "CreateCnnL3Fp32")) return false;
        pso.CS = {kShaderCnnReconFp32, kShaderCnnReconFp32_size};
        if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnReconPsoFp32_)), "CreateCnnReconFp32")) return false;

        if (supportsFp16_) {
            pso.CS = {kShaderCnnL1Fp16, kShaderCnnL1Fp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL1PsoFp16_)), "CreateCnnL1Fp16")) supportsFp16_ = false;
            pso.CS = {kShaderCnnL2Fp16, kShaderCnnL2Fp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL2PsoFp16_)), "CreateCnnL2Fp16")) supportsFp16_ = false;
            pso.CS = {kShaderCnnL3Fp16, kShaderCnnL3Fp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnL3PsoFp16_)), "CreateCnnL3Fp16")) supportsFp16_ = false;
            pso.CS = {kShaderCnnReconFp16, kShaderCnnReconFp16_size};
            if (!HrOk(device_->CreateComputePipelineState(&pso, IID_PPV_ARGS(&cnnReconPsoFp16_)), "CreateCnnReconFp16")) supportsFp16_ = false;
        }
    }

    // 2. RCAS Graphics Root Signature: [0] 16 root constants b0, [1] table t0 (upscaled), [2] table t1 (raw input), static s0 linear clamp
    {
        D3D12_DESCRIPTOR_RANGE1 rSrv0{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_DESCRIPTOR_RANGE1 rSrv1{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_ROOT_PARAMETER1 params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 16};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &rSrv0};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable = {1, &rSrv1};
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_STATIC_SAMPLER_DESC samp{};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ShaderRegister = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 3;
        rsd.Desc_1_1.pParameters = params;
        rsd.Desc_1_1.NumStaticSamplers = 1;
        rsd.Desc_1_1.pStaticSamplers = &samp;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (!HrOk(D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob), "SerializeRcasRS")) return false;
        if (!HrOk(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rcasRootSig_)), "CreateRcasRS")) return false;

        D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = rcasRootSig_.Get();
        pso.VS = {kShaderRcasVs, kShaderRcasVs_size};
        pso.PS = {kShaderRcasFp32, kShaderRcasFp32_size};
        pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pso.SampleMask = UINT_MAX;
        pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso.NumRenderTargets = 1;
        pso.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
        pso.SampleDesc.Count = 1;
        if (!HrOk(device_->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&rcasPsoFp32_)), "CreateRcasFp32PSO")) return false;

        if (supportsFp16_) {
            pso.PS = {kShaderRcasFp16, kShaderRcasFp16_size};
            if (!HrOk(device_->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&rcasPsoFp16_)), "CreateRcasFp16PSO")) {
                supportsFp16_ = false;
            }
        }
    }

    // 3. HUD Graphics Root Signature + PSO
    {
        D3D12_DESCRIPTOR_RANGE1 rSrv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
        D3D12_ROOT_PARAMETER1 params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 4};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &rSrv};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_STATIC_SAMPLER_DESC samp{};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ShaderRegister = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 2;
        rsd.Desc_1_1.pParameters = params;
        rsd.Desc_1_1.NumStaticSamplers = 1;
        rsd.Desc_1_1.pStaticSamplers = &samp;
        rsd.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        if (!HrOk(D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob), "SerializeHudRS")) return false;
        if (!HrOk(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&hudRootSig_)), "CreateHudRS")) return false;

        D3D12_INPUT_ELEMENT_DESC il[] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 8,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        };

        D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = hudRootSig_.Get();
        pso.VS = {kShaderHudVs, kShaderHudVs_size};
        pso.PS = {kShaderHudPs, kShaderHudPs_size};
        pso.InputLayout = {il, 3};
        pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
        pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
        pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
        pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
        pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pso.SampleMask = UINT_MAX;
        pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso.NumRenderTargets = 1;
        pso.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
        pso.SampleDesc.Count = 1;
        if (!HrOk(device_->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&hudPso_)), "CreateHudPSO")) return false;
    }

    return true;
}

bool D3D12Upscaler::CreateIntermediateAndHudResources() {
    auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
    auto hpUp = HeapProps(D3D12_HEAP_TYPE_UPLOAD);
    auto hpRead = HeapProps(D3D12_HEAP_TYPE_READBACK);

    // Intermediate 1080p UAV+SRV texture
    auto interDesc = Tex2DDesc(DXGI_FORMAT_R8G8B8A8_UNORM, outWidth_, outHeight_, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &interDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&intermediateTex_)), "CreateIntermediateTex")) {
        return false;
    }
    intermediateState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    D3D12_CPU_DESCRIPTOR_HANDLE heapStart = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE h = heapStart;
        h.ptr += 4 * srvDescSize_;
        device_->CreateUnorderedAccessView(intermediateTex_.Get(), nullptr, &uav, h);
    }
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE h = heapStart;
        h.ptr += 5 * srvDescSize_;
        device_->CreateShaderResourceView(intermediateTex_.Get(), &srv, h);
    }

    // Timestamp query heap & persistently mapped readback (4 timestamps per frame slot: start, smaaEnd, totalEnd, spare)
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = kFrameSlots * 4;
    if (!HrOk(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap_)), "CreateQueryHeap")) return false;

    auto qrbDesc = BufferDesc(sizeof(uint64_t) * kFrameSlots * 4);
    if (!HrOk(device_->CreateCommittedResource(&hpRead, D3D12_HEAP_FLAG_NONE, &qrbDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&queryReadback_)), "CreateQueryReadback")) {
        return false;
    }
    if (!HrOk(queryReadback_->Map(0, nullptr, reinterpret_cast<void**>(&queryMapped_)), "MapQueryReadback")) return false;
    std::memset(queryMapped_, 0, sizeof(uint64_t) * kFrameSlots * 4);

    // HUD vertex buffer (persistently mapped upload buffer)
    auto vbDesc = BufferDesc(sizeof(HudVertex) * kHudMaxVertices);
    if (!HrOk(device_->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &vbDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&hudVertexBuf_)), "CreateHudVB")) {
        return false;
    }
    if (!HrOk(hudVertexBuf_->Map(0, nullptr, &hudVertexMapped_), "MapHudVB")) return false;

    // HUD font texture uploaded once at init
    auto fontDesc = Tex2DDesc(DXGI_FORMAT_R8_UNORM, kFontTexW, kFontTexH, D3D12_RESOURCE_FLAG_NONE);
    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &fontDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&hudFontTex_)), "CreateHudFontTex")) {
        return false;
    }

    const uint32_t fontPitch = AlignUp(kFontTexW, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    auto fontUpDesc = BufferDesc(static_cast<uint64_t>(fontPitch) * kFontTexH);
    ComPtr<ID3D12Resource> fontUpload;
    if (!HrOk(device_->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &fontUpDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&fontUpload)), "CreateFontUpload")) {
        return false;
    }

    uint8_t* pFont = nullptr;
    fontUpload->Map(0, nullptr, reinterpret_cast<void**>(&pFont));
    std::memset(pFont, 0, static_cast<size_t>(fontPitch) * kFontTexH);
    for (uint32_t g = 0; g < kFontGlyphCount; ++g) {
        const char ch = static_cast<char>(32 + g);
        const uint8_t* rows = GetFont8x8Glyph(ch);
        for (uint32_t y = 0; y < 8; ++y) {
            const uint8_t bits = rows[y];
            for (uint32_t x = 0; x < 8; ++x) {
                pFont[y * fontPitch + g * 8 + x] = ((bits >> (7 - x)) & 1) ? 255 : 0;
            }
        }
    }
    fontUpload->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = fontUpload.Get();
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    srcLoc.PlacedFootprint.Footprint = {DXGI_FORMAT_R8_UNORM, kFontTexW, kFontTexH, 1, fontPitch};

    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = hudFontTex_.Get();
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dstLoc.SubresourceIndex = 0;

    allocators_[0]->Reset();
    cmdList_->Reset(allocators_[0].Get(), nullptr);
    cmdList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    auto b = TransitionBarrier(hudFontTex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    cmdList_->ResourceBarrier(1, &b);
    cmdList_->Close();
    ID3D12CommandList* lists[] = {cmdList_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    WaitIdle();

    D3D12_SHADER_RESOURCE_VIEW_DESC fSrv{};
    fSrv.Format = DXGI_FORMAT_R8_UNORM;
    fSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    fSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    fSrv.Texture2D.MipLevels = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE h = heapStart;
    h.ptr += 6 * srvDescSize_;
    device_->CreateShaderResourceView(hudFontTex_.Get(), &fSrv, h);

    // SMAA 128x192 R8G8_UNORM Area LUT (orthogonal 128x128 + diagonal 64x64) uploaded once at init (slot 13)
    {
        std::array<uint8_t, 128 * 192 * 2> areaBytes{};
        GenerateSmaaAreaLut128x192(areaBytes);
        auto areaDesc = Tex2DDesc(DXGI_FORMAT_R8G8_UNORM, 128, 192, D3D12_RESOURCE_FLAG_NONE);
        if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &areaDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&smaaAreaTex_)), "CreateSmaaAreaTex")) {
            return false;
        }
        const uint32_t areaPitch = AlignUp(128 * 2, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        auto areaUpDesc = BufferDesc(static_cast<uint64_t>(areaPitch) * 192);
        ComPtr<ID3D12Resource> areaUpload;
        if (!HrOk(device_->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &areaUpDesc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&areaUpload)), "CreateSmaaAreaUp")) {
            return false;
        }
        uint8_t* pArea = nullptr;
        areaUpload->Map(0, nullptr, reinterpret_cast<void**>(&pArea));
        for (uint32_t y = 0; y < 192; ++y) {
            std::memcpy(pArea + static_cast<size_t>(y) * areaPitch, areaBytes.data() + static_cast<size_t>(y) * 256, 256);
        }
        areaUpload->Unmap(0, nullptr);

        D3D12_TEXTURE_COPY_LOCATION aSrc{areaUpload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        aSrc.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8_UNORM, 128, 192, 1, areaPitch};
        D3D12_TEXTURE_COPY_LOCATION aDst{smaaAreaTex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};

        allocators_[0]->Reset();
        cmdList_->Reset(allocators_[0].Get(), nullptr);
        cmdList_->CopyTextureRegion(&aDst, 0, 0, 0, &aSrc, nullptr);
        auto ba = TransitionBarrier(smaaAreaTex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &ba);
        cmdList_->Close();
        ID3D12CommandList* aLists[] = {cmdList_.Get()};
        queue_->ExecuteCommandLists(1, aLists);
        WaitIdle();

        D3D12_SHADER_RESOURCE_VIEW_DESC aSrv{};
        aSrv.Format = DXGI_FORMAT_R8G8_UNORM;
        aSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        aSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        aSrv.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE ah = heapStart;
        ah.ptr += 13 * srvDescSize_;
        device_->CreateShaderResourceView(smaaAreaTex_.Get(), &aSrv, ah);
    }

    return true;
}

bool D3D12Upscaler::EnsureSmaaResources(uint32_t srcW, uint32_t srcH) {
    if (srcW == 0 || srcH == 0) return false;
    if (smaaEdgesTex_ && srcW <= smaaCapW_ && srcH <= smaaCapH_) return true;

    WaitIdle();
    smaaOutTex_.Reset();
    smaaBlendTex_.Reset();
    smaaEdgesTex_.Reset();

    smaaCapW_ = std::max(srcW, smaaCapW_);
    smaaCapH_ = std::max(srcH, smaaCapH_);

    auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
    auto eDesc = Tex2DDesc(DXGI_FORMAT_R8G8_UNORM, smaaCapW_, smaaCapH_, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto bDesc = Tex2DDesc(DXGI_FORMAT_R8G8B8A8_UNORM, smaaCapW_, smaaCapH_, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &eDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&smaaEdgesTex_)), "CreateSmaaEdges")) return false;
    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &bDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&smaaBlendTex_)), "CreateSmaaBlend")) return false;
    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &bDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&smaaOutTex_)), "CreateSmaaOut")) return false;

    smaaEdgesState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    smaaBlendState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    smaaOutState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    D3D12_CPU_DESCRIPTOR_HANDLE base = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    auto makeUav = [&](uint32_t slot, ID3D12Resource* res, DXGI_FORMAT fmt) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = fmt;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE h = base;
        h.ptr += slot * srvDescSize_;
        device_->CreateUnorderedAccessView(res, nullptr, &uav, h);
    };
    auto makeSrv = [&](uint32_t slot, ID3D12Resource* res, DXGI_FORMAT fmt) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = fmt;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE h = base;
        h.ptr += slot * srvDescSize_;
        device_->CreateShaderResourceView(res, &srv, h);
    };

    makeUav(7,  smaaEdgesTex_.Get(), DXGI_FORMAT_R8G8_UNORM);
    makeSrv(8,  smaaEdgesTex_.Get(), DXGI_FORMAT_R8G8_UNORM);
    makeUav(9,  smaaBlendTex_.Get(), DXGI_FORMAT_R8G8B8A8_UNORM);
    makeSrv(10, smaaBlendTex_.Get(), DXGI_FORMAT_R8G8B8A8_UNORM);
    makeUav(11, smaaOutTex_.Get(),   DXGI_FORMAT_R8G8B8A8_UNORM);
    makeSrv(12, smaaOutTex_.Get(),   DXGI_FORMAT_R8G8B8A8_UNORM);
    return true;
}

bool D3D12Upscaler::EnsureCnnResources(uint32_t srcW, uint32_t srcH) {
    if (srcW == 0 || srcH == 0) return false;

    if (!cnnWeightsCb_) {
        const uint64_t cbSize = AlignUp(static_cast<uint32_t>(sizeof(CnnWeightsCB)), 256);
        auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto hpUp  = HeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto cbDesc = BufferDesc(cbSize);
        if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &cbDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&cnnWeightsCb_)), "CreateCnnWeightsCB")) {
            return false;
        }
        ComPtr<ID3D12Resource> upBuf;
        if (!HrOk(device_->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &cbDesc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upBuf)), "CreateCnnWeightsUp")) {
            return false;
        }
        void* p = nullptr;
        upBuf->Map(0, nullptr, &p);
        std::memcpy(p, &kGameDetailCnnWeights, sizeof(CnnWeightsCB));
        upBuf->Unmap(0, nullptr);

        allocators_[0]->Reset();
        cmdList_->Reset(allocators_[0].Get(), nullptr);
        cmdList_->CopyBufferRegion(cnnWeightsCb_.Get(), 0, upBuf.Get(), 0, cbSize);
        auto b = TransitionBarrier(cnnWeightsCb_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
        cmdList_->ResourceBarrier(1, &b);
        cmdList_->Close();
        ID3D12CommandList* lists[] = {cmdList_.Get()};
        queue_->ExecuteCommandLists(1, lists);
        WaitIdle();
    }

    if (cnnFeat1_ && srcW <= cnnCapW_ && srcH <= cnnCapH_) return true;

    WaitIdle();
    cnnFeat2_.Reset();
    cnnFeat1_.Reset();

    cnnCapW_ = std::max(srcW, cnnCapW_);
    cnnCapH_ = std::max(srcH, cnnCapH_);

    auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
    auto fDesc = Tex2DDesc(DXGI_FORMAT_R16G16B16A16_FLOAT, cnnCapW_, cnnCapH_, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &fDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&cnnFeat1_)), "CreateCnnFeat1")) return false;
    if (!HrOk(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &fDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&cnnFeat2_)), "CreateCnnFeat2")) return false;

    cnnFeat1State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    cnnFeat2State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    D3D12_CPU_DESCRIPTOR_HANDLE base = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    auto makeUav = [&](uint32_t slot, ID3D12Resource* res) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        D3D12_CPU_DESCRIPTOR_HANDLE h = base;
        h.ptr += slot * srvDescSize_;
        device_->CreateUnorderedAccessView(res, nullptr, &uav, h);
    };
    auto makeSrv = [&](uint32_t slot, ID3D12Resource* res) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        D3D12_CPU_DESCRIPTOR_HANDLE h = base;
        h.ptr += slot * srvDescSize_;
        device_->CreateShaderResourceView(res, &srv, h);
    };

    makeUav(16, cnnFeat1_.Get()); makeSrv(17, cnnFeat1_.Get());
    makeUav(18, cnnFeat2_.Get()); makeSrv(19, cnnFeat2_.Get());
    return true;
}

bool D3D12Upscaler::CreateSwapChainAndDComp(HWND overlayHwnd) {
    ComPtr<IDXGIFactory4> factory4;
    if (!HrOk(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory4)), "CreateDXGIFactory2")) return false;

    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.Width = outWidth_;
    scd.Height = outHeight_;
    scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = kFrameSlots;
    scd.Scaling = DXGI_SCALING_STRETCH;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED;
    scd.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

    ComPtr<IDXGISwapChain1> sc1;
    if (!HrOk(factory4->CreateSwapChainForComposition(queue_.Get(), &scd, nullptr, &sc1), "CreateSwapChainForComposition")) {
        return false;
    }
    if (!HrOk(sc1.As(&swapChain_), "SwapChain3")) return false;

    swapChain_->SetMaximumFrameLatency(2);
    frameLatencyWaitable_ = swapChain_->GetFrameLatencyWaitableObject();

    D3D12_CPU_DESCRIPTOR_HANDLE rtvStart = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
    for (uint32_t i = 0; i < kFrameSlots; ++i) {
        if (!HrOk(swapChain_->GetBuffer(i, IID_PPV_ARGS(&backBuffers_[i])), "SwapChainGetBuffer")) return false;
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtvStart;
        h.ptr += i * rtvDescSize_;
        device_->CreateRenderTargetView(backBuffers_[i].Get(), nullptr, h);
    }

    if (!HrOk(DCompositionCreateDevice(nullptr, IID_PPV_ARGS(&dcompDevice_)), "DCompositionCreateDevice")) return false;
    if (!HrOk(dcompDevice_->CreateTargetForHwnd(overlayHwnd, TRUE, &dcompTarget_), "DCompCreateTarget")) return false;
    if (!HrOk(dcompDevice_->CreateVisual(&dcompVisual_), "DCompCreateVisual")) return false;
    if (!HrOk(dcompVisual_->SetContent(swapChain_.Get()), "DCompSetContent")) return false;
    if (!HrOk(dcompTarget_->SetRoot(dcompVisual_.Get()), "DCompSetRoot")) return false;
    if (!HrOk(dcompDevice_->Commit(), "DCompCommit")) return false;

    return true;
}

bool D3D12Upscaler::QueryLastPresentSyncQpc(int64_t& outSyncQpc, uint32_t& outRefreshCount) const {
    outSyncQpc = 0;
    outRefreshCount = 0;
    if (!swapChain_) return false;
    DXGI_FRAME_STATISTICS stats{};
    if (FAILED(swapChain_->GetFrameStatistics(&stats)) || stats.SyncRefreshCount == 0) {
        return false;
    }
    outSyncQpc = stats.SyncQPCTime.QuadPart;
    outRefreshCount = stats.SyncRefreshCount;
    return true;
}

void D3D12Upscaler::BindInputSlot(uint32_t slotIndex, ID3D12Resource* resource, DXGI_FORMAT srvFormat) {
    if (slotIndex >= kInputSlots || !resource) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = srvFormat;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    D3D12_CPU_DESCRIPTOR_HANDLE h = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += slotIndex * srvDescSize_;
    device_->CreateShaderResourceView(resource, &srv, h);
    boundInputs_[slotIndex] = resource;
}

void D3D12Upscaler::UpdateHudVertices(const char* text) {
    hudVertexCount_ = 0;
    if (!text || text[0] == '\0' || !hudVertexMapped_) return;

    auto* verts = reinterpret_cast<HudVertex*>(hudVertexMapped_);
    const float glyphW = 12.0f;
    const float glyphH = 16.0f;
    const float padX = 12.0f;
    const float padY = 8.0f;
    const float x0 = 16.0f;
    const float y0 = 16.0f;
    const size_t len = std::min<size_t>(std::strlen(text), kHudMaxQuads - 1);
    const float boxW = padX * 2.0f + static_cast<float>(len) * glyphW;
    const float boxH = padY * 2.0f + glyphH;

    auto emitQuad = [&](float px, float py, float pw, float ph, float u0, float v0, float u1, float v1,
                        float r, float g, float b, float a) {
        if (hudVertexCount_ + 6 > kHudMaxVertices) return;
        HudVertex* q = verts + hudVertexCount_;
        q[0] = {px,      py,      u0, v0, r, g, b, a};
        q[1] = {px + pw, py,      u1, v0, r, g, b, a};
        q[2] = {px,      py + ph, u0, v1, r, g, b, a};
        q[3] = {px + pw, py,      u1, v0, r, g, b, a};
        q[4] = {px + pw, py + ph, u1, v1, r, g, b, a};
        q[5] = {px,      py + ph, u0, v1, r, g, b, a};
        hudVertexCount_ += 6;
    };

    // Dark translucent backdrop (uv.x < 0 signals solid quad)
    emitQuad(x0, y0, boxW, boxH, -1.0f, 0.0f, -1.0f, 0.0f, 0.06f, 0.08f, 0.12f, 0.82f);

    for (size_t i = 0; i < len; ++i) {
        unsigned char uc = static_cast<unsigned char>(text[i]);
        uint32_t gIdx = (uc >= 32 && uc <= 126) ? (uc - 32) : 0;
        float u0 = static_cast<float>(gIdx * 8) / static_cast<float>(kFontTexW);
        float u1 = static_cast<float>(gIdx * 8 + 8) / static_cast<float>(kFontTexW);
        float px = x0 + padX + static_cast<float>(i) * glyphW;
        float py = y0 + padY;
        emitQuad(px, py, glyphW, glyphH, u0, 0.0f, u1, 1.0f, 0.45f, 0.96f, 0.65f, 1.0f);
    }
}

void D3D12Upscaler::WaitForFenceValue(uint64_t value) {
    if (value == 0 || !fence_) return;
    if (fence_->GetCompletedValue() < value) {
        fence_->SetEventOnCompletion(value, fenceEvent_);
        WaitForSingleObject(fenceEvent_, INFINITE);
    }
}

void D3D12Upscaler::WaitIdle() {
    if (!queue_ || !fence_) return;
    const uint64_t v = nextFenceValue_++;
    if (SUCCEEDED(queue_->Signal(fence_.Get(), v))) {
        WaitForFenceValue(v);
    }
}

bool D3D12Upscaler::ProcessFrame(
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
    GpuTimingResult& outTiming)
{
    if (!device_ || inputSlotIndex >= kInputSlots || !inputResource || srcWidth == 0 || srcHeight == 0) {
        return false;
    }

    if (boundInputs_[inputSlotIndex] != inputResource) {
        BindInputSlot(inputSlotIndex, inputResource);
    }

    const uint32_t slot = frameSlot_;
    WaitForFenceValue(slotFenceValues_[slot]);

    // Read resolved timestamps from the previous execution of this slot (3 frames ago)
    if (slotHasTimestamps_[slot] && queryMapped_) {
        const uint64_t t0 = queryMapped_[slot * 4 + 0];
        const uint64_t t1 = queryMapped_[slot * 4 + 1];
        const uint64_t t2 = queryMapped_[slot * 4 + 2];
        if (t1 > t0) {
            outTiming.smaaMs = (static_cast<double>(t1 - t0) * 1000.0) / static_cast<double>(timestampFreq_);
        } else {
            outTiming.smaaMs = 0.0;
        }
        if (t2 > t0) {
            outTiming.gpuUpscaleMs = (static_cast<double>(t2 - t0) * 1000.0) / static_cast<double>(timestampFreq_);
        }
    }

    const bool bypassAll = cfg.tuning.bypassUpscaler;
    const bool runSmaa = !bypassAll && (cfg.aaMode != AntiAliasingMode::Off);
    const bool smaaUltraSafe = (cfg.aaMode == AntiAliasingMode::SmaaUltraSafe);
    const bool runCnn  = !bypassAll && (cfg.preset == UpscalePreset::GameDetailCnn);
    if (runSmaa && (srcWidth > smaaCapW_ || srcHeight > smaaCapH_)) {
        if (!EnsureSmaaResources(srcWidth, srcHeight)) return false;
    }
    if (runCnn && (srcWidth > cnnCapW_ || srcHeight > cnnCapH_)) {
        if (!EnsureCnnResources(srcWidth, srcHeight)) return false;
    }

    if (extWaitFence && extWaitValue > 0) {
        queue_->Wait(extWaitFence, extWaitValue);
    }

    allocators_[slot]->Reset();
    cmdList_->Reset(allocators_[slot].Get(), nullptr);

    ID3D12DescriptorHeap* heaps[] = {srvUavHeap_.Get()};
    cmdList_->SetDescriptorHeaps(1, heaps);

    const RectI dstRect = ComputeAspectDestRect(srcWidth, srcHeight, outWidth_, outHeight_, cfg.aspectRatioLock);
    const bool useFp16 = supportsFp16_ && !cfg.forceFp32;

    // Timestamp begin
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 4 + 0);

    // Transition external input -> ALL_SHADER_RESOURCE (compute + RCAS split/bypass sampling)
    if (inputStateBeforeAfter != D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE) {
        auto b = TransitionBarrier(inputResource, inputStateBeforeAfter, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &b);
    }

    D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = srvUavHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE inSrv = gpuBase;
    inSrv.ptr += inputSlotIndex * srvDescSize_;

    uint32_t upscaleSrcSrvSlot = inputSlotIndex;

    // Optional Pass 0: SMAA at source resolution (720p)
    if (runSmaa) {
        D3D12_RESOURCE_BARRIER preBars[3]{};
        uint32_t nPre = 0;
        if (smaaEdgesState_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            preBars[nPre++] = TransitionBarrier(smaaEdgesTex_.Get(), smaaEdgesState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            smaaEdgesState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        if (smaaBlendState_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            preBars[nPre++] = TransitionBarrier(smaaBlendTex_.Get(), smaaBlendState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            smaaBlendState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        if (smaaOutState_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            preBars[nPre++] = TransitionBarrier(smaaOutTex_.Get(), smaaOutState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            smaaOutState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        if (nPre > 0) cmdList_->ResourceBarrier(nPre, preBars);

        SmaaCB smaaCb{};
        smaaCb.srcW = srcWidth;
        smaaCb.srcH = srcHeight;
        smaaCb.invSrcW = 1.0f / static_cast<float>(srcWidth);
        smaaCb.invSrcH = 1.0f / static_cast<float>(srcHeight);
        if (cfg.tuning.smaaOverride) {
            smaaCb.threshold = std::clamp(cfg.tuning.smaaThreshold, 0.01f, 0.50f);
            smaaCb.cornerRounding = std::clamp(cfg.tuning.smaaCornerRounding, 0.0f, 1.0f);
            smaaCb.maxSearchSteps = std::clamp(cfg.tuning.smaaMaxSearchSteps, 1u, 32u);
            const uint32_t diagSteps = std::clamp(cfg.tuning.smaaMaxDiagSteps, 0u, 16u);
            smaaCb.flagsAndDiag = diagSteps | 0x10000u;
            smaaCb.aaGuard = std::clamp(cfg.tuning.smaaAaGuard, 0.0f, 2.0f);
            smaaCb.uiProtect = std::clamp(cfg.tuning.smaaUiProtect, 0.0f, 1.0f);
        } else {
            smaaCb.threshold = smaaUltraSafe ? 0.08f : 0.10f;
            smaaCb.cornerRounding = smaaUltraSafe ? 0.15f : 0.20f;
            smaaCb.maxSearchSteps = smaaUltraSafe ? 24u : 16u;
            smaaCb.flagsAndDiag = 8u | 0x10000u;
            smaaCb.aaGuard = 1.0f;
            smaaCb.uiProtect = 1.0f;
        }

        const UINT gx = (srcWidth + 7) / 8;
        const UINT gy = (srcHeight + 7) / 8;

        auto hSlot = [&](uint32_t idx) {
            D3D12_GPU_DESCRIPTOR_HANDLE g = gpuBase;
            g.ptr += idx * srvDescSize_;
            return g;
        };

        // 0a. Edge detection
        cmdList_->SetComputeRootSignature(smaaRootSig_.Get());
        cmdList_->SetPipelineState(useFp16 ? smaaEdgePsoFp16_.Get() : smaaEdgePsoFp32_.Get());
        cmdList_->SetComputeRoot32BitConstants(0, 10, &smaaCb, 0);
        cmdList_->SetComputeRootDescriptorTable(1, inSrv);
        cmdList_->SetComputeRootDescriptorTable(2, hSlot(13));
        cmdList_->SetComputeRootDescriptorTable(3, hSlot(13));
        cmdList_->SetComputeRootDescriptorTable(4, hSlot(7));
        cmdList_->Dispatch(gx, gy, 1);

        auto bEdge = TransitionBarrier(smaaEdgesTex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &bEdge);
        smaaEdgesState_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        // 0b. Blending weights
        cmdList_->SetPipelineState(useFp16 ? smaaWeightsPsoFp16_.Get() : smaaWeightsPsoFp32_.Get());
        cmdList_->SetComputeRootDescriptorTable(1, hSlot(8));
        cmdList_->SetComputeRootDescriptorTable(2, hSlot(13));
        cmdList_->SetComputeRootDescriptorTable(3, hSlot(13));
        cmdList_->SetComputeRootDescriptorTable(4, hSlot(9));
        cmdList_->Dispatch(gx, gy, 1);

        auto bW = TransitionBarrier(smaaBlendTex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &bW);
        smaaBlendState_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        // 0c. Neighborhood blend + UI/text/texture protection -> smaaOutTex_
        cmdList_->SetPipelineState(useFp16 ? smaaBlendPsoFp16_.Get() : smaaBlendPsoFp32_.Get());
        cmdList_->SetComputeRootDescriptorTable(1, inSrv);
        cmdList_->SetComputeRootDescriptorTable(2, hSlot(10));
        cmdList_->SetComputeRootDescriptorTable(3, hSlot(8));
        cmdList_->SetComputeRootDescriptorTable(4, hSlot(11));
        cmdList_->Dispatch(gx, gy, 1);

        auto bOut = TransitionBarrier(smaaOutTex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &bOut);
        smaaOutState_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        upscaleSrcSrvSlot = 12;
    }

    // Timestamp SMAA end (always write slot*4+1 so t1==t0 when SMAA off)
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 4 + 1);

    // Pass 1: Either Game Detail CNN (4 tiled passes) or Fast EASU (1 pass), skipped on full bypass
    EasuCB easuCb{};
    easuCb.srcW = srcWidth;
    easuCb.srcH = srcHeight;
    easuCb.dstW = static_cast<uint32_t>(dstRect.width);
    easuCb.dstH = static_cast<uint32_t>(dstRect.height);
    easuCb.invSrcW = 1.0f / static_cast<float>(srcWidth);
    easuCb.invSrcH = 1.0f / static_cast<float>(srcHeight);
    easuCb.srcOverDstX = static_cast<float>(srcWidth) / static_cast<float>(dstRect.width);
    easuCb.srcOverDstY = static_cast<float>(srcHeight) / static_cast<float>(dstRect.height);
    easuCb.residualStrength = std::clamp(cfg.tuning.cnnResidualStrength, 0.0f, 3.0f);
    easuCb.easuBlendScale = std::clamp(cfg.tuning.cnnEasuBlendScale, 0.0f, 2.5f);
    easuCb.textGuardStrength = std::clamp(cfg.tuning.cnnTextGuardStrength, 0.0f, 1.0f);
    easuCb.antiRinging = std::clamp(cfg.tuning.cnnAntiRinging, 0.0f, 1.0f);

    if (!bypassAll) {
        // Transition intermediate -> UNORDERED_ACCESS
        if (intermediateState_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            auto b = TransitionBarrier(intermediateTex_.Get(), intermediateState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmdList_->ResourceBarrier(1, &b);
            intermediateState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }

        D3D12_GPU_DESCRIPTOR_HANDLE upInSrv = gpuBase;
        upInSrv.ptr += upscaleSrcSrvSlot * srvDescSize_;
        D3D12_GPU_DESCRIPTOR_HANDLE interUav = gpuBase;
        interUav.ptr += 4 * srvDescSize_;

        if (runCnn) {
            auto hSlot = [&](uint32_t idx) {
                D3D12_GPU_DESCRIPTOR_HANDLE g = gpuBase;
                g.ptr += idx * srvDescSize_;
                return g;
            };

            // Ensure feat1 & feat2 are UAV
            {
                D3D12_RESOURCE_BARRIER fBars[2]{};
                uint32_t nf = 0;
                if (cnnFeat1State_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    fBars[nf++] = TransitionBarrier(cnnFeat1_.Get(), cnnFeat1State_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cnnFeat1State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                }
                if (cnnFeat2State_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                    fBars[nf++] = TransitionBarrier(cnnFeat2_.Get(), cnnFeat2State_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    cnnFeat2State_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                }
                if (nf > 0) cmdList_->ResourceBarrier(nf, fBars);
            }

            const UINT gx720 = (srcWidth + 15) / 16;
            const UINT gy720 = (srcHeight + 15) / 16;
            const UINT gxOut = (easuCb.dstW + 15) / 16;
            const UINT gyOut = (easuCb.dstH + 15) / 16;

            cmdList_->SetComputeRootSignature(cnnRootSig_.Get());
            cmdList_->SetComputeRoot32BitConstants(0, 12, &easuCb, 0);
            cmdList_->SetComputeRootConstantBufferView(1, cnnWeightsCb_->GetGPUVirtualAddress());

            // L1: src -> feat1
            cmdList_->SetPipelineState(useFp16 ? cnnL1PsoFp16_.Get() : cnnL1PsoFp32_.Get());
            cmdList_->SetComputeRootDescriptorTable(2, upInSrv);
            cmdList_->SetComputeRootDescriptorTable(4, hSlot(16));
            cmdList_->Dispatch(gx720, gy720, 1);

            {
                auto b1 = TransitionBarrier(cnnFeat1_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmdList_->ResourceBarrier(1, &b1);
                cnnFeat1State_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }

            // Fused L2 + L3 + skip in groupshared SLM: feat1 -> feat2
            cmdList_->SetPipelineState(useFp16 ? cnnL2PsoFp16_.Get() : cnnL2PsoFp32_.Get());
            cmdList_->SetComputeRootDescriptorTable(2, hSlot(17));
            cmdList_->SetComputeRootDescriptorTable(4, hSlot(18));
            cmdList_->Dispatch(gx720, gy720, 1);

            {
                auto b2 = TransitionBarrier(cnnFeat2_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmdList_->ResourceBarrier(1, &b2);
                cnnFeat2State_ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }

            // L4 Reconstruction: groupshared 4x4 Lanczos2(src) + C^0 8->3 residual(feat2) -> intermediateTex_
            cmdList_->SetPipelineState(useFp16 ? cnnReconPsoFp16_.Get() : cnnReconPsoFp32_.Get());
            cmdList_->SetComputeRootDescriptorTable(2, upInSrv);
            cmdList_->SetComputeRootDescriptorTable(3, hSlot(19));
            cmdList_->SetComputeRootDescriptorTable(4, interUav);
            cmdList_->Dispatch(gxOut, gyOut, 1);
        } else {
            cmdList_->SetComputeRootSignature(easuRootSig_.Get());
            cmdList_->SetPipelineState(useFp16 ? easuPsoFp16_.Get() : easuPsoFp32_.Get());
            cmdList_->SetComputeRoot32BitConstants(0, 12, &easuCb, 0);
            cmdList_->SetComputeRootDescriptorTable(1, upInSrv);
            cmdList_->SetComputeRootDescriptorTable(2, interUav);
            cmdList_->Dispatch((easuCb.dstW + 7) / 8, (easuCb.dstH + 7) / 8, 1);
        }
    }

    // Transition intermediate -> PIXEL_SHADER_RESOURCE
    if (intermediateState_ != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        auto b = TransitionBarrier(intermediateTex_.Get(), intermediateState_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmdList_->ResourceBarrier(1, &b);
        intermediateState_ = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    }

    // Choose render target: swap-chain backbuffer OR offscreen target
    const bool useSwapChain = presentToSwapChain && (swapChain_ != nullptr);
    ID3D12Resource* rtRes = nullptr;
    D3D12_CPU_DESCRIPTOR_HANDLE rtvH = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
    if (useSwapChain) {
        const uint32_t bbIdx = swapChain_->GetCurrentBackBufferIndex();
        rtRes = backBuffers_[bbIdx].Get();
        rtvH.ptr += bbIdx * rtvDescSize_;
        auto b = TransitionBarrier(rtRes, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        cmdList_->ResourceBarrier(1, &b);
    } else {
        rtRes = offscreenOut_.Get();
        rtvH.ptr += 3 * rtvDescSize_;
        if (offscreenState_ != D3D12_RESOURCE_STATE_RENDER_TARGET) {
            auto b = TransitionBarrier(rtRes, offscreenState_, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmdList_->ResourceBarrier(1, &b);
            offscreenState_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
        }
    }

    // Pass 2: RCAS Pixel Shader (with optional A/B Split-Screen & Bypass)
    D3D12_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(outWidth_), static_cast<float>(outHeight_), 0.0f, 1.0f};
    D3D12_RECT sc{0, 0, static_cast<LONG>(outWidth_), static_cast<LONG>(outHeight_)};
    cmdList_->RSSetViewports(1, &vp);
    cmdList_->RSSetScissorRects(1, &sc);
    cmdList_->OMSetRenderTargets(1, &rtvH, FALSE, nullptr);
    cmdList_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    cmdList_->SetGraphicsRootSignature(rcasRootSig_.Get());
    cmdList_->SetPipelineState(useFp16 ? rcasPsoFp16_.Get() : rcasPsoFp32_.Get());

    RcasCB rcasCb{};
    rcasCb.dstOffX = dstRect.x;
    rcasCb.dstOffY = dstRect.y;
    rcasCb.dstW = dstRect.width;
    rcasCb.dstH = dstRect.height;
    rcasCb.srcW = easuCb.dstW;
    rcasCb.srcH = easuCb.dstH;
    rcasCb.sharpness = std::clamp(cfg.sharpness, 0.0f, 1.0f);
    rcasCb.maxLobe = std::clamp(cfg.tuning.rcasMaxLobe, 0.01f, 0.25f);
    rcasCb.highContrastGuard = std::clamp(cfg.tuning.rcasHighContrastGuard, 0.0f, 1.0f);
    rcasCb.noiseSuppression = std::clamp(cfg.tuning.rcasNoiseSuppression, 0.0f, 1.0f);
    rcasCb.compareMode = bypassAll ? 3u : static_cast<uint32_t>(cfg.tuning.splitMode);
    rcasCb.splitPos = std::clamp(cfg.tuning.splitPosition, 0.05f, 0.95f);
    rcasCb.rawSrcW = srcWidth;
    rcasCb.rawSrcH = srcHeight;
    cmdList_->SetGraphicsRoot32BitConstants(0, 16, &rcasCb, 0);

    D3D12_GPU_DESCRIPTOR_HANDLE interSrv = gpuBase;
    interSrv.ptr += 5 * srvDescSize_;
    cmdList_->SetGraphicsRootDescriptorTable(1, interSrv);
    cmdList_->SetGraphicsRootDescriptorTable(2, inSrv);
    cmdList_->DrawInstanced(3, 1, 0, 0);

    // Transition external input back -> inputStateBeforeAfter
    if (inputStateBeforeAfter != D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE) {
        auto b = TransitionBarrier(inputResource, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, inputStateBeforeAfter);
        cmdList_->ResourceBarrier(1, &b);
    }

    // Pass 3: Optional HUD overlay
    if (cfg.showHud && hudText && hudText[0] != '\0') {
        UpdateHudVertices(hudText);
        if (hudVertexCount_ > 0) {
            cmdList_->SetGraphicsRootSignature(hudRootSig_.Get());
            cmdList_->SetPipelineState(hudPso_.Get());
            HudCB hcb{1.0f / static_cast<float>(outWidth_), 1.0f / static_cast<float>(outHeight_), 0.0f, 0.0f};
            cmdList_->SetGraphicsRoot32BitConstants(0, 4, &hcb, 0);
            D3D12_GPU_DESCRIPTOR_HANDLE fontSrv = gpuBase;
            fontSrv.ptr += 6 * srvDescSize_;
            cmdList_->SetGraphicsRootDescriptorTable(1, fontSrv);

            D3D12_VERTEX_BUFFER_VIEW vbv{};
            vbv.BufferLocation = hudVertexBuf_->GetGPUVirtualAddress();
            vbv.SizeInBytes = hudVertexCount_ * sizeof(HudVertex);
            vbv.StrideInBytes = sizeof(HudVertex);
            cmdList_->IASetVertexBuffers(0, 1, &vbv);
            cmdList_->DrawInstanced(hudVertexCount_, 1, 0, 0);
        }
    }

    // Timestamp end
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 4 + 2);
    cmdList_->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 4, 3,
        queryReadback_.Get(), sizeof(uint64_t) * slot * 4);
    slotHasTimestamps_[slot] = true;

    if (useSwapChain) {
        if (copyToReadback && readbackBuf_) {
            auto b1 = TransitionBarrier(rtRes, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmdList_->ResourceBarrier(1, &b1);
            D3D12_TEXTURE_COPY_LOCATION srcLoc{rtRes, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
            D3D12_TEXTURE_COPY_LOCATION dstLoc{readbackBuf_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dstLoc.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, outWidth_, outHeight_, 1, readbackRowPitch_};
            cmdList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
            auto b2 = TransitionBarrier(rtRes, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
            cmdList_->ResourceBarrier(1, &b2);
        } else {
            auto b = TransitionBarrier(rtRes, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
            cmdList_->ResourceBarrier(1, &b);
        }
    } else if (copyToReadback && readbackBuf_) {
        auto b = TransitionBarrier(rtRes, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmdList_->ResourceBarrier(1, &b);
        offscreenState_ = D3D12_RESOURCE_STATE_COPY_SOURCE;

        D3D12_TEXTURE_COPY_LOCATION srcLoc{rtRes, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
        D3D12_TEXTURE_COPY_LOCATION dstLoc{readbackBuf_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dstLoc.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, outWidth_, outHeight_, 1, readbackRowPitch_};
        cmdList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    }

    if (!HrOk(cmdList_->Close(), "CmdListClose")) return false;

    ID3D12CommandList* lists[] = {cmdList_.Get()};
    queue_->ExecuteCommandLists(1, lists);

    if (useSwapChain) {
        swapChain_->Present(1, 0);
    }

    const uint64_t fv = nextFenceValue_++;
    queue_->Signal(fence_.Get(), fv);
    slotFenceValues_[slot] = fv;

    if (!useSwapChain || copyToReadback) {
        // Headless/readback callers expect immediate timestamp & pixel availability
        WaitForFenceValue(fv);
        if (queryMapped_) {
            const uint64_t t0 = queryMapped_[slot * 4 + 0];
            const uint64_t t1 = queryMapped_[slot * 4 + 1];
            const uint64_t t2 = queryMapped_[slot * 4 + 2];
            outTiming.smaaMs = (t1 > t0) ? ((static_cast<double>(t1 - t0) * 1000.0) / static_cast<double>(timestampFreq_)) : 0.0;
            if (t2 > t0) {
                outTiming.gpuUpscaleMs = (static_cast<double>(t2 - t0) * 1000.0) / static_cast<double>(timestampFreq_);
            }
        }
    }

    QueryAdapterMemoryMB(adapter_.Get(), outTiming.localMemMB, outTiming.sharedMemMB);
    frameSlot_ = (frameSlot_ + 1) % kFrameSlots;
    return true;
}

bool D3D12Upscaler::ReadbackLastFrameBGRA(std::vector<uint8_t>& outBGRA) {
    outBGRA.resize(static_cast<size_t>(outWidth_) * outHeight_ * 4);
    return ReadbackLastFrameBGRA(outBGRA.data(), outBGRA.size());
}

bool D3D12Upscaler::ReadbackLastFrameBGRA(uint8_t* dstBGRA, size_t dstBytes) {
    if (!readbackBuf_ || !dstBGRA || dstBytes < static_cast<size_t>(outWidth_) * outHeight_ * 4) return false;
    WaitIdle();

    void* mapped = nullptr;
    D3D12_RANGE range{0, static_cast<SIZE_T>(readbackRowPitch_) * outHeight_};
    if (FAILED(readbackBuf_->Map(0, &range, &mapped))) return false;

    const auto* src = reinterpret_cast<const uint8_t*>(mapped);
    const size_t rowBytes = static_cast<size_t>(outWidth_) * 4;
    for (uint32_t y = 0; y < outHeight_; ++y) {
        std::memcpy(dstBGRA + y * rowBytes, src + static_cast<size_t>(y) * readbackRowPitch_, rowBytes);
    }
    D3D12_RANGE empty{0, 0};
    readbackBuf_->Unmap(0, &empty);
    return true;
}

ID3D12Resource* D3D12Upscaler::EnsureTestInputTexture(uint32_t width, uint32_t height, const uint8_t* bgraData) {
    if (!device_ || width == 0 || height == 0 || !bgraData) return nullptr;

    const uint32_t rowPitch = AlignUp(width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    if (!testInputTex_ || testInputW_ != width || testInputH_ != height) {
        WaitIdle();
        testInputTex_.Reset();
        testInputUpload_.Reset();
        testInputW_ = width;
        testInputH_ = height;

        auto hpDef = HeapProps(D3D12_HEAP_TYPE_DEFAULT);
        auto desc = Tex2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, width, height, D3D12_RESOURCE_FLAG_NONE);
        if (FAILED(device_->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&testInputTex_)))) {
            return nullptr;
        }

        auto hpUp = HeapProps(D3D12_HEAP_TYPE_UPLOAD);
        auto upDesc = BufferDesc(static_cast<uint64_t>(rowPitch) * height);
        if (FAILED(device_->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &upDesc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&testInputUpload_)))) {
            return nullptr;
        }
        BindInputSlot(0, testInputTex_.Get(), DXGI_FORMAT_B8G8R8A8_UNORM);
    }

    uint8_t* mapped = nullptr;
    if (FAILED(testInputUpload_->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) return nullptr;
    const size_t srcRowBytes = static_cast<size_t>(width) * 4;
    for (uint32_t y = 0; y < height; ++y) {
        std::memcpy(mapped + static_cast<size_t>(y) * rowPitch, bgraData + y * srcRowBytes, srcRowBytes);
    }
    testInputUpload_->Unmap(0, nullptr);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{testInputUpload_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    srcLoc.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, width, height, 1, rowPitch};
    D3D12_TEXTURE_COPY_LOCATION dstLoc{testInputTex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};

    allocators_[0]->Reset();
    cmdList_->Reset(allocators_[0].Get(), nullptr);
    auto b1 = TransitionBarrier(testInputTex_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    cmdList_->ResourceBarrier(1, &b1);
    cmdList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    auto b2 = TransitionBarrier(testInputTex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    cmdList_->ResourceBarrier(1, &b2);
    cmdList_->Close();

    ID3D12CommandList* lists[] = {cmdList_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    WaitIdle();
    return testInputTex_.Get();
}

} // namespace xeniphs
