#include "upscaler/d3d12_upscaler.h"
#include "upscaler/hud_font.h"
#include "common/gpu_selector.h"

#include "kShaderEasuFp16.h"
#include "kShaderEasuFp32.h"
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
};

struct RcasCB {
    int32_t dstOffX;
    int32_t dstOffY;
    int32_t dstW;
    int32_t dstH;
    uint32_t srcW;
    uint32_t srcH;
    float sharpness;
    float pad;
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
    srvDesc.NumDescriptors = 16;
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

    hudPso_.Reset();
    hudRootSig_.Reset();
    rcasPsoFp32_.Reset();
    rcasPsoFp16_.Reset();
    rcasRootSig_.Reset();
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
        params[0].Constants = {0, 0, 8};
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

    // 2. RCAS Graphics Root Signature: [0] 8 root constants b0, [1] table t0
    {
        D3D12_DESCRIPTOR_RANGE1 rSrv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE, 0};
        D3D12_ROOT_PARAMETER1 params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 8};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &rSrv};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
        rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
        rsd.Desc_1_1.NumParameters = 2;
        rsd.Desc_1_1.pParameters = params;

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

    // Timestamp query heap & persistently mapped readback
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = kFrameSlots * 2;
    if (!HrOk(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap_)), "CreateQueryHeap")) return false;

    auto qrbDesc = BufferDesc(sizeof(uint64_t) * kFrameSlots * 2);
    if (!HrOk(device_->CreateCommittedResource(&hpRead, D3D12_HEAP_FLAG_NONE, &qrbDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&queryReadback_)), "CreateQueryReadback")) {
        return false;
    }
    if (!HrOk(queryReadback_->Map(0, nullptr, reinterpret_cast<void**>(&queryMapped_)), "MapQueryReadback")) return false;
    std::memset(queryMapped_, 0, sizeof(uint64_t) * kFrameSlots * 2);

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

    swapChain_->SetMaximumFrameLatency(adapterInfo_.isDiscrete ? 2 : 1);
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
        const uint64_t t0 = queryMapped_[slot * 2 + 0];
        const uint64_t t1 = queryMapped_[slot * 2 + 1];
        if (t1 > t0) {
            outTiming.gpuUpscaleMs = (static_cast<double>(t1 - t0) * 1000.0) / static_cast<double>(timestampFreq_);
        }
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
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 0);

    // Transition input -> NON_PIXEL_SHADER_RESOURCE and intermediate -> UNORDERED_ACCESS
    {
        D3D12_RESOURCE_BARRIER bars[2]{};
        uint32_t n = 0;
        if (inputStateBeforeAfter != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
            bars[n++] = TransitionBarrier(inputResource, inputStateBeforeAfter, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        if (intermediateState_ != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            bars[n++] = TransitionBarrier(intermediateTex_.Get(), intermediateState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            intermediateState_ = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        if (n > 0) cmdList_->ResourceBarrier(n, bars);
    }

    // Pass 1: EASU Compute
    cmdList_->SetComputeRootSignature(easuRootSig_.Get());
    cmdList_->SetPipelineState(useFp16 ? easuPsoFp16_.Get() : easuPsoFp32_.Get());

    EasuCB easuCb{};
    easuCb.srcW = srcWidth;
    easuCb.srcH = srcHeight;
    easuCb.dstW = static_cast<uint32_t>(dstRect.width);
    easuCb.dstH = static_cast<uint32_t>(dstRect.height);
    easuCb.invSrcW = 1.0f / static_cast<float>(srcWidth);
    easuCb.invSrcH = 1.0f / static_cast<float>(srcHeight);
    easuCb.srcOverDstX = static_cast<float>(srcWidth) / static_cast<float>(dstRect.width);
    easuCb.srcOverDstY = static_cast<float>(srcHeight) / static_cast<float>(dstRect.height);
    cmdList_->SetComputeRoot32BitConstants(0, 8, &easuCb, 0);

    D3D12_GPU_DESCRIPTOR_HANDLE gpuBase = srvUavHeap_->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE inSrv = gpuBase;
    inSrv.ptr += inputSlotIndex * srvDescSize_;
    D3D12_GPU_DESCRIPTOR_HANDLE interUav = gpuBase;
    interUav.ptr += 4 * srvDescSize_;
    cmdList_->SetComputeRootDescriptorTable(1, inSrv);
    cmdList_->SetComputeRootDescriptorTable(2, interUav);

    cmdList_->Dispatch((easuCb.dstW + 7) / 8, (easuCb.dstH + 7) / 8, 1);

    // Transition intermediate -> PIXEL_SHADER_RESOURCE, input -> inputStateBeforeAfter
    {
        D3D12_RESOURCE_BARRIER bars[2]{};
        uint32_t n = 0;
        bars[n++] = TransitionBarrier(intermediateTex_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        intermediateState_ = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        if (inputStateBeforeAfter != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
            bars[n++] = TransitionBarrier(inputResource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, inputStateBeforeAfter);
        }
        cmdList_->ResourceBarrier(n, bars);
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

    // Pass 2: RCAS Pixel Shader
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
    cmdList_->SetGraphicsRoot32BitConstants(0, 8, &rcasCb, 0);

    D3D12_GPU_DESCRIPTOR_HANDLE interSrv = gpuBase;
    interSrv.ptr += 5 * srvDescSize_;
    cmdList_->SetGraphicsRootDescriptorTable(1, interSrv);
    cmdList_->DrawInstanced(3, 1, 0, 0);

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
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 1);
    cmdList_->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2, 2,
        queryReadback_.Get(), sizeof(uint64_t) * slot * 2);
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
            const uint64_t t0 = queryMapped_[slot * 2 + 0];
            const uint64_t t1 = queryMapped_[slot * 2 + 1];
            if (t1 > t0) {
                outTiming.gpuUpscaleMs = (static_cast<double>(t1 - t0) * 1000.0) / static_cast<double>(timestampFreq_);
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
