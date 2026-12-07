#include "bench/cross_adapter_bridge.h"
#include <algorithm>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

namespace {

uint64_t AlignUp64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

} // namespace

CrossAdapterBridge::~CrossAdapterBridge() {
    Shutdown();
}

bool CrossAdapterBridge::Init(
    ID3D11Device* srcD3d11Device,
    HANDLE srcSharedTexHandle,
    IDXGIAdapter1* srcAdapter,
    ID3D12Device* dstD3d12Device,
    uint32_t width,
    uint32_t height)
{
    Shutdown();
    if (!srcD3d11Device || !srcSharedTexHandle || !srcAdapter || !dstD3d12Device || width == 0 || height == 0) {
        return false;
    }

    width_ = width;
    height_ = height;
    dstD12Dev_ = dstD3d12Device;

    if (!HrOk(srcD3d11Device->QueryInterface(IID_PPV_ARGS(&srcD11Dev5_)), "BridgeD11Dev5")) return false;
    ComPtr<ID3D11DeviceContext> ctx;
    srcD3d11Device->GetImmediateContext(&ctx);
    if (!HrOk(ctx.As(&srcD11Ctx4_), "BridgeD11Ctx4")) return false;

    if (!HrOk(D3D12CreateDevice(srcAdapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&srcD12Dev_)), "BridgeSrcD12Dev")) {
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (!HrOk(srcD12Dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&srcQueue_)), "BridgeSrcQueue")) return false;
    if (!HrOk(dstD12Dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&dstQueue_)), "BridgeDstQueue")) return false;
    dstQueue_->GetTimestampFrequency(&dstTimestampFreq_);
    if (dstTimestampFreq_ == 0) dstTimestampFreq_ = 1;

    for (uint32_t i = 0; i < kRingSize; ++i) {
        if (!HrOk(srcD12Dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&srcAlloc_[i])), "BridgeSrcAlloc")) return false;
        if (!HrOk(dstD12Dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&dstAlloc_[i])), "BridgeDstAlloc")) return false;
        dstSlotReadyVal_[i] = 0;
        dstSlotHasTs_[i] = false;
    }
    if (!HrOk(srcD12Dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, srcAlloc_[0].Get(), nullptr, IID_PPV_ARGS(&srcCmd_)), "BridgeSrcCmd")) return false;
    srcCmd_->Close();
    if (!HrOk(dstD12Dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, dstAlloc_[0].Get(), nullptr, IID_PPV_ARGS(&dstCmd_)), "BridgeDstCmd")) return false;
    dstCmd_->Close();

    // Open D3D11 source NT handle on srcD12Dev_ + shared D3D11->D3D12 fence
    if (!HrOk(srcD12Dev_->OpenSharedHandle(srcSharedTexHandle, IID_PPV_ARGS(&srcOpenedTex_)), "BridgeOpenSrcTex")) return false;
    if (!HrOk(srcD12Dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&srcD11To12Fence_)), "BridgeSrcD11Fence")) return false;
    HANDLE f11 = nullptr;
    if (!HrOk(srcD12Dev_->CreateSharedHandle(srcD11To12Fence_.Get(), nullptr, GENERIC_ALL, nullptr, &f11), "BridgeSrcD11FenceHandle")) return false;
    HRESULT hrOpen11 = srcD11Dev5_->OpenSharedFence(f11, IID_PPV_ARGS(&srcD11Fence_));
    CloseHandle(f11);
    if (!HrOk(hrOpen11, "BridgeOpenD11Fence")) return false;

    // Cross-adapter fence shared between srcD12Dev_ and dstD12Dev_
    if (!HrOk(srcD12Dev_->CreateFence(0, D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER,
        IID_PPV_ARGS(&srcCrossFence_)), "BridgeCreateCrossFence")) {
        return false;
    }
    HANDLE cfh = nullptr;
    if (!HrOk(srcD12Dev_->CreateSharedHandle(srcCrossFence_.Get(), nullptr, GENERIC_ALL, nullptr, &cfh), "BridgeCrossFenceHandle")) return false;
    HRESULT hrCf = dstD12Dev_->OpenSharedHandle(cfh, IID_PPV_ARGS(&dstCrossFence_));
    CloseHandle(cfh);
    if (!HrOk(hrCf, "BridgeOpenCrossFenceDst")) return false;

    if (!HrOk(dstD12Dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&dstReadyFence_)), "BridgeDstReadyFence")) return false;
    waitEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!waitEvent_) return false;

    // Cross-adapter shared buffer (universal across GTX 1650 & Iris Xe even when CrossAdapterRowMajorTextureSupported == 0)
    const uint32_t crossRowPitch = static_cast<uint32_t>(AlignUp64(static_cast<uint64_t>(width_) * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    const uint64_t crossBufBytes = static_cast<uint64_t>(crossRowPitch) * height_;

    D3D12_RESOURCE_DESC crossDesc{};
    crossDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    crossDesc.Width = crossBufBytes;
    crossDesc.Height = 1;
    crossDesc.DepthOrArraySize = 1;
    crossDesc.MipLevels = 1;
    crossDesc.Format = DXGI_FORMAT_UNKNOWN;
    crossDesc.SampleDesc.Count = 1;
    crossDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    crossDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;

    const uint64_t heapBytes = AlignUp64(crossBufBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);

    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = heapBytes;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER | D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES;

    D3D12_HEAP_PROPERTIES localHp{};
    localHp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC localDesc{};
    localDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    localDesc.Width = width_;
    localDesc.Height = height_;
    localDesc.DepthOrArraySize = 1;
    localDesc.MipLevels = 1;
    localDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    localDesc.SampleDesc.Count = 1;
    localDesc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    localDesc.Flags = D3D12_RESOURCE_FLAG_NONE;

    for (uint32_t i = 0; i < kRingSize; ++i) {
        if (!HrOk(srcD12Dev_->CreateHeap(&hd, IID_PPV_ARGS(&srcCrossHeaps_[i])), "BridgeCreateCrossHeap")) return false;
        if (!HrOk(srcD12Dev_->CreatePlacedResource(srcCrossHeaps_[i].Get(), 0, &crossDesc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&srcCrossTex_[i])), "BridgeSrcPlaced")) return false;

        HANDLE hHeap = nullptr;
        if (!HrOk(srcD12Dev_->CreateSharedHandle(srcCrossHeaps_[i].Get(), nullptr, GENERIC_ALL, nullptr, &hHeap), "BridgeHeapHandle")) return false;
        HRESULT hrHeap = dstD12Dev_->OpenSharedHandle(hHeap, IID_PPV_ARGS(&dstCrossHeaps_[i]));
        CloseHandle(hHeap);
        if (!HrOk(hrHeap, "BridgeOpenHeapDst")) return false;

        if (!HrOk(dstD12Dev_->CreatePlacedResource(dstCrossHeaps_[i].Get(), 0, &crossDesc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&dstCrossTex_[i])), "BridgeDstPlaced")) return false;

        if (!HrOk(dstD12Dev_->CreateCommittedResource(&localHp, D3D12_HEAP_FLAG_NONE, &localDesc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&dstLocalTex_[i])), "BridgeDstLocalTex")) return false;
    }

    // Timestamp query heap on dst
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = kRingSize * 2;
    if (!HrOk(dstD12Dev_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&dstQueryHeap_)), "BridgeQueryHeap")) return false;

    D3D12_HEAP_PROPERTIES rbHp{};
    rbHp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rbDesc{};
    rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbDesc.Width = sizeof(uint64_t) * kRingSize * 2;
    rbDesc.Height = 1;
    rbDesc.DepthOrArraySize = 1;
    rbDesc.MipLevels = 1;
    rbDesc.SampleDesc.Count = 1;
    rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (!HrOk(dstD12Dev_->CreateCommittedResource(&rbHp, D3D12_HEAP_FLAG_NONE, &rbDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&dstQueryReadback_)), "BridgeQueryRB")) return false;
    if (!HrOk(dstQueryReadback_->Map(0, nullptr, reinterpret_cast<void**>(&dstQueryMapped_)), "BridgeMapQueryRB")) return false;
    std::memset(dstQueryMapped_, 0, sizeof(uint64_t) * kRingSize * 2);

    return true;
}

void CrossAdapterBridge::WaitIdle() {
    if (srcQueue_ && srcCrossFence_) {
        const uint64_t v = nextCrossVal_++;
        if (SUCCEEDED(srcQueue_->Signal(srcCrossFence_.Get(), v))) {
            if (srcCrossFence_->GetCompletedValue() < v && waitEvent_) {
                srcCrossFence_->SetEventOnCompletion(v, waitEvent_);
                WaitForSingleObject(waitEvent_, INFINITE);
            }
        }
    }
    if (dstQueue_ && dstReadyFence_) {
        const uint64_t v = nextDstReadyVal_++;
        if (SUCCEEDED(dstQueue_->Signal(dstReadyFence_.Get(), v))) {
            if (dstReadyFence_->GetCompletedValue() < v && waitEvent_) {
                dstReadyFence_->SetEventOnCompletion(v, waitEvent_);
                WaitForSingleObject(waitEvent_, INFINITE);
            }
        }
    }
}

void CrossAdapterBridge::Shutdown() {
    WaitIdle();
    if (dstQueryMapped_ && dstQueryReadback_) {
        dstQueryReadback_->Unmap(0, nullptr);
        dstQueryMapped_ = nullptr;
    }
    if (waitEvent_) {
        CloseHandle(waitEvent_);
        waitEvent_ = nullptr;
    }
    dstQueryReadback_.Reset();
    dstQueryHeap_.Reset();
    dstReadyFence_.Reset();
    for (auto& t : dstLocalTex_) t.Reset();
    dstCmd_.Reset();
    for (auto& a : dstAlloc_) a.Reset();
    dstQueue_.Reset();

    dstCrossFence_.Reset();
    srcCrossFence_.Reset();
    for (auto& t : dstCrossTex_) t.Reset();
    for (auto& h : dstCrossHeaps_) h.Reset();
    for (auto& t : srcCrossTex_) t.Reset();
    for (auto& h : srcCrossHeaps_) h.Reset();

    srcD11To12Fence_.Reset();
    srcOpenedTex_.Reset();
    srcCmd_.Reset();
    for (auto& a : srcAlloc_) a.Reset();
    srcQueue_.Reset();
    srcD12Dev_.Reset();
    srcD11Fence_.Reset();
    srcD11Ctx4_.Reset();
    srcD11Dev5_.Reset();
    dstD12Dev_ = nullptr;
}

bool CrossAdapterBridge::TransferFrame(
    ID3D11DeviceContext* srcD3d11Ctx,
    uint32_t& outDstSlot,
    ID3D12Resource*& outDstLocalTex,
    ID3D12Fence*& outDstReadyFence,
    uint64_t& outDstReadyValue,
    double& outCopyMs)
{
    outCopyMs = 0.0;
    if (!srcD3d11Ctx || !srcD12Dev_ || !dstD12Dev_) return false;

    const uint32_t slot = nextSlot_;
    nextSlot_ = (nextSlot_ + 1) % kRingSize;

    // Wait for previous use of this slot to finish on dst before overwriting cross-adapter heap
    if (dstSlotReadyVal_[slot] > 0 && dstReadyFence_->GetCompletedValue() < dstSlotReadyVal_[slot]) {
        dstReadyFence_->SetEventOnCompletion(dstSlotReadyVal_[slot], waitEvent_);
        WaitForSingleObject(waitEvent_, INFINITE);
    }
    if (dstSlotHasTs_[slot] && dstQueryMapped_) {
        const uint64_t t0 = dstQueryMapped_[slot * 2 + 0];
        const uint64_t t1 = dstQueryMapped_[slot * 2 + 1];
        if (t1 > t0) {
            outCopyMs = (static_cast<double>(t1 - t0) * 1000.0) / static_cast<double>(dstTimestampFreq_);
        }
    }

    // 1. Signal D3D11 completion
    const uint64_t d11Val = nextSrcD11Val_++;
    srcD11Ctx4_->Signal(srcD11Fence_.Get(), d11Val);
    srcD3d11Ctx->Flush();

    // 2. GTX 1650 D3D12: wait D3D11, copy to cross-adapter row-major texture, signal cross fence
    srcQueue_->Wait(srcD11To12Fence_.Get(), d11Val);
    srcAlloc_[slot]->Reset();
    srcCmd_->Reset(srcAlloc_[slot].Get(), nullptr);

    const uint32_t crossRowPitch = static_cast<uint32_t>(AlignUp64(static_cast<uint64_t>(width_) * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));

    D3D12_RESOURCE_BARRIER sBars[2]{
        Transition(srcOpenedTex_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
        Transition(srcCrossTex_[slot].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    srcCmd_->ResourceBarrier(2, sBars);
    D3D12_TEXTURE_COPY_LOCATION srcLoc{srcOpenedTex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
    D3D12_TEXTURE_COPY_LOCATION dstLoc{srcCrossTex_[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dstLoc.PlacedFootprint.Offset = 0;
    dstLoc.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, width_, height_, 1, crossRowPitch};
    srcCmd_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    D3D12_RESOURCE_BARRIER sBarsOut[2]{
        Transition(srcOpenedTex_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
        Transition(srcCrossTex_[slot].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
    };
    srcCmd_->ResourceBarrier(2, sBarsOut);
    srcCmd_->Close();
    ID3D12CommandList* sLists[] = {srcCmd_.Get()};
    srcQueue_->ExecuteCommandLists(1, sLists);

    const uint64_t crossVal = nextCrossVal_++;
    srcQueue_->Signal(srcCrossFence_.Get(), crossVal);

    // 3. Iris Xe D3D12: wait cross fence, copy cross-adapter buffer -> local optimal texture (with GPU timestamps)
    dstQueue_->Wait(dstCrossFence_.Get(), crossVal);
    dstAlloc_[slot]->Reset();
    dstCmd_->Reset(dstAlloc_[slot].Get(), nullptr);
    dstCmd_->EndQuery(dstQueryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 0);

    D3D12_RESOURCE_BARRIER dBars[2]{
        Transition(dstCrossTex_[slot].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
        Transition(dstLocalTex_[slot].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    dstCmd_->ResourceBarrier(2, dBars);
    D3D12_TEXTURE_COPY_LOCATION dcSrc{dstCrossTex_[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    dcSrc.PlacedFootprint.Offset = 0;
    dcSrc.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, width_, height_, 1, crossRowPitch};
    D3D12_TEXTURE_COPY_LOCATION dcDst{dstLocalTex_[slot].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
    dstCmd_->CopyTextureRegion(&dcDst, 0, 0, 0, &dcSrc, nullptr);
    D3D12_RESOURCE_BARRIER dBarsOut[2]{
        Transition(dstCrossTex_[slot].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
        Transition(dstLocalTex_[slot].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
    };
    dstCmd_->ResourceBarrier(2, dBarsOut);

    dstCmd_->EndQuery(dstQueryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 1);
    dstCmd_->ResolveQueryData(dstQueryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2, 2,
        dstQueryReadback_.Get(), sizeof(uint64_t) * slot * 2);
    dstSlotHasTs_[slot] = true;

    dstCmd_->Close();
    ID3D12CommandList* dLists[] = {dstCmd_.Get()};
    dstQueue_->ExecuteCommandLists(1, dLists);

    const uint64_t readyVal = nextDstReadyVal_++;
    dstQueue_->Signal(dstReadyFence_.Get(), readyVal);
    dstSlotReadyVal_[slot] = readyVal;

    outDstSlot = slot;
    outDstLocalTex = dstLocalTex_[slot].Get();
    outDstReadyFence = dstReadyFence_.Get();
    outDstReadyValue = readyVal;
    return true;
}

} // namespace xeniphs
