#pragma once

#include "common/types.h"
#include <d3d11_4.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <array>
#include <cstdint>

namespace xeniphs {

// Explicit D3D12 cross-adapter transfer bridge (e.g. GTX 1650 D3D11/D2D -> GTX 1650 D3D12 -> Cross-Adapter Shared Heap -> Iris Xe local texture).
// Preallocates a 2-slot ring; zero per-frame heap allocations.
class CrossAdapterBridge {
public:
    static constexpr uint32_t kRingSize = 3;

    CrossAdapterBridge() = default;
    ~CrossAdapterBridge();

    CrossAdapterBridge(const CrossAdapterBridge&) = delete;
    CrossAdapterBridge& operator=(const CrossAdapterBridge&) = delete;

    bool Init(
        ID3D11Device* srcD3d11Device,
        HANDLE srcSharedTexHandle,
        IDXGIAdapter1* srcAdapter,
        ID3D12Device* dstD3d12Device,
        uint32_t width,
        uint32_t height);

    void Shutdown();

    // Signals from srcD3d11Device, copies to cross-adapter row-major texture on srcAdapter,
    // then copies into local optimal texture on dstD3d12Device and records GPU copy timestamp ms.
    bool TransferFrame(
        ID3D11DeviceContext* srcD3d11Ctx,
        uint32_t& outDstSlot,
        ID3D12Resource*& outDstLocalTex,
        ID3D12Fence*& outDstReadyFence,
        uint64_t& outDstReadyValue,
        double& outCopyMs);

    void WaitIdle();

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t nextSlot_ = 0;

    // Source adapter (GTX 1650)
    Microsoft::WRL::ComPtr<ID3D11Device5> srcD11Dev5_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> srcD11Ctx4_;
    Microsoft::WRL::ComPtr<ID3D11Fence> srcD11Fence_;

    Microsoft::WRL::ComPtr<ID3D12Device> srcD12Dev_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> srcQueue_;
    std::array<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>, kRingSize> srcAlloc_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> srcCmd_;
    Microsoft::WRL::ComPtr<ID3D12Resource> srcOpenedTex_;
    Microsoft::WRL::ComPtr<ID3D12Fence> srcD11To12Fence_;
    uint64_t nextSrcD11Val_ = 1;

    // Cross-adapter shared heaps + placed row-major textures + fence
    std::array<Microsoft::WRL::ComPtr<ID3D12Heap>, kRingSize> srcCrossHeaps_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kRingSize> srcCrossTex_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Heap>, kRingSize> dstCrossHeaps_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kRingSize> dstCrossTex_;
    Microsoft::WRL::ComPtr<ID3D12Fence> srcCrossFence_;
    Microsoft::WRL::ComPtr<ID3D12Fence> dstCrossFence_;
    uint64_t nextCrossVal_ = 1;

    // Destination adapter (Intel Iris Xe)
    ID3D12Device* dstD12Dev_ = nullptr; // non-owning
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> dstQueue_;
    std::array<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>, kRingSize> dstAlloc_;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> dstCmd_;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kRingSize> dstLocalTex_;
    Microsoft::WRL::ComPtr<ID3D12Fence> dstReadyFence_;
    std::array<uint64_t, kRingSize> dstSlotReadyVal_{};
    uint64_t nextDstReadyVal_ = 1;
    HANDLE waitEvent_ = nullptr;

    // GPU copy timestamps on dst adapter
    uint64_t dstTimestampFreq_ = 1;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> dstQueryHeap_;
    Microsoft::WRL::ComPtr<ID3D12Resource> dstQueryReadback_;
    uint64_t* dstQueryMapped_ = nullptr;
    std::array<bool, kRingSize> dstSlotHasTs_{};
};

} // namespace xeniphs
