#include "common/gpu_selector.h"
#include <algorithm>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

namespace {

AdapterInfo MakeAdapterInfo(IDXGIAdapter1* adapter, uint32_t order, bool minPowerFlag, bool highPerfFlag) {
    DXGI_ADAPTER_DESC1 desc{};
    adapter->GetDesc1(&desc);

    AdapterInfo info{};
    info.description = desc.Description;
    info.vendorId = desc.VendorId;
    info.deviceId = desc.DeviceId;
    info.luid = desc.AdapterLuid;
    info.dedicatedVideoMemory = static_cast<uint64_t>(desc.DedicatedVideoMemory);
    info.sharedSystemMemory = static_cast<uint64_t>(desc.SharedSystemMemory);
    info.enumOrder = order;

    // Classify iGPU vs dGPU using DXGI preference + vendor/VRAM heuristics
    // Intel iGPUs (0x8086) typically report <= 128 MB dedicated VRAM and appear first in MINIMUM_POWER
    // Discrete NVIDIA/AMD cards report >= 1 GB dedicated VRAM and appear first in HIGH_PERFORMANCE
    const bool lowDedicated = desc.DedicatedVideoMemory <= (512ULL * 1024ULL * 1024ULL);
    info.isIntegrated = minPowerFlag || (desc.VendorId == 0x8086 && lowDedicated);
    info.isDiscrete = highPerfFlag || (!info.isIntegrated && desc.DedicatedVideoMemory >= (512ULL * 1024ULL * 1024ULL));
    if (desc.VendorId == 0x10DE && desc.DedicatedVideoMemory >= (512ULL * 1024ULL * 1024ULL)) {
        info.isDiscrete = true;
        info.isIntegrated = false;
    }
    return info;
}

bool SameLuid(const LUID& a, const LUID& b) {
    return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

} // namespace

std::vector<AdapterInfo> EnumerateHardwareAdapters() {
    std::vector<AdapterInfo> results;
    ComPtr<IDXGIFactory6> factory6;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory6)))) {
        return results;
    }

    auto collectWithPref = [&](DXGI_GPU_PREFERENCE pref, bool markMinPower, bool markHighPerf) {
        for (UINT idx = 0;; ++idx) {
            ComPtr<IDXGIAdapter1> adapter;
            HRESULT hr = factory6->EnumAdapterByGpuPreference(idx, pref, IID_PPV_ARGS(&adapter));
            if (hr == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(hr) || !adapter) continue;

            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc))) continue;
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;

            auto it = std::find_if(results.begin(), results.end(), [&](const AdapterInfo& existing) {
                return SameLuid(existing.luid, desc.AdapterLuid);
            });
            if (it == results.end()) {
                results.push_back(MakeAdapterInfo(
                    adapter.Get(),
                    static_cast<uint32_t>(results.size()),
                    markMinPower && idx == 0,
                    markHighPerf && idx == 0));
            } else {
                if (markMinPower && idx == 0) it->isIntegrated = true;
                if (markHighPerf && idx == 0) it->isDiscrete = true;
            }
        }
    };

    collectWithPref(DXGI_GPU_PREFERENCE_MINIMUM_POWER, true, false);
    collectWithPref(DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, false, true);
    return results;
}

HRESULT SelectAdapter(
    GpuPreferenceMode mode,
    const LUID* explicitLuid,
    ComPtr<IDXGIAdapter1>& outAdapter,
    AdapterInfo& outInfo)
{
    outAdapter.Reset();
    outInfo = AdapterInfo{};

    ComPtr<IDXGIFactory6> factory6;
    HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory6));
    if (FAILED(hr)) return hr;

    if (mode == GpuPreferenceMode::ExplicitLuid && explicitLuid != nullptr) {
        ComPtr<IDXGIAdapter1> adapter;
        hr = factory6->EnumAdapterByLuid(*explicitLuid, IID_PPV_ARGS(&adapter));
        if (SUCCEEDED(hr) && adapter) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                outAdapter = adapter;
                outInfo = MakeAdapterInfo(adapter.Get(), 0, desc.VendorId == 0x8086, desc.VendorId == 0x10DE);
                return S_OK;
            }
        }
    }

    const DXGI_GPU_PREFERENCE pref = (mode == GpuPreferenceMode::DiscreteGpu)
        ? DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE
        : DXGI_GPU_PREFERENCE_MINIMUM_POWER;

    // First pass: find matching hardware adapter respecting preference
    for (UINT idx = 0;; ++idx) {
        ComPtr<IDXGIAdapter1> adapter;
        hr = factory6->EnumAdapterByGpuPreference(idx, pref, IID_PPV_ARGS(&adapter));
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr) || !adapter) continue;

        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) continue;
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;

        AdapterInfo info = MakeAdapterInfo(adapter.Get(), idx, pref == DXGI_GPU_PREFERENCE_MINIMUM_POWER && idx == 0,
                                           pref == DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE && idx == 0);
        if (mode == GpuPreferenceMode::IntegratedGpu || mode == GpuPreferenceMode::Auto) {
            if (info.isIntegrated) {
                outAdapter = adapter;
                outInfo = info;
                return S_OK;
            }
        } else if (mode == GpuPreferenceMode::DiscreteGpu) {
            if (info.isDiscrete) {
                outAdapter = adapter;
                outInfo = info;
                return S_OK;
            }
        }
    }

    // Fallback: pick first hardware adapter under chosen preference
    for (UINT idx = 0;; ++idx) {
        ComPtr<IDXGIAdapter1> adapter;
        hr = factory6->EnumAdapterByGpuPreference(idx, pref, IID_PPV_ARGS(&adapter));
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr) || !adapter) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) continue;
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) continue;
        outAdapter = adapter;
        outInfo = MakeAdapterInfo(adapter.Get(), idx, desc.VendorId == 0x8086, desc.VendorId == 0x10DE);
        return S_OK;
    }

    return DXGI_ERROR_NOT_FOUND;
}

bool QueryAdapterMemoryMB(
    IDXGIAdapter1* adapter,
    double& outLocalMB,
    double& outNonLocalMB)
{
    outLocalMB = 0.0;
    outNonLocalMB = 0.0;
    if (!adapter) return false;

    ComPtr<IDXGIAdapter3> adapter3;
    if (FAILED(adapter->QueryInterface(IID_PPV_ARGS(&adapter3)))) {
        return false;
    }

    DXGI_QUERY_VIDEO_MEMORY_INFO localInfo{};
    DXGI_QUERY_VIDEO_MEMORY_INFO nonLocalInfo{};
    bool ok = false;
    if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &localInfo))) {
        outLocalMB = static_cast<double>(localInfo.CurrentUsage) / (1024.0 * 1024.0);
        ok = true;
    }
    if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonLocalInfo))) {
        outNonLocalMB = static_cast<double>(nonLocalInfo.CurrentUsage) / (1024.0 * 1024.0);
        ok = true;
    }
    return ok;
}

bool CheckNativeFp16Support(ID3D12Device* device) {
    if (!device) return false;
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4{};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4)))) {
        return false;
    }
    return opts4.Native16BitShaderOpsSupported != FALSE;
}

} // namespace xeniphs
