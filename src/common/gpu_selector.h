#pragma once

#include "common/types.h"
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <vector>

namespace xeniphs {

std::vector<AdapterInfo> EnumerateHardwareAdapters();

HRESULT SelectAdapter(
    GpuPreferenceMode mode,
    const LUID* explicitLuid,
    Microsoft::WRL::ComPtr<IDXGIAdapter1>& outAdapter,
    AdapterInfo& outInfo);

bool QueryAdapterMemoryMB(
    IDXGIAdapter1* adapter,
    double& outLocalMB,
    double& outNonLocalMB);

bool CheckNativeFp16Support(ID3D12Device* device);

} // namespace xeniphs
