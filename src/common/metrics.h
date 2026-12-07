#pragma once

#include "common/types.h"
#include <string>
#include <vector>

namespace xeniphs {

class ProcessCpuMonitor {
public:
    ProcessCpuMonitor();
    double SamplePercent();

private:
    uint64_t lastSysTime_ = 0;
    uint64_t lastProcTime_ = 0;
    uint32_t numProcessors_ = 1;
    double lastPercent_ = 0.0;
};

class FrameMetricsRecorder {
public:
    void Reserve(size_t capacity);
    void Clear();
    void Record(const FrameTimingSample& sample);

    size_t Count() const { return samples_.size(); }
    const std::vector<FrameTimingSample>& Samples() const { return samples_; }

    PerfSummary ComputeSummary() const;
    bool WriteCsv(const std::string& path) const;
    bool WriteJson(
        const std::string& path,
        const std::string& modeName,
        const std::string& adapterName,
        bool fp16Enabled) const;

private:
    std::vector<FrameTimingSample> samples_;
};

} // namespace xeniphs
