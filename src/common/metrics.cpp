#include "common/metrics.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace xeniphs {

namespace {

uint64_t FileTimeToU64(const FILETIME& ft) {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | static_cast<uint64_t>(ft.dwLowDateTime);
}

double Percentile(std::vector<double>& vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

} // namespace

ProcessCpuMonitor::ProcessCpuMonitor() {
    SYSTEM_INFO sysInfo{};
    GetSystemInfo(&sysInfo);
    numProcessors_ = std::max<uint32_t>(1, sysInfo.dwNumberOfProcessors);

    FILETIME ftSysIdle{}, ftSysKernel{}, ftSysUser{};
    FILETIME ftProcCreate{}, ftProcExit{}, ftProcKernel{}, ftProcUser{};
    if (GetSystemTimes(&ftSysIdle, &ftSysKernel, &ftSysUser) &&
        GetProcessTimes(GetCurrentProcess(), &ftProcCreate, &ftProcExit, &ftProcKernel, &ftProcUser)) {
        lastSysTime_ = FileTimeToU64(ftSysKernel) + FileTimeToU64(ftSysUser);
        lastProcTime_ = FileTimeToU64(ftProcKernel) + FileTimeToU64(ftProcUser);
    }
}

double ProcessCpuMonitor::SamplePercent() {
    FILETIME ftSysIdle{}, ftSysKernel{}, ftSysUser{};
    FILETIME ftProcCreate{}, ftProcExit{}, ftProcKernel{}, ftProcUser{};
    if (!GetSystemTimes(&ftSysIdle, &ftSysKernel, &ftSysUser) ||
        !GetProcessTimes(GetCurrentProcess(), &ftProcCreate, &ftProcExit, &ftProcKernel, &ftProcUser)) {
        return lastPercent_;
    }

    const uint64_t sysNow = FileTimeToU64(ftSysKernel) + FileTimeToU64(ftSysUser);
    const uint64_t procNow = FileTimeToU64(ftProcKernel) + FileTimeToU64(ftProcUser);
    const uint64_t sysDelta = sysNow - lastSysTime_;
    const uint64_t procDelta = procNow - lastProcTime_;
    if (sysDelta > 0) {
        // Total CPU % across all logical cores (GetSystemTimes already sums across cores)
        lastPercent_ = (100.0 * static_cast<double>(procDelta)) / static_cast<double>(sysDelta);
        lastSysTime_ = sysNow;
        lastProcTime_ = procNow;
    }
    return lastPercent_;
}

void FrameMetricsRecorder::Reserve(size_t capacity) {
    samples_.reserve(capacity);
}

void FrameMetricsRecorder::Clear() {
    samples_.clear();
}

void FrameMetricsRecorder::Record(const FrameTimingSample& sample) {
    samples_.push_back(sample);
}

PerfSummary FrameMetricsRecorder::ComputeSummary() const {
    PerfSummary s{};
    if (samples_.empty()) return s;

    s.frameCount = static_cast<uint32_t>(samples_.size());
    std::vector<double> ftVals;
    std::vector<double> gpuVals;
    std::vector<double> copyVals;
    ftVals.reserve(samples_.size());
    gpuVals.reserve(samples_.size());
    copyVals.reserve(samples_.size());

    double sumFt = 0.0;
    double sumGpu = 0.0;
    double sumCopy = 0.0;
    double sumCpu = 0.0;

    for (const auto& m : samples_) {
        ftVals.push_back(m.frameTimeMs);
        gpuVals.push_back(m.gpuUpscaleMs);
        copyVals.push_back(m.crossGpuCopyMs);

        sumFt += m.frameTimeMs;
        sumGpu += m.gpuUpscaleMs;
        sumCopy += m.crossGpuCopyMs;
        sumCpu += m.cpuPercent;

        if (m.frameTimeMs > s.maxFrameTimeMs) s.maxFrameTimeMs = m.frameTimeMs;
        if (m.frameTimeMs > 20.0) ++s.framesOver20Ms;
        if (m.localMemMB > s.peakLocalMemMB) s.peakLocalMemMB = m.localMemMB;
        if (m.sharedMemMB > s.peakSharedMemMB) s.peakSharedMemMB = m.sharedMemMB;
        const double totalMem = m.localMemMB + m.sharedMemMB;
        if (totalMem > s.peakTotalGpuMemMB) s.peakTotalGpuMemMB = totalMem;
    }

    const double n = static_cast<double>(samples_.size());
    s.avgFrameTimeMs = sumFt / n;
    s.avgFps = (s.avgFrameTimeMs > 0.0) ? (1000.0 / s.avgFrameTimeMs) : 0.0;
    s.p99FrameTimeMs = Percentile(ftVals, 0.99);
    s.avgGpuUpscaleMs = sumGpu / n;
    s.p99GpuUpscaleMs = Percentile(gpuVals, 0.99);
    s.avgCrossGpuCopyMs = sumCopy / n;
    s.p99CrossGpuCopyMs = Percentile(copyVals, 0.99);
    s.avgCpuPercent = sumCpu / n;
    return s;
}

bool FrameMetricsRecorder::WriteCsv(const std::string& path) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    FILE* fp = nullptr;
    if (fopen_s(&fp, path.c_str(), "w") != 0 || !fp) return false;

    std::fprintf(fp, "frame_index,frame_time_ms,gpu_upscale_ms,cross_gpu_copy_ms,local_mem_mb,shared_mem_mb,cpu_percent\n");
    for (const auto& m : samples_) {
        std::fprintf(fp, "%u,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f\n",
            m.frameIndex, m.frameTimeMs, m.gpuUpscaleMs, m.crossGpuCopyMs,
            m.localMemMB, m.sharedMemMB, m.cpuPercent);
    }
    std::fclose(fp);
    return true;
}

bool FrameMetricsRecorder::WriteJson(
    const std::string& path,
    const std::string& modeName,
    const std::string& adapterName,
    bool fp16Enabled) const
{
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());

    FILE* fp = nullptr;
    if (fopen_s(&fp, path.c_str(), "w") != 0 || !fp) return false;

    const PerfSummary s = ComputeSummary();
    std::fprintf(fp,
        "{\n"
        "  \"mode\": \"%s\",\n"
        "  \"adapter\": \"%s\",\n"
        "  \"fp16_enabled\": %s,\n"
        "  \"frame_count\": %u,\n"
        "  \"avg_fps\": %.3f,\n"
        "  \"avg_frame_time_ms\": %.4f,\n"
        "  \"p99_frame_time_ms\": %.4f,\n"
        "  \"max_frame_time_ms\": %.4f,\n"
        "  \"frames_over_20ms\": %u,\n"
        "  \"avg_gpu_upscale_ms\": %.4f,\n"
        "  \"p99_gpu_upscale_ms\": %.4f,\n"
        "  \"avg_cross_gpu_copy_ms\": %.4f,\n"
        "  \"p99_cross_gpu_copy_ms\": %.4f,\n"
        "  \"peak_local_mem_mb\": %.2f,\n"
        "  \"peak_shared_mem_mb\": %.2f,\n"
        "  \"peak_total_gpu_mem_mb\": %.2f,\n"
        "  \"avg_cpu_percent\": %.2f\n"
        "}\n",
        EscapeJson(modeName).c_str(),
        EscapeJson(adapterName).c_str(),
        fp16Enabled ? "true" : "false",
        s.frameCount,
        s.avgFps,
        s.avgFrameTimeMs,
        s.p99FrameTimeMs,
        s.maxFrameTimeMs,
        s.framesOver20Ms,
        s.avgGpuUpscaleMs,
        s.p99GpuUpscaleMs,
        s.avgCrossGpuCopyMs,
        s.p99CrossGpuCopyMs,
        s.peakLocalMemMB,
        s.peakSharedMemMB,
        s.peakTotalGpuMemMB,
        s.avgCpuPercent);
    std::fclose(fp);
    return true;
}

} // namespace xeniphs
