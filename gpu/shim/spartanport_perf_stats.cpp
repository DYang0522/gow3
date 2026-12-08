// SPDX-License-Identifier: GPL-2.0-or-later
#include "spartanport_perf_stats.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>
#include "video_core/renderer_vulkan/vk_instance.h"

#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#endif

namespace SpartanPerfStats {

namespace {

std::mutex mutex;
Sample latest;
std::once_flag started;

#ifdef _WIN32
uint64_t Ticks(const FILETIME& time) {
    return (uint64_t(time.dwHighDateTime) << 32) | time.dwLowDateTime;
}

// This process's use of the GPU's 3D engines, as Task Manager shows it ("GPU Engine" counters,
// any vendor). Negative until the second sample or without the counters.
class GpuUsage {
public:
    GpuUsage() {
        if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) {
            query = nullptr;
            return;
        }
        if (PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter) !=
            ERROR_SUCCESS) {
            PdhCloseQuery(query);
            query = nullptr;
            return;
        }
        PdhCollectQueryData(query);
        pid = L"pid_" + std::to_wstring(GetCurrentProcessId()) + L"_";
    }

    float Percent() {
        if (!query || PdhCollectQueryData(query) != ERROR_SUCCESS) {
            return -1.0f;
        }
        DWORD size = 0, count = 0;
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count,
                                         nullptr) != PDH_MORE_DATA) {
            return -1.0f;
        }
        buffer.resize(size);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count,
                                         items) != ERROR_SUCCESS) {
            return -1.0f;
        }
        double total = 0.0;
        for (DWORD i = 0; i < count; ++i) {
            const wchar_t* name = items[i].szName;
            if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA && wcsstr(name, pid.c_str()) &&
                wcsstr(name, L"engtype_3D")) {
                total += items[i].FmtValue.doubleValue;
            }
        }
        return std::clamp(float(total), 0.0f, 100.0f);
    }

private:
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    std::wstring pid;
    std::vector<unsigned char> buffer;
};

void Run(const Vulkan::Instance* instance) {
    GpuUsage gpu;
    FILETIME created, ended, kernel, user, now;
    uint64_t last_process = 0, last_wall = 0;
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    while (true) {
        Sample s;
        s.gpu_name = std::string(instance->GetModelName());
        GetSystemTimeAsFileTime(&now);
        if (GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user)) {
            const uint64_t process = Ticks(kernel) + Ticks(user), wall = Ticks(now);
            if (last_wall) {
                s.cpu_percent = CpuPercent(process - last_process, wall - last_wall, cores);
            }
            last_process = process;
            last_wall = wall;
        }
        PROCESS_MEMORY_COUNTERS memory{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
            s.ram_used_gb = double(memory.WorkingSetSize) / GiB;
        }
        MEMORYSTATUSEX system{.dwLength = sizeof(MEMORYSTATUSEX)};
        if (GlobalMemoryStatusEx(&system)) {
            s.ram_total_gb = double(system.ullTotalPhys) / GiB;
        }
        if (instance->CanReportMemoryUsage()) {
            s.vram_used_gb = double(instance->GetDeviceMemoryUsage()) / GiB;
            s.vram_total_gb = double(instance->GetDeviceMemoryBudgetNow()) / GiB;
        }
        s.gpu_percent = gpu.Percent();
        {
            std::scoped_lock lock{mutex};
            latest = std::move(s);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}
#else
namespace {

std::uint32_t ReadHex(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string value;
    if (!(file >> value)) return 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value.c_str(), &end, 0);
    return end == value.c_str() ? 0u : static_cast<std::uint32_t>(parsed);
}

// Match the DRM device to the Vulkan device selected by the game. This avoids
// accidentally reading another adapter's clock when more than one GPU exists.
std::filesystem::path FindDrmDevice(std::uint32_t vendor, std::uint32_t device) {
    namespace fs = std::filesystem;
    std::error_code error;
    const fs::path drm_root{"/sys/class/drm"};
    for (fs::directory_iterator it(drm_root, error), end; !error && it != end; it.increment(error)) {
        const std::string name = it->path().filename().string();
        if (name.size() <= 4 || name.compare(0, 4, "card") != 0 ||
            !std::all_of(name.begin() + 4, name.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; })) {
            continue;
        }
        const fs::path device_path = it->path() / "device";
        if (ReadHex(device_path / "vendor") == vendor && ReadHex(device_path / "device") == device) {
            return device_path;
        }
    }
    return {};
}

float ReadGpuClock(const std::filesystem::path& device_path) {
    if (device_path.empty()) return -1.0f;

    // Standard AMDGPU hwmon clock, reported in Hz.
    std::error_code error;
    const auto hwmon = device_path / "hwmon";
    for (std::filesystem::directory_iterator it(hwmon, error), end; !error && it != end; it.increment(error)) {
        std::ifstream input(it->path() / "freq1_input");
        unsigned long long hz = 0;
        if (input >> hz && hz > 0) return static_cast<float>(hz / 1000000.0);
    }

    // Older ASICs such as Hawaii may not expose freq1_input. pp_dpm_sclk
    // marks the currently selected SCLK state with an asterisk.
    std::ifstream dpm(device_path / "pp_dpm_sclk");
    std::string line;
    while (std::getline(dpm, line)) {
        if (line.find('*') == std::string::npos) continue;
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const char* begin = line.c_str() + colon + 1;
        char* end = nullptr;
        const unsigned long mhz = std::strtoul(begin, &end, 10);
        if (end != begin && mhz > 0) return static_cast<float>(mhz);
    }
    return -1.0f;
}

} // namespace

void Run(const Vulkan::Instance* instance) {
    const auto gpu_device = FindDrmDevice(instance->GetVendorID(), instance->GetDeviceID());
    while (true) {
        Sample s;
        s.gpu_name = std::string(instance->GetModelName());
        s.gpu_clock_mhz = ReadGpuClock(gpu_device);
        {
            std::scoped_lock lock{mutex};
            latest = std::move(s);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}
#endif

} // namespace

void Start(const Vulkan::Instance& instance) {
    // ponytail: never joined; a thread that ended while the game ran crashed in ntdll
    // (vk_pipeline_serialization.cpp, StopWarmUp). It sleeps between samples.
    std::call_once(started, [&] { std::thread(Run, &instance).detach(); });
}

Sample Latest() {
    std::scoped_lock lock{mutex};
    return latest;
}

} // namespace SpartanPerfStats
