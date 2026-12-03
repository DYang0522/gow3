// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace Vulkan {
class WaitDiagnostics {
public:
    struct Entry {
        std::string_view file{};
        unsigned line{}, calls{};
        uint64_t submit_ns{}, wait_ns{}, max_wait_ns{};
    };
    struct CpuEntry {
        std::string_view name{};
        uint64_t calls{}, total_ns{}, max_ns{};
    };
    void Add(std::string_view file, unsigned line, uint64_t submit, uint64_t wait) {
        std::scoped_lock lock{mutex};
        auto* entry = &entries.back();
        for (unsigned i = 0; i + 1 < entries.size(); ++i) {
            if (!entries[i].calls || (entries[i].file == file && entries[i].line == line)) {
                entry = &entries[i];
                entry->file = file;
                entry->line = line;
                break;
            }
        }
        if (entry == &entries.back()) entry->file = "other wait sites";
        ++entry->calls;
        entry->submit_ns += submit;
        entry->wait_ns += wait;
        entry->max_wait_ns = std::max(entry->max_wait_ns, wait);
    }
    std::array<Entry, 64> Take() {
        std::scoped_lock lock{mutex};
        const auto result = entries;
        entries = {};
        return result;
    }
    void AddCpu(std::string_view name, uint64_t elapsed_ns) {
        std::scoped_lock lock{mutex};
        auto* entry = &cpu_entries.back();
        for (auto& candidate : cpu_entries) {
            if (!candidate.calls || candidate.name == name) {
                entry = &candidate;
                break;
            }
        }
        entry->name = name;
        ++entry->calls;
        entry->total_ns += elapsed_ns;
        entry->max_ns = std::max(entry->max_ns, elapsed_ns);
    }
    std::array<CpuEntry, 32> TakeCpu() {
        std::scoped_lock lock{mutex};
        const auto result = cpu_entries;
        cpu_entries = {};
        return result;
    }
    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("SPARTAN_PERF_DIAG");
            return value && value[0] == '1';
        }();
        return enabled;
    }
    static WaitDiagnostics& Get() {
        static WaitDiagnostics stats;
        return stats;
    }
    static void Report() {
        if (!Enabled()) return;
        auto rows = Get().Take();
        std::sort(rows.begin(), rows.end(), [](const Entry& a, const Entry& b) {
            return a.submit_ns + a.wait_ns > b.submit_ns + b.wait_ns;
        });
        for (const auto& row : rows) {
            if (!row.calls) continue;
            const auto filename = row.file.substr(row.file.find_last_of("/\\") + 1);
            std::printf("Wait profile: %.*s:%u; %u calls, CPU submit %.3f ms, semaphore wait %.3f ms, max wait %.3f ms\n",
                        int(filename.size()), filename.data(), row.line, row.calls,
                        row.submit_ns / 1e6, row.wait_ns / 1e6, row.max_wait_ns / 1e6);
        }
        auto cpu_rows = Get().TakeCpu();
        std::sort(cpu_rows.begin(), cpu_rows.end(), [](const CpuEntry& a, const CpuEntry& b) {
            return a.total_ns > b.total_ns;
        });
        for (const auto& row : cpu_rows) {
            if (!row.calls) continue;
            std::printf("CPU profile: %.*s; %llu calls, total %.3f ms, max %.3f ms\n",
                        int(row.name.size()), row.name.data(),
                        static_cast<unsigned long long>(row.calls), row.total_ns / 1e6,
                        row.max_ns / 1e6);
        }
    }
private:
    std::mutex mutex;
    std::array<Entry, 64> entries{};
    std::array<CpuEntry, 32> cpu_entries{};
};

class CpuScope {
public:
    explicit CpuScope(std::string_view name) : name{name}, enabled{WaitDiagnostics::Enabled()} {
        if (enabled) start = std::chrono::steady_clock::now();
    }
    ~CpuScope() {
        if (enabled) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            WaitDiagnostics::Get().AddCpu(name, static_cast<uint64_t>(elapsed));
        }
    }
private:
    std::string_view name;
    bool enabled{};
    std::chrono::steady_clock::time_point start{};
};
}
