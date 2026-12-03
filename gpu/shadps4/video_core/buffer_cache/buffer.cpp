// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <mutex>
#include <numeric>
#include <string_view>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debug.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

#include <vk_mem_alloc.h>

namespace VideoCore {

std::string_view BufferTypeName(MemoryType type) {
    switch (type) {
    case MemoryType::HostUncached:
        return "HostUncached";
    case MemoryType::HostCached:
        return "HostCached";
    case MemoryType::Stream:
        return "Stream";
    case MemoryType::DeviceLocal:
        return "DeviceLocal";
    case MemoryType::Sparse:
        return "Sparse";
    default:
        return "Invalid";
    }
}

/// spartanport: where the stream buffer lives (SPARTAN_STREAM_MEMORY). Every draw copies its small
/// read-only buffers from guest memory into it on the Vulkan recording thread. "device" prefers
/// device memory, "cached" prefers cached host memory, and "host" prefers host memory for writes.
/// "gtt" restricts allocations to HOST_VISIBLE|HOST_COHERENT memory types backed by a >=4 GiB
/// Vulkan heap. On RADV/AMD this is intended to select GTT; the runtime probe below reports the
/// actual Vulkan memory type and heap so that assumption can be checked.
enum class StreamPlacement { Device, Host, Cached, Gtt, Xmem };

static const char* StreamPlacementName(StreamPlacement placement) {
    switch (placement) {
    case StreamPlacement::Device:
        return "device";
    case StreamPlacement::Host:
        return "host";
    case StreamPlacement::Cached:
        return "cached";
    case StreamPlacement::Gtt:
        return "gtt";
    case StreamPlacement::Xmem:
        return "xmem";
    }
    return "unknown";
}

static StreamPlacement StreamMemory() {
    static const StreamPlacement placement = [] {
        const char* env = std::getenv("SPARTAN_STREAM_MEMORY");
        const std::string_view value = env ? env : "cached";
        StreamPlacement selected = StreamPlacement::Cached;
        if (value == "device") {
            selected = StreamPlacement::Device;
        } else if (value == "host") {
            selected = StreamPlacement::Host;
        } else if (value == "gtt") {
            selected = StreamPlacement::Gtt;
        } else if (value == "xmem") {
            selected = StreamPlacement::Xmem;
        }
        LOG_WARNING(Render_Vulkan, "Stream memory selection: SPARTAN_STREAM_MEMORY='{}' -> {}",
                 env ? env : "<unset>", StreamPlacementName(selected));
        return selected;
    }();
    return placement;
}

namespace {

constexpr VAddr XmemGuestBase = 0x10'0000'0000ULL;
constexpr VAddr XmemGuestEnd = 0xfc'0000'0000ULL;
constexpr u32 VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV_VALUE = 1000999001u;
constexpr u32 VK_MEMORY_ALIAS_SPACE_BIT_RADV = 0x80000000u;

struct VkMemoryAliasInfoRADV {
    VkStructureType sType;
    const void* pNext;
    void* pAddress;
    VkDeviceSize size;
    u32 protection;
};

bool XmemRequested() {
    return StreamMemory() == StreamPlacement::Xmem;
}

// AMD's SVM/XNACK page-fault path is only supported on GFX9+.
// Hawaii/R9 290X is GFX7, so direct xmem host-page mappings turn GPU
// accesses into unrecoverable VM faults. Keep the xmem setting selectable,
// but use the already-implemented GTT sparse backing on this hardware.
bool XmemGttFallback(const Vulkan::Instance& instance) {
    return StreamMemory() == StreamPlacement::Xmem &&
           instance.GetVendorID() == 0x1002 && instance.GetDeviceID() == 0x67b0;
}

bool XmemDeclareGuestAddressSpace(const Vulkan::Instance& instance) {
    static std::once_flag once;
    static bool enabled = false;
    std::call_once(once, [&] {
        if (!XmemRequested()) {
            return;
        }
        if (!instance.IsExternalMemoryHostSupported() || !instance.IsMapMemory2Supported()) {
            LOG_WARNING(Render_Vulkan,
                        "xmem requested but VK_EXT_external_memory_host or VK_KHR_map_memory2 is unavailable");
            return;
        }

        const auto device = instance.GetDevice();
        const auto& properties = instance.GetMemoryProperties();
        u32 memory_type = UINT32_MAX;
        for (u32 i = 0; i < properties.memoryTypeCount; ++i) {
            const auto flags = properties.memoryTypes[i].propertyFlags;
            if ((flags & (vk::MemoryPropertyFlagBits::eHostVisible |
                          vk::MemoryPropertyFlagBits::eHostCoherent)) ==
                (vk::MemoryPropertyFlagBits::eHostVisible |
                 vk::MemoryPropertyFlagBits::eHostCoherent)) {
                memory_type = i;
                break;
            }
        }
        if (memory_type == UINT32_MAX) {
            LOG_WARNING(Render_Vulkan, "xmem requested but no HOST_VISIBLE|HOST_COHERENT memory type exists");
            return;
        }

        const auto allocate_result = device.allocateMemory(vk::MemoryAllocateInfo{
            .allocationSize = 64 * 1024,
            .memoryTypeIndex = memory_type,
        });
        if (allocate_result.result != vk::Result::eSuccess) {
            LOG_WARNING(Render_Vulkan, "xmem: failed to allocate RADV alias anchor memory: {}",
                        vk::to_string(allocate_result.result));
            return;
        }
        const vk::DeviceMemory anchor = allocate_result.value;

        const VkMemoryAliasInfoRADV alias{
            .sType = static_cast<VkStructureType>(VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV_VALUE),
            .pNext = nullptr,
            .pAddress = reinterpret_cast<void*>(XmemGuestBase),
            .size = XmemGuestEnd - XmemGuestBase,
            .protection = VK_MEMORY_ALIAS_SPACE_BIT_RADV,
        };
        auto map2 = reinterpret_cast<PFN_vkMapMemory2KHR>(device.getProcAddr("vkMapMemory2KHR"));
        if (!map2) {
            map2 = reinterpret_cast<PFN_vkMapMemory2KHR>(device.getProcAddr("vkMapMemory2"));
        }
        if (!map2) {
            device.freeMemory(anchor);
            LOG_WARNING(Render_Vulkan, "xmem: vkMapMemory2 entry point is unavailable");
            return;
        }
        const VkMemoryMapInfoKHR map_info{
            .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
            .pNext = &alias,
            .flags = 0,
            .memory = static_cast<VkDeviceMemory>(anchor),
            .offset = 0,
            .size = 64 * 1024,
        };
        void* mapped = nullptr;
        const VkResult result = map2(static_cast<VkDevice>(device), &map_info, &mapped);
        if (result != VK_SUCCESS) {
            device.freeMemory(anchor);
            LOG_WARNING(Render_Vulkan,
                        "xmem: RADV guest address-space declaration failed with {}",
                        vk::to_string(vk::Result{result}));
            return;
        }

        // RADV keeps the declared UM address-space state in the winsys, not in this
        // allocation. Keep the tiny anchor alive until device teardown.
        enabled = true;
        LOG_WARNING(Render_Vulkan,
                    "xmem: RADV unified-memory address space declared [{:#x}, {:#x})",
                    XmemGuestBase, XmemGuestEnd);
    });
    return enabled;
}

bool XmemHostImportSupported(const Vulkan::Instance& instance, VAddr address, u64 size) {
    if (!XmemDeclareGuestAddressSpace(instance)) {
        return false;
    }
    const auto device = instance.GetDevice();
    vk::MemoryHostPointerPropertiesEXT props{};
    const auto result = device.getMemoryHostPointerPropertiesEXT(
        vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
        reinterpret_cast<void*>(address), &props);
    if (result != vk::Result::eSuccess || props.memoryTypeBits == 0) {
        LOG_WARNING(Render_Vulkan,
                    "xmem: host pointer import probe failed at {:#x}, size={} KiB ({})",
                    address, size / 1024, vk::to_string(vk::Result{result}));
        return false;
    }
    return true;
}

} // namespace

static u32 GttMemoryTypeBits(const Vulkan::Instance& instance) {
    static const u32 memory_type_bits = [&instance] {
        const auto& memory_properties = instance.GetMemoryProperties();
        const VkMemoryPropertyFlags required =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        constexpr VkDeviceSize GttHeapMinimum = VkDeviceSize{4} * 1024 * 1024 * 1024;
        u32 eligible_bits = 0;
        for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
            const auto& type = memory_properties.memoryTypes[i];
            const auto& heap = memory_properties.memoryHeaps[type.heapIndex];
            const auto flags = static_cast<VkMemoryPropertyFlags>(type.propertyFlags);
            const bool eligible = (flags & required) == required && heap.size >= GttHeapMinimum;
            LOG_WARNING(Render_Vulkan,
                     "GTT probe: memory_type={} heap={} heap_size={} MiB flags=0x{:x} eligible={}",
                     i, type.heapIndex, heap.size / (1024 * 1024), static_cast<u32>(flags),
                     eligible ? "yes" : "no");
            if (eligible) {
                eligible_bits |= 1u << i;
            }
        }
        LOG_WARNING(Render_Vulkan, "GTT probe result: eligible memory type mask=0x{:x}",
                 eligible_bits);
        return eligible_bits;
    }();
    return memory_type_bits;
}

std::optional<u32> GetGttMemoryTypeIndex(const Vulkan::Instance& instance, u32 memory_type_bits) {
    if (StreamMemory() != StreamPlacement::Gtt && !XmemGttFallback(instance)) {
        return std::nullopt;
    }
    const u32 eligible_bits = GttMemoryTypeBits(instance) & memory_type_bits;
    const auto& properties = instance.GetMemoryProperties();
    const auto required = vk::MemoryPropertyFlagBits::eHostVisible |
                          vk::MemoryPropertyFlagBits::eHostCoherent;
    for (u32 i = 0; i < properties.memoryTypeCount; ++i) {
        if ((eligible_bits & (1u << i)) == 0) {
            continue;
        }
        if ((properties.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    LOG_WARNING(Render_Vulkan,
                "GTT requested for BufferCache sparse backing, but the sparse resource has no compatible HOST_VISIBLE|HOST_COHERENT memory type; falling back to device-local VRAM");
    return std::nullopt;
}

[[nodiscard]] VkMemoryPropertyFlags MemoryUsageRequiredVmaFlags(MemoryType type) {
    if (type == MemoryType::Stream && StreamMemory() == StreamPlacement::Gtt) {
        // GTT is system memory; RADV may not mark it DEVICE_LOCAL on a discrete GPU.
        return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }
    return 0;
}

[[nodiscard]] VkMemoryPropertyFlags MemoryUsagePreferredVmaFlags(MemoryType type) {
    if (type == MemoryType::Stream && StreamMemory() == StreamPlacement::Gtt) {
        return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }
    if (type == MemoryType::Stream && StreamMemory() == StreamPlacement::Cached) {
        return VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    }
    return type != MemoryType::DeviceLocal ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                           : VkMemoryPropertyFlagBits{};
}

[[nodiscard]] VmaAllocationCreateFlags MemoryUsageVmaFlags(MemoryType type) {
    if (type == MemoryType::Stream && StreamMemory() == StreamPlacement::Cached) {
        return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    }
    switch (type) {
    case MemoryType::HostUncached:
    case MemoryType::Stream:
        return VMA_ALLOCATION_CREATE_MAPPED_BIT |
               VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    case MemoryType::HostCached:
        return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    case MemoryType::DeviceLocal:
    default:
        return {};
    }
}

[[nodiscard]] VmaMemoryUsage MemoryUsageVma(MemoryType type) {
    if (type == MemoryType::Stream && StreamMemory() != StreamPlacement::Device &&
        StreamMemory() != StreamPlacement::Gtt) {
        return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    }
    switch (type) {
    case MemoryType::DeviceLocal:
    case MemoryType::Stream:
        return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    case MemoryType::HostUncached:
    case MemoryType::HostCached:
        return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    default:
        return VMA_MEMORY_USAGE_UNKNOWN;
    }
}

UniqueBuffer::UniqueBuffer(vk::Device device_, VmaAllocator allocator_)
    : device{device_}, allocator{allocator_} {}

UniqueBuffer::~UniqueBuffer() {
    Destroy();
}

void UniqueBuffer::Destroy() {
    if (allocation) {
        vmaDestroyBuffer(allocator, buffer, allocation);
    } else {
        if (buffer) {
            device.destroyBuffer(buffer);
        }
        if (imported_memory) {
            device.freeMemory(imported_memory);
        }
    }
    buffer = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
    imported_memory = VK_NULL_HANDLE;
    bda_addr = 0;
}

void UniqueBuffer::Create(vk::BufferCreateInfo& buffer_ci, MemoryType mem_type,
                          VmaAllocationInfo* out_alloc_info, u32 memory_type_bits,
                          const void* host_pointer, bool shared_guest) {
    const bool with_bda = bool(buffer_ci.usage & vk::BufferUsageFlagBits::eShaderDeviceAddress);
    if (mem_type != MemoryType::Sparse) {
        const VmaAllocationCreateFlags bda_flag =
            with_bda ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : 0;
        const VmaAllocationCreateInfo alloc_ci = {
            .flags =
                VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | bda_flag | MemoryUsageVmaFlags(mem_type),
            .usage = MemoryUsageVma(mem_type),
            .requiredFlags = MemoryUsageRequiredVmaFlags(mem_type),
            .preferredFlags = MemoryUsagePreferredVmaFlags(mem_type),
            .memoryTypeBits = memory_type_bits,
            .pool = VK_NULL_HANDLE,
            .pUserData = nullptr,
        };

        const VkBufferCreateInfo buffer_ci_unsafe = static_cast<VkBufferCreateInfo>(buffer_ci);
        VkBuffer unsafe_buffer{};
        VkResult result = vmaCreateBuffer(allocator, &buffer_ci_unsafe, &alloc_ci, &unsafe_buffer,
                                          &allocation, out_alloc_info);
        ASSERT_MSG(result == VK_SUCCESS, "Failed allocating buffer with error {}",
                   vk::to_string(vk::Result{result}));
        buffer = vk::Buffer{unsafe_buffer};
    } else if (shared_guest && host_pointer) {
        VkExternalMemoryBufferCreateInfo external_buffer_info{
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        };
        buffer_ci.pNext = &external_buffer_info;

        buffer = Vulkan::Check(device.createBuffer(buffer_ci));
        const auto requirements = device.getBufferMemoryRequirements(buffer);

        vk::MemoryHostPointerPropertiesEXT host_properties{};
        const auto host_result = device.getMemoryHostPointerPropertiesEXT(
            vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT, host_pointer,
            &host_properties);
        ASSERT_MSG(host_result == vk::Result::eSuccess && host_properties.memoryTypeBits != 0,
                   "xmem: host pointer properties failed with {}", vk::to_string(host_result));

        const u32 allowed_bits = requirements.memoryTypeBits & host_properties.memoryTypeBits;
        u32 memory_type = UINT32_MAX;
        // The host-pointer query already restricts this mask to importable host memory types.
        for (u32 i = 0; i < VK_MAX_MEMORY_TYPES; ++i) {
            if ((allowed_bits & (1u << i)) == 0) {
                continue;
            }
            memory_type = i;
            break;
        }
        ASSERT_MSG(memory_type != UINT32_MAX, "xmem: no compatible memory type for host pointer");

        const vk::ImportMemoryHostPointerInfoEXT import_info{
            .handleType = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
            .pHostPointer = const_cast<void*>(host_pointer),
        };
        // BufferCache arenas are created with SHADER_DEVICE_ADDRESS usage.
        // Unlike VMA's regular allocation path, this explicit host-pointer
        // import must also request DEVICE_ADDRESS allocation support.
        const VkMemoryAllocateFlagsInfo address_flags{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .pNext = &import_info,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            .deviceMask = 0,
        };
        const vk::MemoryAllocateInfo allocate_info{
            .pNext = with_bda ? static_cast<const void*>(&address_flags)
                              : static_cast<const void*>(&import_info),
            .allocationSize = requirements.size,
            .memoryTypeIndex = memory_type,
        };
        const auto allocate_result = device.allocateMemory(allocate_info);
        if (allocate_result.result != vk::Result::eSuccess) {
            // A successful host-pointer-properties query does not guarantee that the
            // winsys can import this particular mapping as an AMDGPU userptr. Keep
            // xmem optional: rebuild this resource as an ordinary sparse buffer so
            // BufferCache can use its existing VRAM-backed residency path.
            LOG_WARNING(Render_Vulkan,
                        "xmem: host import failed for guest range {:#x}+{:#x} ({}); "
                        "falling back to sparse residency",
                        reinterpret_cast<uintptr_t>(host_pointer), buffer_ci.size,
                        vk::to_string(allocate_result.result));
            device.destroyBuffer(buffer);
            buffer = VK_NULL_HANDLE;
            buffer_ci.pNext = nullptr;
            buffer_ci.flags |=
                vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency;
            buffer = Vulkan::Check(device.createBuffer(buffer_ci));
        } else {
            imported_memory = allocate_result.value;
            const auto bind_result = device.bindBufferMemory(buffer, imported_memory, 0);
            if (bind_result != vk::Result::eSuccess) {
                LOG_WARNING(Render_Vulkan,
                            "xmem: host import bind failed for guest range {:#x}+{:#x} ({}); "
                            "falling back to sparse residency",
                            reinterpret_cast<uintptr_t>(host_pointer), buffer_ci.size,
                            vk::to_string(bind_result));
                device.freeMemory(imported_memory);
                imported_memory = VK_NULL_HANDLE;
                device.destroyBuffer(buffer);
                buffer = VK_NULL_HANDLE;
                buffer_ci.pNext = nullptr;
                buffer_ci.flags |=
                    vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency;
                buffer = Vulkan::Check(device.createBuffer(buffer_ci));
            } else if (out_alloc_info) {
                out_alloc_info->memoryType = memory_type;
                out_alloc_info->deviceMemory = static_cast<VkDeviceMemory>(imported_memory);
                out_alloc_info->offset = 0;
                out_alloc_info->size = requirements.size;
                out_alloc_info->pMappedData = const_cast<void*>(host_pointer);
            }
        }
    } else {
        buffer_ci.flags |=
            vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency;
        buffer = Vulkan::Check(device.createBuffer(buffer_ci));
    }

    if (with_bda) {
        const vk::BufferDeviceAddressInfo bda_info = {
            .buffer = buffer,
        };
        auto bda_result = device.getBufferAddress(bda_info);
        ASSERT_MSG(bda_result != 0, "Failed to get buffer device address");
        bda_addr = bda_result;
    }
}

Buffer::Buffer(const Vulkan::Instance& instance, VAddr cpu_addr_, u64 size_bytes_,
               MemoryType mem_type_, std::string_view debug_name)
    : cpu_addr{cpu_addr_}, size_bytes{size_bytes_}, mem_type{mem_type_},
      buffer{instance.GetDevice(), instance.GetAllocator()} {

    vk::BufferCreateInfo buffer_ci = {
        .size = size_bytes,
        .usage = AllFlags,
        .sharingMode = vk::SharingMode::eExclusive,
    };
    // Probe as soon as the first Buffer is created, not only when a StreamBuffer happens to be
    // allocated. This makes the selected mode and available heaps visible in every game log.
    const StreamPlacement stream_placement = StreamMemory();
    const bool xmem_gtt_fallback = XmemGttFallback(instance);
    const u32 gtt_memory_type_bits =
        (stream_placement == StreamPlacement::Gtt || xmem_gtt_fallback) ? GttMemoryTypeBits(instance) : 0;
    u32 memory_type_bits{};
    if (mem_type == MemoryType::Stream &&
        (stream_placement == StreamPlacement::Gtt || xmem_gtt_fallback)) {
        memory_type_bits = gtt_memory_type_bits;
        ASSERT_MSG(memory_type_bits != 0,
                   "SPARTAN_STREAM_MEMORY=gtt found no HOST_VISIBLE|HOST_COHERENT Vulkan "
                   "memory type backed by a heap of at least 4 GiB; see GTT probe lines");
    }
    VmaAllocationInfo alloc_info{};
    const bool shared_guest =
        mem_type == MemoryType::Sparse && !xmem_gtt_fallback &&
        XmemHostImportSupported(instance, cpu_addr, size_bytes);
    buffer.Create(buffer_ci, mem_type, &alloc_info, memory_type_bits,
                  shared_guest ? reinterpret_cast<void*>(cpu_addr) : nullptr, shared_guest);
    if (xmem_gtt_fallback && mem_type == MemoryType::Sparse) {
        LOG_WARNING(Render_Vulkan,
                    "xmem: direct host-page mapping is disabled on AMD Hawaii/GFX7; "
                    "using GTT-backed sparse residency instead");
    }
    shared_guest_memory = shared_guest &&
                          static_cast<VkDeviceMemory>(buffer.imported_memory) != VK_NULL_HANDLE;
    if (shared_guest_memory) {
        LOG_WARNING(Render_Vulkan,
                    "xmem: BufferCache arena uses guest pages directly: addr={:#x} size={} MiB memory_type={}",
                    cpu_addr, size_bytes / (1024 * 1024), alloc_info.memoryType);
    }

    const auto device = instance.GetDevice();
    if (!debug_name.empty()) {
        Vulkan::SetObjectName(device, Handle(), debug_name);
    } else {
        Vulkan::SetObjectName(device, Handle(), "Buffer {:#x}:{:#x}", cpu_addr, size_bytes);
    }

    if (mem_type != MemoryType::Sparse) {
        VkMemoryPropertyFlags property_flags{};
        vmaGetAllocationMemoryProperties(instance.GetAllocator(), buffer.allocation,
                                         &property_flags);
        if (alloc_info.pMappedData) {
            mapped_data = std::span<u8>{std::bit_cast<u8*>(alloc_info.pMappedData), size_bytes};
        }
        is_coherent = property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (mem_type == MemoryType::Stream) {
            const auto& memory_properties = instance.GetMemoryProperties();
            const u32 actual_type = alloc_info.memoryType;
            if (actual_type < memory_properties.memoryTypeCount) {
                const auto& actual_memory_type = memory_properties.memoryTypes[actual_type];
                const auto& actual_heap = memory_properties.memoryHeaps[actual_memory_type.heapIndex];
                LOG_WARNING(Render_Vulkan,
                         "Stream buffer allocated: placement={} size={} KiB memory_type={} heap={} "
                         "heap_size={} MiB flags=0x{:x} mapped={} coherent={}",
                         StreamPlacementName(stream_placement), size_bytes / 1024, actual_type,
                         actual_memory_type.heapIndex, actual_heap.size / (1024 * 1024),
                         static_cast<u32>(actual_memory_type.propertyFlags),
                         alloc_info.pMappedData ? "yes" : "no",
                         is_coherent ? "yes" : "no");
            } else {
                LOG_ERROR(Render_Vulkan,
                          "Stream buffer allocation returned invalid Vulkan memory type {}",
                          actual_type);
            }
        }
    }
}

void Buffer::Flush(u64 offset, u64 size) {
    if (mapped_data.empty() || is_coherent) {
        return;
    }
    vmaFlushAllocation(buffer.allocator, buffer.allocation, offset, size);
}

void Buffer::Invalidate(u64 offset, u64 size) {
    if (mapped_data.empty() || is_coherent) {
        return;
    }
    vmaInvalidateAllocation(buffer.allocator, buffer.allocation, offset, size);
}

constexpr u64 WATCHES_INITIAL_RESERVE = 0x100;
constexpr u64 WATCHES_RESERVE_CHUNK = 0x100;

StreamBuffer::StreamBuffer(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler_,
                           MemoryType mem_type, u64 size_bytes)
    : Buffer{instance, 0, size_bytes, mem_type}, scheduler{scheduler_},
      non_coherent_atom_size{instance.NonCoherentAtomSize()} {
    ReserveWatches(current_watches, WATCHES_INITIAL_RESERVE);
    ReserveWatches(previous_watches, WATCHES_INITIAL_RESERVE);
    Vulkan::SetObjectName(instance.GetDevice(), Handle(), "StreamBuffer({}):{:#x}",
                          BufferTypeName(mem_type), size_bytes);
}

bool StreamBuffer::PrepareMap(u64 size, u64 alignment, bool allow_wait) {
    if (!mapped_data.empty() && !is_coherent) {
        size = Common::AlignUp(size, non_coherent_atom_size);
        alignment =
            alignment > 0 ? std::lcm(alignment, non_coherent_atom_size) : non_coherent_atom_size;
    }

    if (size > this->size_bytes) {
        return false;
    }

    if (alignment > 0) {
        offset = Common::AlignUp(offset, alignment);
    }

    if (offset + size > this->size_bytes) {
        // The buffer would overflow, save the amount of used watches and reset the state.
        invalidation_mark = current_watch_cursor;
        current_watch_cursor = 0;
        offset = 0;

        // Swap watches and reset waiting cursors.
        std::swap(previous_watches, current_watches);
        wait_cursor = 0;
        wait_bound = 0;
    }

    if (!WaitPendingOperations(offset + size, allow_wait)) {
        return false;
    }

    mapped_size = size;
    return true;
}

std::pair<u8*, u64> StreamBuffer::Map(u64 size, u64 alignment, bool allow_wait) {
    if (!PrepareMap(size, alignment, allow_wait)) {
        return {nullptr, 0};
    }
    u8* const data = mapped_data.empty() ? nullptr : mapped_data.data() + offset;
    return {data, offset};
}

void StreamBuffer::Commit() {
    if (mem_type == MemoryType::HostCached) {
        Invalidate(offset, mapped_size);
    } else {
        Flush(offset, mapped_size);
    }
    AdvanceAndWatch();
}

std::optional<u64> StreamBuffer::Reserve(u64 size, u64 alignment, bool allow_wait) {
    if (!PrepareMap(size, alignment, allow_wait)) {
        return std::nullopt;
    }
    const u64 reserved_offset = offset;
    AdvanceAndWatch();
    return reserved_offset;
}

void StreamBuffer::AdvanceAndWatch() {
    offset += mapped_size;
    const u64 tick = scheduler.CurrentTick();
    last_tick = tick;

    // Extend the last watch if it belongs to the same tick.
    if (current_watch_cursor != 0 && current_watches[current_watch_cursor - 1].tick == tick) {
        current_watches[current_watch_cursor - 1].upper_bound = offset;
        return;
    }

    if (current_watch_cursor + 1 >= current_watches.size()) {
        // Ensure that there are enough watches.
        ReserveWatches(current_watches, WATCHES_RESERVE_CHUNK);
    }

    auto& watch = current_watches[current_watch_cursor++];
    watch.upper_bound = offset;
    watch.tick = tick;
}

void StreamBuffer::ReserveWatches(std::vector<Watch>& watches, std::size_t grow_size) {
    watches.resize(watches.size() + grow_size);
}

bool StreamBuffer::WaitPendingOperations(u64 requested_upper_bound, bool allow_wait) {
    if (!invalidation_mark) {
        return true;
    }
    while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
        auto& watch = previous_watches[wait_cursor];
        if (!scheduler.IsFree(watch.tick) && !allow_wait) {
            return false;
        }
        scheduler.Wait(watch.tick);
        wait_bound = watch.upper_bound;
        ++wait_cursor;
    }
    return true;
}

} // namespace VideoCore
