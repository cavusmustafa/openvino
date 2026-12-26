// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#ifdef __linux__
#    include <sys/mman.h>
#    include <unistd.h>
#endif

#include <cstring>
#include <memory>

#include "openvino/core/rt_info.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"

namespace ov::intel_gpu {

#ifdef __linux__
// Host data of a Constant that a plugin transformation created. ProgramBuilder gives the evict hint once it has
// uploaded the constant, and nothing reads the host data after that, so the hint returns the pages to the system.
class EvictableConstantBuffer final : public ov::AlignedBuffer {
public:
    explicit EvictableConstantBuffer(size_t size) {
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        m_mapped = (size + page - 1) / page * page;
        void* p = mmap(nullptr, m_mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        OPENVINO_ASSERT(p != MAP_FAILED, "[GPU] mmap failed");
        m_aligned_buffer = static_cast<std::byte*>(p);
        m_byte_size = size;
        m_descriptor = std::make_shared<Descriptor>();
    }
    ~EvictableConstantBuffer() override {
        munmap(m_aligned_buffer, m_mapped);
        m_aligned_buffer = nullptr;
    }
    std::shared_ptr<ov::IBufferDescriptor> get_descriptor() const override {
        return m_descriptor;
    }
    void hint_evict(size_t offset, size_t size) noexcept override {
        if (offset == 0 && size >= m_byte_size) {
            madvise(m_aligned_buffer, m_mapped, MADV_DONTNEED);
        }
    }

private:
    // ov::weight_sharing::Extension::hint_evict only forwards the hint to buffers with a descriptor
    struct Descriptor final : public ov::IBufferDescriptor {
        size_t get_id() const override {
            return 0;
        }
        size_t get_offset() const override {
            return 0;
        }
        std::shared_ptr<ov::AlignedBuffer> get_source_buffer() const override {
            return nullptr;
        }
    };
    size_t m_mapped = 0;
    std::shared_ptr<ov::IBufferDescriptor> m_descriptor;
};

#endif  // __linux__

// A copy of a folded Constant whose host data ProgramBuilder's evict hint releases (Linux), or the Constant itself.
inline std::shared_ptr<ov::op::v0::Constant> make_evictable_constant(const std::shared_ptr<ov::op::v0::Constant>& c) {
#ifndef __linux__
    return c;
#else
    const size_t bytes = c->get_byte_size();
    if (bytes < (1u << 20)) {
        return c;
    }
    auto buffer = std::make_shared<EvictableConstantBuffer>(bytes);
    std::memcpy(buffer->data(), c->get_data_ptr(), bytes);
    auto result = std::make_shared<ov::op::v0::Constant>(c->get_element_type(), c->get_shape(), buffer);
    result->set_friendly_name(c->get_friendly_name());
    ov::copy_runtime_info(c, result);
    return result;
#endif
}

}  // namespace ov::intel_gpu
