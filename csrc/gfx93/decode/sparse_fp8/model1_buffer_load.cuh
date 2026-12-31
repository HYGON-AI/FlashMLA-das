#pragma once

#if defined(__gfx938__)
namespace gfx93::decode::sparse_fp8::model1_buffer {

using Words4 = uint32_t __attribute__((ext_vector_type(4)));
using Words2 = uint32_t __attribute__((ext_vector_type(2)));

extern "C" __device__ Words4 load4(Words4, uint32_t, uint32_t, uint32_t)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
extern "C" __device__ Words2 load2(Words4, uint32_t, uint32_t, uint32_t)
    __asm("llvm.amdgcn.raw.buffer.load.v2i32");

__device__ __forceinline__ bool eligible(const uint8_t* base, int blocks,
                                        int page, int64_t stride) {
    if (blocks <= 0 || page <= 0 || (page & (page - 1)) || stride < 0 || stride > 0x7fffffffll)
        return false;
    if ((reinterpret_cast<uintptr_t>(base) & 15) || (stride & 15)) return false;
    // Raw buffer offsets and num_records are unsigned 32-bit byte counts.
    const int64_t extent = int64_t(blocks - 1) * stride + int64_t(page) * 584;
    return extent > 0 && extent < (int64_t(1) << 32);
}

template<class Payload>
__device__ __forceinline__ Payload load(const uint8_t* base, int blocks, int page,
                                       int stride, int token, int column) {
    const uint64_t address = reinterpret_cast<uint64_t>(base);
    const Words4 desc{
        uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address))),
        uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32))),
        uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(int64_t(blocks - 1) * stride + int64_t(page) * 584))),
        0x00020000u};
    const uint32_t safe = token == -1 ? 0u : uint32_t(token);
    const uint32_t shift = __builtin_ctz(uint32_t(page));
    const uint32_t row = safe & uint32_t(page - 1);
    const uint32_t page_offset = (safe >> shift) * uint32_t(stride);
    const uint32_t data_offset = page_offset + row * 576u;
    // An invalid token uses an out-of-bounds buffer offset, which returns zero.
    auto offset = [&](uint32_t value) { return token == -1 ? 0xffffffffu : value; };
    Payload result;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        result.kB[i].data_128_raw = load4(desc, offset(data_offset + column * 16u + i * 64u), 0, 0);
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        result.kA[i].data_128_raw = load4(desc, offset(data_offset + column * 16u + (4 + i) * 64u), 0, 0);
    result.rope0.data_128 = load4(desc, offset(data_offset + 448u + column * 32u), 0, 0);
    result.rope1.data_128 = load4(desc, offset(data_offset + 464u + column * 32u), 0, 0);
    const Words2 scales = load2(desc, offset(page_offset + uint32_t(page) * 576u + row * 8u), 0, 0);
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        const uint32_t exponent = (scales[i / 4] >> ((i % 4) * 8)) & 255u;
        result.scales[i] = __uint_as_float(exponent << 23);
    }
    result.scales[7] = 0.0f;
    return result;
}

} // namespace gfx93::decode::sparse_fp8::model1_buffer
#endif
