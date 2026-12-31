#pragma once

// KV cache layouts that quantize the 64 RoPE dims to e4m3.
//
// Constraints behind these formats:
//   * only the RoPE segment is quantized; NoPE keeps its existing scheme;
//   * one fp32 (or e8m0) scale covers the whole 64-dim segment of a token;
//   * each format has a distinct row width, so the host identifies it from
//     k_cache.shape[-1] alone and the API needs no extra argument.
//
// This header is the single source of truth for the byte layouts used by the
// kernels, the host shape checks and tests/quant.py.

namespace gfx93::decode::sparse_fp8 {

// d_qk = 576 (V32 family), token-interleaved 608 B row:
//   [0,512)   NoPE e4m3        [512,528) 4 x fp32 NoPE scale (per 128 dims)
//   [528,592) RoPE e4m3        [592,596) 1 x fp32 RoPE scale
//   [596,608) padding
namespace rope_fp8 {

constexpr int kNoPeBytes = 512;
constexpr int kNoPeScaleOff = 512;
constexpr int kNoPeScales = 4;
constexpr int kNoPeScaleTile = 128;

constexpr int kRopeDim = 64;
constexpr int kRopeBytes = 64;
constexpr int kRopeOff = 528;
constexpr int kRopeScaleOff = 592;
constexpr int kRopeScales = 1;
constexpr int kRopeScaleBytes = 4;

constexpr int kBytesPerToken = 608;
constexpr int kUsedBytes = kRopeScaleOff + kRopeScales * kRopeScaleBytes;
constexpr int kPaddingBytes = kBytesPerToken - kUsedBytes;

// NoPE scales plus the single RoPE scale a lane needs for its 16-dim slice.
constexpr int kLaneScales = kNoPeScales + 1;

static_assert(kNoPeBytes == kNoPeScaleOff);
static_assert(kRopeOff % 16 == 0);
static_assert(kRopeScaleOff == kRopeOff + kRopeBytes);
static_assert(kRopeScaleOff % 4 == 0);
static_assert(kUsedBytes <= kBytesPerToken);
static_assert(kBytesPerToken % 16 == 0);

}  // namespace rope_fp8

// d_qk = 512 (MODEL1 family), block-major 528 B row: all token data, then all
// token scale rows. NoPE keeps MODEL1's 7 x e8m0 scales.
//   data:  [0,448) NoPE e4m3   [448,512) RoPE e4m3
//   scale: [0,7) 7 x e8m0      [7] pad   [8,12) 1 x fp32 RoPE scale   [12,16) pad
namespace model1_rope_fp8 {

constexpr int kNoPeBytes = 448;
constexpr int kNoPeScales = 7;
constexpr int kNoPeScaleTile = 64;

constexpr int kRopeDim = 64;
constexpr int kRopeBytes = 64;
constexpr int kRopeOff = 448;

constexpr int kDataBytes = kRopeOff + kRopeBytes;
constexpr int kScaleRowBytes = 16;
constexpr int kRopeScaleOff = 8;
constexpr int kRopeScaleBytes = 4;
constexpr int kBytesPerToken = kDataBytes + kScaleRowBytes;

constexpr int kLaneScales = kNoPeScales + 1;

static_assert(kRopeOff % 16 == 0);
static_assert(kRopeScaleOff % 4 == 0);
static_assert(kRopeScaleOff + kRopeScaleBytes <= kScaleRowBytes);
static_assert(kNoPeScales <= kRopeScaleOff);
static_assert(kBytesPerToken == 528);
static_assert(kBytesPerToken % 16 == 0);
static_assert(kBytesPerToken != rope_fp8::kBytesPerToken);

}  // namespace model1_rope_fp8

// Same as above but the RoPE scale uses MODEL1's own e8m0 encoding: 520 B row,
// no scale-row padding. Cheaper, but the scale rounds up to a power of two.
//   data:  [0,448) NoPE e4m3   [448,512) RoPE e4m3
//   scale: [0,7) 7 x e8m0      [7] 1 x e8m0 RoPE scale
namespace model1_rope_e8m0 {

constexpr int kNoPeBytes = 448;
constexpr int kNoPeScales = 7;
constexpr int kNoPeScaleTile = 64;

constexpr int kRopeDim = 64;
constexpr int kRopeBytes = 64;
constexpr int kRopeOff = 448;

constexpr int kDataBytes = kRopeOff + kRopeBytes;
constexpr int kScaleRowBytes = 8;
constexpr int kRopeScaleOff = 7;
constexpr int kRopeScaleBytes = 1;
constexpr int kBytesPerToken = kDataBytes + kScaleRowBytes;

constexpr int kLaneScales = kNoPeScales + 1;

static_assert(kRopeOff % 16 == 0);
static_assert(kRopeScaleOff == kNoPeScales);
static_assert(kRopeScaleOff + kRopeScaleBytes <= kScaleRowBytes);
static_assert(kBytesPerToken == 520);
static_assert(kBytesPerToken % 8 == 0);
static_assert(kBytesPerToken != model1_rope_fp8::kBytesPerToken);

}  // namespace model1_rope_e8m0

}  // namespace gfx93::decode::sparse_fp8
