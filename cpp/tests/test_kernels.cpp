/*
 * test_kernels.cpp — Unit tests, parity checks, and ARM64 NEON throughput benchmarks
 *                    for the Kirinki C++20 core engine.
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../include/kbin_format.h"
#include "../include/kirinki.h"
#include "../src/kbin_loader.h"
#include "../src/lut_gemm.h"
#include "../src/mel_frontend.h"
#include "../src/nn_ops.h"
#include "../src/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace {

using namespace kirinki;

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                                \
            return;                                                                      \
        }                                                                                \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                            \
    do {                                                                                 \
        const double _a = static_cast<double>(a);                                        \
        const double _b = static_cast<double>(b);                                        \
        if (!(std::fabs(_a - _b) <= static_cast<double>(tol))) {                         \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| = %g > %g\n",                  \
                         __FILE__, __LINE__, _a, _b, std::fabs(_a - _b),                 \
                         static_cast<double>(tol));                                      \
            ++g_failures;                                                                \
            return;                                                                      \
        }                                                                                \
    } while (0)

/* ========================================================================== */
/* Helper: Synthetic Block-Planar Packer & In-Memory .kbin v1 Builder         */
/* ========================================================================== */

std::vector<uint8_t> pack_row_block_planar(
    uint16_t       dtype,
    const uint8_t* idx,
    uint32_t       C
) {
    const uint32_t stride  = kbin_row_stride_bytes(dtype, C);
    const uint32_t b_elems = kbin_dtype_block_elems(dtype);
    const uint32_t b_bytes = kbin_dtype_block_bytes(dtype);
    const uint32_t bits    = kbin_dtype_lut_bits(dtype);
    std::vector<uint8_t> out(stride, 0u);

    const uint32_t n_blk = C / b_elems;
    const uint32_t rem   = C % b_elems;
    uint8_t* dst = out.data();
    const uint8_t* src = idx;

    if (dtype == KBIN_DTYPE_LUT2_PGC16) {
        for (uint32_t b = 0; b < n_blk; ++b, dst += 16, src += 64) {
            for (uint32_t j = 0; j < 16; ++j) {
                dst[j] = static_cast<uint8_t>(
                    (src[j] & 3u) |
                    ((src[j + 16] & 3u) << 2u) |
                    ((src[j + 32] & 3u) << 4u) |
                    ((src[j + 48] & 3u) << 6u));
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT3_PGC16) {
        for (uint32_t b = 0; b < n_blk; ++b, dst += 48, src += 128) {
            for (uint32_t j = 0; j < 16; ++j) {
                dst[j] = static_cast<uint8_t>(
                    (src[j] & 3u) |
                    ((src[j + 16] & 3u) << 2u) |
                    ((src[j + 32] & 3u) << 4u) |
                    ((src[j + 48] & 3u) << 6u));
                dst[16 + j] = static_cast<uint8_t>(
                    (src[j + 64] & 3u) |
                    ((src[j + 80] & 3u) << 2u) |
                    ((src[j + 96] & 3u) << 4u) |
                    ((src[j + 112] & 3u) << 6u));
                uint8_t hi = 0u;
                for (uint32_t p = 0; p < 8; ++p) {
                    hi |= static_cast<uint8_t>(((src[p * 16 + j] >> 2u) & 1u) << p);
                }
                dst[32 + j] = hi;
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT4_PGC16) {
        for (uint32_t b = 0; b < n_blk; ++b, dst += 16, src += 32) {
            for (uint32_t j = 0; j < 16; ++j) {
                dst[j] = static_cast<uint8_t>((src[j] & 0x0Fu) | ((src[j + 16] & 0x0Fu) << 4u));
            }
        }
    } else if (dtype == KBIN_DTYPE_LUT6_PGC16) {
        for (uint32_t b = 0; b < n_blk; ++b, dst += 48, src += 64) {
            for (uint32_t j = 0; j < 16; ++j) {
                dst[j]      = static_cast<uint8_t>((src[j] & 0x0Fu) | ((src[j + 16] & 0x0Fu) << 4u));
                dst[16 + j] = static_cast<uint8_t>((src[j + 32] & 0x0Fu) | ((src[j + 48] & 0x0Fu) << 4u));
                dst[32 + j] = static_cast<uint8_t>(
                    ((src[j] >> 4u) & 3u) |
                    (((src[j + 16] >> 4u) & 3u) << 2u) |
                    (((src[j + 32] >> 4u) & 3u) << 4u) |
                    (((src[j + 48] >> 4u) & 3u) << 6u));
            }
        }
    }
    (void)b_bytes;

    // Universal LSB-first tail packing
    for (uint32_t t = 0; t < rem; ++t) {
        const uint32_t bit_pos = t * bits;
        const uint32_t byte_i  = bit_pos >> 3u;
        const uint32_t bit_off = bit_pos & 7u;
        const uint32_t val = src[t] & ((1u << bits) - 1u);
        dst[byte_i] |= static_cast<uint8_t>((val << bit_off) & 0xFFu);
        if (bit_off + bits > 8u) {
            dst[byte_i + 1u] |= static_cast<uint8_t>(val >> (8u - bit_off));
        }
    }
    return out;
}

struct OwnedTensor {
    kbin_tensor_desc_t   desc{};
    std::string          name;
    std::vector<uint8_t> data;
    std::vector<uint8_t> aux;

    TensorView view() const {
        TensorView v;
        v.desc        = &desc;
        v.name        = name.c_str();
        v.name_length = static_cast<uint32_t>(name.size());
        v.data        = data.data();
        v.data_bytes  = data.size();
        v.aux         = aux.empty() ? nullptr : aux.data();
        v.aux_bytes   = aux.size();
        return v;
    }
};

OwnedTensor make_random_lut_tensor(
    const std::string& name,
    uint16_t           dtype,
    uint32_t           R,
    uint32_t           C,
    uint32_t           seed
) {
    OwnedTensor t;
    t.name = name;
    const uint16_t bits = kbin_dtype_lut_bits(dtype);
    const uint32_t K_ent = 1u << bits;
    const uint16_t grp_sz = 16u;
    const uint32_t n_grp = kbin_num_groups(R, grp_sz);
    const uint32_t stride = kbin_row_stride_bytes(dtype, C);

    t.desc.name_hash        = kbin_fnv1a64(name.data(), name.size());
    t.desc.dtype            = dtype;
    t.desc.ndim             = 2u;
    t.desc.quant_axis       = 0u;
    t.desc.group_size       = grp_sz;
    t.desc.lut_bits         = bits;
    t.desc.num_groups       = n_grp;
    t.desc.shape[0]         = R;
    t.desc.shape[1]         = C;
    t.desc.shape[2]         = 1u;
    t.desc.shape[3]         = 1u;
    t.desc.row_stride_bytes = stride;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_int_distribution<uint32_t> idist(0u, K_ent - 1u);

    t.data.resize(static_cast<size_t>(n_grp) * (2u * K_ent));
    for (uint32_t g = 0; g < n_grp; ++g) {
        uint8_t* lo = t.data.data() + static_cast<size_t>(g) * (2u * K_ent);
        uint8_t* hi = lo + K_ent;
        for (uint32_t k = 0; k < K_ent; ++k) {
            const uint16_t h = f32_to_fp16(fdist(rng));
            lo[k] = static_cast<uint8_t>(h & 0xFFu);
            hi[k] = static_cast<uint8_t>(h >> 8u);
        }
    }

    t.aux.resize(static_cast<size_t>(R) * stride);
    std::vector<uint8_t> row_idx(C);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) row_idx[c] = static_cast<uint8_t>(idist(rng));
        auto packed = pack_row_block_planar(dtype, row_idx.data(), C);
        std::memcpy(t.aux.data() + static_cast<size_t>(r) * stride, packed.data(), stride);
    }

    t.desc.data_bytes = t.data.size();
    t.desc.aux_bytes  = t.aux.size();
    return t;
}

OwnedTensor make_random_int8_tensor(
    const std::string& name,
    uint32_t           R,
    uint32_t           C,
    uint32_t           seed
) {
    OwnedTensor t;
    t.name = name;
    t.desc.name_hash        = kbin_fnv1a64(name.data(), name.size());
    t.desc.dtype            = KBIN_DTYPE_INT8_SYM_PC;
    t.desc.ndim             = 2u;
    t.desc.quant_axis       = 0u;
    t.desc.group_size       = 1u;
    t.desc.lut_bits         = 8u;
    t.desc.num_groups       = R;
    t.desc.shape[0]         = R;
    t.desc.shape[1]         = C;
    t.desc.shape[2]         = 1u;
    t.desc.shape[3]         = 1u;
    t.desc.row_stride_bytes = C;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sdist(0.0005f, 0.05f);
    std::uniform_int_distribution<int> qdist(-127, 127);

    t.data.resize(static_cast<size_t>(R) * 2u);
    auto* scales = reinterpret_cast<uint16_t*>(t.data.data());
    for (uint32_t r = 0; r < R; ++r) scales[r] = f32_to_fp16(sdist(rng));

    t.aux.resize(static_cast<size_t>(R) * C);
    auto* qs = reinterpret_cast<int8_t*>(t.aux.data());
    for (size_t i = 0; i < t.aux.size(); ++i) qs[i] = static_cast<int8_t>(qdist(rng));

    t.desc.data_bytes = t.data.size();
    t.desc.aux_bytes  = t.aux.size();
    return t;
}

OwnedTensor make_dense_fp16_tensor(
    const std::string&        name,
    const std::vector<float>& vals,
    std::initializer_list<uint32_t> shape
) {
    OwnedTensor t;
    t.name = name;
    t.desc.name_hash = kbin_fnv1a64(name.data(), name.size());
    t.desc.dtype     = KBIN_DTYPE_FP16;
    t.desc.ndim      = static_cast<uint8_t>(shape.size());
    t.desc.shape[0]  = t.desc.shape[1] = t.desc.shape[2] = t.desc.shape[3] = 1u;
    int i = 0;
    for (uint32_t d : shape) t.desc.shape[i++] = d;
    if (t.desc.ndim >= 2) {
        const uint32_t cols = t.desc.shape[1] * t.desc.shape[2] * t.desc.shape[3];
        t.desc.row_stride_bytes = cols * 2u;
    }
    t.data.resize(vals.size() * 2u);
    f32_to_fp16_vec(vals.data(), reinterpret_cast<uint16_t*>(t.data.data()), vals.size());
    t.desc.data_bytes = t.data.size();
    return t;
}

OwnedTensor make_dense_fp32_tensor(
    const std::string&        name,
    const std::vector<float>& vals,
    std::initializer_list<uint32_t> shape
) {
    OwnedTensor t;
    t.name = name;
    t.desc.name_hash = kbin_fnv1a64(name.data(), name.size());
    t.desc.dtype     = KBIN_DTYPE_FP32;
    t.desc.ndim      = static_cast<uint8_t>(shape.size());
    t.desc.shape[0]  = t.desc.shape[1] = t.desc.shape[2] = t.desc.shape[3] = 1u;
    int i = 0;
    for (uint32_t d : shape) t.desc.shape[i++] = d;
    if (t.desc.ndim >= 2) {
        const uint32_t cols = t.desc.shape[1] * t.desc.shape[2] * t.desc.shape[3];
        t.desc.row_stride_bytes = cols * 4u;
    }
    t.data.resize(vals.size() * 4u);
    std::memcpy(t.data.data(), vals.data(), t.data.size());
    t.desc.data_bytes = t.data.size();
    return t;
}

struct BuildAsset {
    kbin_asset_kind_t    kind;
    std::string          name;
    std::vector<uint8_t> payload;
};

// Assemble a fully valid, 64B-aligned, SHA-256-signed .kbin v1 byte image.
std::vector<uint8_t> build_kbin_image(
    kbin_model_kind_t             kind,
    std::vector<BuildAsset>       assets,
    std::vector<OwnedTensor>      tensors,
    const std::string&            alias_dst = "",
    const std::string&            alias_src = ""
) {
    std::sort(assets.begin(), assets.end(),
              [](const BuildAsset& a, const BuildAsset& b) { return a.name < b.name; });

    // Optional tied alias
    if (!alias_dst.empty() && !alias_src.empty()) {
        for (const auto& t : tensors) {
            if (t.name == alias_src) {
                OwnedTensor a = t;
                a.name = alias_dst;
                a.desc.name_hash = kbin_fnv1a64(alias_dst.data(), alias_dst.size());
                a.desc.flags |= KBIN_TENSOR_FLAG_ALIASED;
                a.data.clear();
                a.aux.clear();
                tensors.push_back(std::move(a));
                break;
            }
        }
    }
    std::sort(tensors.begin(), tensors.end(),
              [](const OwnedTensor& a, const OwnedTensor& b) { return a.name < b.name; });

    // Build string table
    std::vector<char> strtab;
    auto add_str = [&](const std::string& s) -> uint32_t {
        const uint32_t off = static_cast<uint32_t>(strtab.size());
        strtab.insert(strtab.end(), s.begin(), s.end());
        strtab.push_back('\0');
        return off;
    };

    std::vector<kbin_asset_desc_t>  adescs(assets.size());
    std::vector<kbin_tensor_desc_t> tdescs(tensors.size());
    for (size_t i = 0; i < assets.size(); ++i) {
        adescs[i].kind        = static_cast<uint32_t>(assets[i].kind);
        adescs[i].name_offset = add_str(assets[i].name);
        adescs[i].name_length = static_cast<uint32_t>(assets[i].name.size());
        adescs[i].data_bytes  = assets[i].payload.size();
        Sha256::hash(assets[i].payload.data(), assets[i].payload.size(), adescs[i].sha256);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        tdescs[i] = tensors[i].desc;
        tdescs[i].name_offset = add_str(tensors[i].name);
        tdescs[i].name_length = static_cast<uint32_t>(tensors[i].name.size());
    }

    const uint64_t assets_off  = KBIN_HEADER_SIZE;
    const uint64_t tensors_off = kbin_align_up(assets_off + adescs.size() * KBIN_ASSET_DESC_SIZE, KBIN_ALIGNMENT);
    const uint64_t strings_off = kbin_align_up(tensors_off + tdescs.size() * KBIN_TENSOR_DESC_SIZE, KBIN_ALIGNMENT);
    const uint64_t payload_off = kbin_align_up(strings_off + strtab.size(), KBIN_ALIGNMENT);

    uint64_t cursor = payload_off;
    uint64_t unique_bytes = 0u;
    for (size_t i = 0; i < assets.size(); ++i) {
        adescs[i].data_offset = cursor;
        cursor = kbin_align_up(cursor + assets[i].payload.size(), KBIN_ALIGNMENT);
        unique_bytes += assets[i].payload.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        if ((tdescs[i].flags & KBIN_TENSOR_FLAG_ALIASED) != 0u) continue;
        tdescs[i].data_offset = cursor;
        tdescs[i].data_bytes  = tensors[i].data.size();
        cursor = kbin_align_up(cursor + tensors[i].data.size(), KBIN_ALIGNMENT);
        unique_bytes += tensors[i].data.size();
        if (!tensors[i].aux.empty()) {
            tdescs[i].aux_offset = cursor;
            tdescs[i].aux_bytes  = tensors[i].aux.size();
            cursor = kbin_align_up(cursor + tensors[i].aux.size(), KBIN_ALIGNMENT);
            unique_bytes += tensors[i].aux.size();
        }
    }
    // Resolve alias offsets
    if (!alias_dst.empty() && !alias_src.empty()) {
        size_t src_i = tensors.size(), dst_i = tensors.size();
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i].name == alias_src) src_i = i;
            if (tensors[i].name == alias_dst) dst_i = i;
        }
        if (src_i < tensors.size() && dst_i < tensors.size()) {
            tdescs[dst_i].data_offset = tdescs[src_i].data_offset;
            tdescs[dst_i].data_bytes  = tdescs[src_i].data_bytes;
            tdescs[dst_i].aux_offset  = tdescs[src_i].aux_offset;
            tdescs[dst_i].aux_bytes   = tdescs[src_i].aux_bytes;
        }
    }

    const uint64_t file_size = kbin_align_up(cursor, KBIN_ALIGNMENT);
    std::vector<uint8_t> buf(static_cast<size_t>(file_size), 0u);

    kbin_header_t hdr{};
    hdr.magic                = KBIN_MAGIC;
    hdr.version_major        = KBIN_VERSION_MAJOR;
    hdr.version_minor        = KBIN_VERSION_MINOR;
    hdr.header_size          = KBIN_HEADER_SIZE;
    hdr.model_kind           = static_cast<uint32_t>(kind);
    hdr.flags                = KBIN_FLAG_HAS_SHA256 | KBIN_FLAG_NEON_SPLIT_LUT | KBIN_FLAG_BN_FOLDED;
    if (!alias_dst.empty()) hdr.flags |= KBIN_FLAG_HAS_TIED_ALIASES;
    hdr.file_size            = file_size;
    hdr.assets_offset        = assets_off;
    hdr.num_assets           = static_cast<uint32_t>(adescs.size());
    hdr.asset_desc_size      = KBIN_ASSET_DESC_SIZE;
    hdr.tensors_offset       = tensors_off;
    hdr.num_tensors          = static_cast<uint32_t>(tdescs.size());
    hdr.tensor_desc_size     = KBIN_TENSOR_DESC_SIZE;
    hdr.strings_offset       = strings_off;
    hdr.strings_size         = strtab.size();
    hdr.payload_offset       = payload_off;
    hdr.unique_payload_bytes = unique_bytes;

    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (!adescs.empty()) std::memcpy(buf.data() + assets_off, adescs.data(), adescs.size() * sizeof(kbin_asset_desc_t));
    if (!tdescs.empty()) std::memcpy(buf.data() + tensors_off, tdescs.data(), tdescs.size() * sizeof(kbin_tensor_desc_t));
    if (!strtab.empty()) std::memcpy(buf.data() + strings_off, strtab.data(), strtab.size());

    for (size_t i = 0; i < assets.size(); ++i) {
        if (!assets[i].payload.empty()) {
            std::memcpy(buf.data() + adescs[i].data_offset, assets[i].payload.data(), assets[i].payload.size());
        }
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        if ((tdescs[i].flags & KBIN_TENSOR_FLAG_ALIASED) != 0u) continue;
        if (!tensors[i].data.empty()) {
            std::memcpy(buf.data() + tdescs[i].data_offset, tensors[i].data.data(), tensors[i].data.size());
        }
        if (!tensors[i].aux.empty()) {
            std::memcpy(buf.data() + tdescs[i].aux_offset, tensors[i].aux.data(), tensors[i].aux.size());
        }
    }

    // Compute SHA-256 with [0x60..0x80) zeroed (already 0 in buf)
    uint8_t digest[32];
    Sha256::hash(buf.data(), buf.size(), digest);
    std::memcpy(buf.data() + offsetof(kbin_header_t, content_sha256), digest, 32);
    return buf;
}

std::string hex_digest(const uint8_t d[32]) {
    static const char* kHex = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i * 2)]     = kHex[d[i] >> 4u];
        s[static_cast<size_t>(i * 2 + 1)] = kHex[d[i] & 0x0Fu];
    }
    return s;
}

/* ========================================================================== */
/* 1. SHA-256 & KbinFile Loader Tests                                         */
/* ========================================================================== */

void test_sha256() {
    uint8_t d[32];
    Sha256::hash("", 0, d);
    CHECK(hex_digest(d) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    Sha256::hash("abc", 3, d);
    CHECK(hex_digest(d) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const char* s = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    Sha256::hash(s, std::strlen(s), d);
    CHECK(hex_digest(d) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    std::printf("[PASS] test_sha256\n");
}

void test_kbin_loader() {
    kbin_global_config_t gcfg{};
    gcfg.struct_size = sizeof(gcfg);
    gcfg.enc_hidden_size = 768;
    gcfg.dec_vocab_size = 16384;

    std::vector<BuildAsset> assets;
    BuildAsset ga;
    ga.kind = KBIN_ASSET_GLOBAL_CONFIG;
    ga.name = "global.config";
    ga.payload.resize(sizeof(gcfg));
    std::memcpy(ga.payload.data(), &gcfg, sizeof(gcfg));
    assets.push_back(std::move(ga));

    std::vector<OwnedTensor> tensors;
    tensors.push_back(make_random_lut_tensor("dec.embed.weight", KBIN_DTYPE_LUT3_PGC16, 32, 256, 101));
    tensors.push_back(make_random_lut_tensor("enc.ffn.w", KBIN_DTYPE_LUT2_PGC16, 19, 137, 102));
    tensors.push_back(make_random_int8_tensor("asr.joint.out", 35, 133, 103));
    tensors.push_back(make_dense_fp16_tensor("enc.norm.weight", std::vector<float>(64, 1.25f), {64}));

    auto img = build_kbin_image(
        KBIN_MODEL_KIRINKI_GLOBAL, std::move(assets), std::move(tensors),
        "dec.lm_head.weight", "dec.embed.weight");

    // 1. open_memory + checksum verification
    KbinFile kf_mem;
    std::string err;
    CHECK(KbinFile::open_memory(img.data(), img.size(), true, kf_mem, &err) == KIRINKI_OK);
    CHECK(kf_mem.model_kind() == KBIN_MODEL_KIRINKI_GLOBAL);
    CHECK(kf_mem.num_tensors() == 5u);
    CHECK(kf_mem.mapped_weight_bytes() == 0u);
    CHECK(kf_mem.heap_weight_bytes() == 0u);

    auto emb = kf_mem.find_tensor("dec.embed.weight");
    auto lm  = kf_mem.find_tensor("dec.lm_head.weight");
    CHECK(emb.has_value() && lm.has_value());
    CHECK(emb->data == lm->data && emb->aux == lm->aux);
    CHECK((lm->flags() & KBIN_TENSOR_FLAG_ALIASED) != 0u);

    kbin_global_config_t read_cfg{};
    CHECK(kf_mem.read_global_config(read_cfg, &err) == KIRINKI_OK);
    CHECK(read_cfg.enc_hidden_size == 768u && read_cfg.dec_vocab_size == 16384u);

    // 2. open_fd with non-page-aligned 64-byte aligned offset (mimicking Android AssetFileDescriptor)
    const std::string tmp_path = "/tmp/kirinki_test_loader_fd.bin";
    {
        std::ofstream f(tmp_path, std::ios::binary);
        std::vector<uint8_t> prefix(128u, 0xAAu); // 128 % 64 == 0, 128 % 4096 != 0
        std::vector<uint8_t> suffix(77u, 0xBBu);
        f.write(reinterpret_cast<const char*>(prefix.data()), static_cast<std::streamsize>(prefix.size()));
        f.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
        f.write(reinterpret_cast<const char*>(suffix.data()), static_cast<std::streamsize>(suffix.size()));
    }
    const int fd = ::open(tmp_path.c_str(), O_RDONLY);
    CHECK(fd >= 0);

    KbinFile kf_fd_mmap;
    CHECK(KbinFile::open_fd(fd, 128u, img.size(), /*use_mmap=*/true, /*verify=*/true, kf_fd_mmap, &err) == KIRINKI_OK);
    CHECK(kf_fd_mmap.is_mmap());
    CHECK(kf_fd_mmap.mapped_weight_bytes() == img.size());
    CHECK(kf_fd_mmap.heap_weight_bytes() == 0u);
    CHECK(kf_fd_mmap.find_tensor("enc.ffn.w").has_value());

    // Reject unaligned offset when use_mmap=true
    KbinFile kf_bad_off;
    CHECK(KbinFile::open_fd(fd, 132u, img.size() - 4u, /*use_mmap=*/true, false, kf_bad_off, &err) == KIRINKI_ERR_INVALID_ARG);
    ::close(fd);

    // Allow arbitrary non-64B offset when use_mmap=false (heap copy)
    {
        std::ofstream f(tmp_path, std::ios::binary);
        std::vector<uint8_t> prefix(131u, 0xCCu);
        f.write(reinterpret_cast<const char*>(prefix.data()), static_cast<std::streamsize>(prefix.size()));
        f.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    }
    const int fd2 = ::open(tmp_path.c_str(), O_RDONLY);
    CHECK(fd2 >= 0);
    KbinFile kf_fd_heap;
    CHECK(KbinFile::open_fd(fd2, 131u, img.size(), /*use_mmap=*/false, /*verify=*/true, kf_fd_heap, &err) == KIRINKI_OK);
    CHECK(!kf_fd_heap.is_mmap());
    CHECK(kf_fd_heap.mapped_weight_bytes() == 0u);
    CHECK(kf_fd_heap.heap_weight_bytes() == img.size());
    ::close(fd2);
    ::unlink(tmp_path.c_str());

    // 3. Corrupted byte fails SHA-256 verification
    auto bad_img = img;
    bad_img.back() ^= 0x01u;
    KbinFile kf_corrupt;
    CHECK(KbinFile::open_memory(bad_img.data(), bad_img.size(), true, kf_corrupt, &err) == KIRINKI_ERR_CHECKSUM_MISMATCH);
    // Corrupt magic fails validation
    auto bad_magic = img;
    bad_magic[0] = 'X';
    CHECK(KbinFile::open_memory(bad_magic.data(), bad_magic.size(), false, kf_corrupt, &err) == KIRINKI_ERR_INVALID_FORMAT);

    std::printf("[PASS] test_kbin_loader\n");
}

/* ========================================================================== */
/* 2. ISA Detection & ThreadPool Tests                                        */
/* ========================================================================== */

void test_isa_and_thread_pool() {
    kirinki_isa_info_t info;
    std::memset(&info, 0xCC, sizeof(info)); // Intentionally uninitialized garbage
    CHECK(fill_isa_info(&info) == KIRINKI_OK);
    CHECK(info.struct_size == sizeof(kirinki_isa_info_t));
    CHECK(info.cpu_cores_total >= 1u);
    CHECK(info.isa_name != nullptr && info.isa_name[0] != '\0');
    CHECK(active_isa_flags(KIRINKI_ISA_FORCE_SCALAR) == KIRINKI_ISA_SCALAR);

    for (int32_t nt : {1, 2, 4, 0}) {
        ThreadPool pool(nt, true);
        CHECK(pool.num_threads() >= 1);
        constexpr int64_t N = 50000;
        std::vector<int64_t> out(static_cast<size_t>(N), 0);
        pool.parallel_for(N, 64, [&](int64_t b, int64_t e, int32_t) {
            for (int64_t i = b; i < e; ++i) out[static_cast<size_t>(i)] = i * 3 + 1;
        });
        for (int64_t i = 0; i < N; ++i) {
            CHECK(out[static_cast<size_t>(i)] == i * 3 + 1);
        }
    }
    std::printf("[PASS] test_isa_and_thread_pool (isa=%s, cores=%u, perf=%u)\n",
                info.isa_name, info.cpu_cores_total, info.cpu_cores_perf);
}

void test_big_little_affinity_and_scheduling() {
    // 1. Verify descending cpuinfo_max_freq ordering and 75% perf threshold across SoC topologies.
    {
        // Tensor G6 (Pixel 11) 1+4+2: cpu0-1 2.649 GHz, cpu2-5 3.379 GHz, cpu6 4.109 GHz
        const std::vector<uint64_t> g6_freqs = {
            2649000, 2649000, 3379000, 3379000, 3379000, 3379000, 4109000
        };
        const auto g6_perf = select_perf_core_ids_from_freqs(g6_freqs);
        const auto g6_top  = select_top_perf_cluster_from_freqs(g6_freqs);
        CHECK((g6_perf == std::vector<int>{6, 2, 3, 4, 5}));
        CHECK((g6_top  == std::vector<int>{6}));

        // Oversubscription & single-thread pin-mask resolution
        CHECK((resolve_pin_cores(1, true,  g6_perf, g6_top) == std::vector<int>{6}));
        CHECK((resolve_pin_cores(2, true,  g6_perf, g6_top) == g6_perf));
        CHECK((resolve_pin_cores(4, true,  g6_perf, g6_top) == g6_perf));
        CHECK((resolve_pin_cores(5, true,  g6_perf, g6_top) == g6_perf));
        CHECK(resolve_pin_cores(6, true,   g6_perf, g6_top).empty());
        CHECK(resolve_pin_cores(7, true,   g6_perf, g6_top).empty());
        CHECK(resolve_pin_cores(4, false,  g6_perf, g6_top).empty());
    }
    {
        // Snapdragon 1+3+2+2: 3 tiers above 75%, 2 Little excluded
        const std::vector<uint64_t> sd_freqs = {
            2265600, 2265600, 3148800, 2956800, 2956800, 3148800, 3148800, 3302400
        };
        const auto sd_perf = select_perf_core_ids_from_freqs(sd_freqs);
        const auto sd_top  = select_top_perf_cluster_from_freqs(sd_freqs);
        CHECK((sd_perf == std::vector<int>{7, 2, 5, 6, 3, 4}));
        CHECK((sd_top  == std::vector<int>{7}));
    }
    {
        // Dual-Prime 2+6: top cluster contains both Prime cores
        const std::vector<uint64_t> dual_freqs = {
            1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 3200000, 3200000
        };
        const auto dual_perf = select_perf_core_ids_from_freqs(dual_freqs);
        const auto dual_top  = select_top_perf_cluster_from_freqs(dual_freqs);
        CHECK((dual_perf == std::vector<int>{6, 7}));
        CHECK((dual_top  == std::vector<int>{6, 7}));
    }
    {
        // Homogeneous 8-core & empty inputs
        const std::vector<uint64_t> sym(8, 2400000);
        CHECK(select_perf_core_ids_from_freqs(sym).empty());
        CHECK(select_top_perf_cluster_from_freqs(sym).empty());
        CHECK(select_perf_core_ids_from_freqs({}).empty());
    }

    // 2. Verify workload-aware heterogeneous default thread counts vs Apple/homogeneous & explicit overrides.
    CHECK(resolve_default_threads(0, WorkloadProfile::kGlobalAsr,  7, 5, true)  == 4);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEn110mAsr,  7, 5, true)  == 3);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEditTagger, 7, 5, true)  == 1);
    CHECK(resolve_default_threads(0, WorkloadProfile::kGeneral,    7, 5, true)  == 5);
    CHECK(resolve_default_threads(0, WorkloadProfile::kGlobalAsr,  8, 2, true)  == 2);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEn110mAsr,  8, 2, true)  == 2);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEditTagger, 8, 2, true)  == 1);
    // Explicit num_threads > 0 always honored verbatim
    CHECK(resolve_default_threads(5, WorkloadProfile::kGlobalAsr,  7, 5, true)  == 5);
    CHECK(resolve_default_threads(7, WorkloadProfile::kGlobalAsr,  7, 5, true)  == 7);
    CHECK(resolve_default_threads(4, WorkloadProfile::kEn110mAsr,  7, 5, true)  == 4);
    CHECK(resolve_default_threads(2, WorkloadProfile::kEditTagger, 7, 5, true)  == 2);
    // Apple Silicon / homogeneous defaults unchanged
    CHECK(resolve_default_threads(0, WorkloadProfile::kGlobalAsr,  11, 5, false) == 5);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEn110mAsr,  11, 5, false) == 5);
    CHECK(resolve_default_threads(0, WorkloadProfile::kEditTagger, 11, 5, false) == 5);

    // 3. Exercise ScopedPerfAffinity (including nullptr, nested, and num_threads > perf_cores) on all platforms.
    {
        ThreadPool::ScopedPerfAffinity null_scope(nullptr);
        const auto perf_ids = detect_perf_core_ids();
        const int32_t over_threads = static_cast<int32_t>(perf_ids.size()) + 2;
        ThreadPool pool_1(1, true);
        ThreadPool pool_over(over_threads, true);
        CHECK(pool_over.pin_cores().empty());

        std::atomic<int64_t> sum{0};
        pool_over.parallel_for(2048, 32, [&](int64_t b, int64_t e, int32_t) {
            sum.fetch_add(e - b, std::memory_order_relaxed);
        });
        CHECK(sum.load() == 2048);

        {
            ThreadPool::ScopedPerfAffinity outer(&pool_1);
            ThreadPool::ScopedPerfAffinity nested_same(&pool_1);
            ThreadPool::ScopedPerfAffinity nested_other(&pool_over);
        }
    }

#if defined(__linux__) || defined(__ANDROID__)
    // 4. Live Linux/Android checks: detect_perf_core_ids() descending order + ScopedPerfAffinity restore & cpuset safety.
    auto sets_equal = [](const cpu_set_t& a, const cpu_set_t& b) -> bool {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &a) != CPU_ISSET(i, &b)) return false;
        }
        return true;
    };
    auto is_subset = [](const cpu_set_t& sub, const cpu_set_t& sup) -> bool {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &sub) && !CPU_ISSET(i, &sup)) return false;
        }
        return true;
    };
    auto count_bits = [](const cpu_set_t& s) -> int {
        int c = 0;
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &s)) ++c;
        }
        return c;
    };

    const auto perf_ids = detect_perf_core_ids();
    uint64_t prev_freq = ~uint64_t{0u};
    for (int cpu : perf_ids) {
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        std::ifstream f(path);
        uint64_t khz = 0u;
        if (f >> khz && khz > 0u) {
            CHECK(khz <= prev_freq);
            prev_freq = khz;
        }
    }

    cpu_set_t orig_mask;
    CPU_ZERO(&orig_mask);
    if (::sched_getaffinity(0, sizeof(orig_mask), &orig_mask) == 0) {
        if (!perf_ids.empty()) {
            // 4a. T=1 pins to top perf cluster (or perf fallback) and restores orig_mask on early return.
            ThreadPool pool_1(1, true);
            CHECK(!pool_1.pin_cores().empty());
            CHECK(pool_1.pin_cores()[0] == perf_ids[0]);
            auto run_early_return = [&]() {
                ThreadPool::ScopedPerfAffinity scope(&pool_1);
                cpu_set_t inside;
                CPU_ZERO(&inside);
                CHECK(::sched_getaffinity(0, sizeof(inside), &inside) == 0);
                CHECK(count_bits(inside) > 0);
                CHECK(is_subset(inside, orig_mask));
                // Verify nested scope on same pool is safe
                {
                    ThreadPool::ScopedPerfAffinity inner(&pool_1);
                    cpu_set_t nested;
                    CPU_ZERO(&nested);
                    CHECK(::sched_getaffinity(0, sizeof(nested), &nested) == 0);
                    CHECK(sets_equal(inside, nested));
                }
                return; // Early return must still restore orig_mask
            };
            run_early_return();
            cpu_set_t after_1;
            CPU_ZERO(&after_1);
            CHECK(::sched_getaffinity(0, sizeof(after_1), &after_1) == 0);
            CHECK(sets_equal(orig_mask, after_1));

            // 4b. 2 <= T <= perf_ids.size() pins to shared perf_ids mask and restores cleanly.
            if (perf_ids.size() >= 2u) {
                const int32_t nt = static_cast<int32_t>(std::min<size_t>(perf_ids.size(), 3u));
                ThreadPool pool_p(nt, true);
                CHECK(pool_p.pin_cores() == perf_ids);
                {
                    ThreadPool::ScopedPerfAffinity scope(&pool_p);
                    cpu_set_t inside;
                    CPU_ZERO(&inside);
                    CHECK(::sched_getaffinity(0, sizeof(inside), &inside) == 0);
                    CHECK(is_subset(inside, orig_mask));
                    // If orig_mask intersected perf_set, inside must match the full shared intersection
                    // (proves Prime-seeding widened back to the shared perf cluster mask, not hard-pinned!).
                    cpu_set_t expected_inter;
                    CPU_ZERO(&expected_inter);
                    int inter_count = 0;
                    for (int cpu : perf_ids) {
                        if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &orig_mask)) {
                            CPU_SET(cpu, &expected_inter);
                            ++inter_count;
                        }
                    }
                    if (inter_count > 0) {
                        CHECK(sets_equal(inside, expected_inter));
                    }
                }
                cpu_set_t after_p;
                CPU_ZERO(&after_p);
                CHECK(::sched_getaffinity(0, sizeof(after_p), &after_p) == 0);
                CHECK(sets_equal(orig_mask, after_p));
            }

            // 4c. T > perf_ids.size() clears pin_cores_ and leaves caller mask untouched.
            ThreadPool pool_over(static_cast<int32_t>(perf_ids.size()) + 1, true);
            CHECK(pool_over.pin_cores().empty());
            {
                ThreadPool::ScopedPerfAffinity scope(&pool_over);
                cpu_set_t inside;
                CPU_ZERO(&inside);
                CHECK(::sched_getaffinity(0, sizeof(inside), &inside) == 0);
                CHECK(sets_equal(orig_mask, inside));
            }

            // 4d. Never escape a restricted caller cpuset (both disjoint and fallback-intersection cases)!
            struct RestoreMaskGuard {
                cpu_set_t mask;
                ~RestoreMaskGuard() { (void)::sched_setaffinity(0, sizeof(mask), &mask); }
            };
            if (count_bits(orig_mask) >= 2) {
                RestoreMaskGuard restore_orig{orig_mask};
                int single_cpu = -1;
                for (int i = 0; i < CPU_SETSIZE; ++i) {
                    if (CPU_ISSET(i, &orig_mask)) {
                        single_cpu = i;
                        break;
                    }
                }
                if (single_cpu >= 0) {
                    cpu_set_t restricted;
                    CPU_ZERO(&restricted);
                    CPU_SET(single_cpu, &restricted);
                    if (::sched_setaffinity(0, sizeof(restricted), &restricted) == 0) {
                        {
                            ThreadPool::ScopedPerfAffinity scope(&pool_1);
                            cpu_set_t inside;
                            CPU_ZERO(&inside);
                            CHECK(::sched_getaffinity(0, sizeof(inside), &inside) == 0);
                            CHECK(sets_equal(inside, restricted));
                        }
                        cpu_set_t after_r;
                        CPU_ZERO(&after_r);
                        CHECK(::sched_getaffinity(0, sizeof(after_r), &after_r) == 0);
                        CHECK(sets_equal(after_r, restricted));
                    }
                }
                // Fallback test: allow 1 non-perf CPU + 1 non-top perf CPU (excludes Prime)
                if (perf_ids.size() >= 2u && single_cpu >= 0) {
                    const int non_top_perf = perf_ids.back();
                    if (non_top_perf != single_cpu &&
                        non_top_perf >= 0 && non_top_perf < CPU_SETSIZE &&
                        CPU_ISSET(non_top_perf, &orig_mask)) {
                        cpu_set_t partial;
                        CPU_ZERO(&partial);
                        CPU_SET(single_cpu, &partial);
                        CPU_SET(non_top_perf, &partial);
                        if (::sched_setaffinity(0, sizeof(partial), &partial) == 0) {
                            {
                                ThreadPool::ScopedPerfAffinity scope(&pool_1);
                                cpu_set_t inside;
                                CPU_ZERO(&inside);
                                CHECK(::sched_getaffinity(0, sizeof(inside), &inside) == 0);
                                CHECK(is_subset(inside, partial));
                                CHECK(CPU_ISSET(non_top_perf, &inside));
                            }
                            cpu_set_t after_partial;
                            CPU_ZERO(&after_partial);
                            CHECK(::sched_getaffinity(0, sizeof(after_partial), &after_partial) == 0);
                            CHECK(sets_equal(after_partial, partial));
                        }
                    }
                }
            }
        }
    }
#endif
    std::printf("[PASS] test_big_little_affinity_and_scheduling\n");
}

/* ========================================================================== */
/* 3. LUT / INT8 / FP16 GEMM, GEMV & Embedding Parity Tests                   */
/* ========================================================================== */

void test_fp16_conversion() {
    const float cases[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 65504.0f, -65504.0f, 6.103515625e-5f, 1e-6f};
    for (float v : cases) {
        const uint16_t h = f32_to_fp16(v);
        const float back = fp16_to_f32(h);
        CHECK_NEAR(back, v, std::max(1e-6f, std::fabs(v) * 1e-3f));
    }
    std::vector<uint16_t> hvec(137);
    std::vector<float> fvec(137), roundtrip(137);
    for (size_t i = 0; i < 137; ++i) fvec[i] = static_cast<float>(i) * 0.125f - 8.5f;
    f32_to_fp16_vec(fvec.data(), hvec.data(), 137);
    fp16_to_f32_vec(hvec.data(), roundtrip.data(), 137);
    for (size_t i = 0; i < 137; ++i) {
        CHECK_NEAR(roundtrip[i], fvec[i], 1e-2f);
    }
    std::printf("[PASS] test_fp16_conversion\n");
}

void test_lut_and_int8_gemm_parity() {
    ThreadPool pool(4, true);
    const uint32_t isa_fp16   = active_isa_flags(0u);
    const uint32_t isa_v80    = KIRINKI_ISA_ARM_NEON;
    const uint32_t isa_scalar = KIRINKI_ISA_FORCE_SCALAR;

    struct ShapeCase { uint32_t N, K; int32_t M; float x_scale; };
    const ShapeCase shapes[] = {
        {64, 256, 1, 1.0f},     // Aligned GEMV
        {64, 256, 1, 500.0f},   // Large-scale GEMV (tests FP16 overflow prevention!)
        {64, 256, 5, 1.0f},     // Aligned tiled GEMM (MR=4 + 1 tail)
        {35, 137, 1, 1.0f},     // Unaligned N & K tail GEMV
        {35, 137, 7, 100.0f},   // Unaligned N & K tail GEMM with large X
        {16, 19,  3, 1.0f},     // Pure sub-block K < 128
        {32, 256, 300, 1.0f},   // Tall-M > kMaxBatchM (tests PW1/PW2 fast path + M-batching)
    };

    const uint16_t lut_dtypes[] = {
        KBIN_DTYPE_LUT2_PGC16, KBIN_DTYPE_LUT3_PGC16,
        KBIN_DTYPE_LUT4_PGC16, KBIN_DTYPE_LUT6_PGC16
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    // Test all 4 LUT dtypes
    for (uint16_t dt : lut_dtypes) {
        for (const auto& sc : shapes) {
            auto wt = make_random_lut_tensor("w", dt, sc.N, sc.K, 1000u + dt + sc.N * 7u + sc.K);
            std::vector<float> bvals(sc.N);
            for (float& v : bvals) v = xdist(rng) * 0.5f;
            auto bt = make_dense_fp16_tensor("b", bvals, {sc.N});

            // 1. Bit-exact embedding_lookup_f16 (NEON vs scalar vs kbin_format.h reference)
            std::vector<uint16_t> ref_row(sc.K), neon_row(sc.K), scalar_row(sc.K);
            for (uint32_t row : {0u, sc.N / 2u, sc.N - 1u}) {
                const uint8_t* rp = wt.aux.data() + static_cast<size_t>(row) * wt.desc.row_stride_bytes;
                CHECK(kbin_dequantize_row_lut_fp16_bits(
                    dt, wt.desc.group_size, wt.data.data(), rp, row, sc.K, ref_row.data()) == 0);
                embedding_lookup_f16(wt.view(), static_cast<int32_t>(row), neon_row.data(), isa_fp16);
                embedding_lookup_f16(wt.view(), static_cast<int32_t>(row), scalar_row.data(), isa_scalar);
                CHECK(std::memcmp(ref_row.data(), neon_row.data(), sc.K * 2u) == 0);
                CHECK(std::memcmp(ref_row.data(), scalar_row.data(), sc.K * 2u) == 0);
            }

            // 2. Linear parity across scalar, ARMv8.0 NEON FP32, and ARMv8.2 FP16
            std::vector<float> x(static_cast<size_t>(sc.M) * sc.K);
            for (float& v : x) v = xdist(rng) * sc.x_scale;

            std::vector<float> y_scalar(static_cast<size_t>(sc.M) * sc.N, 0.0f);
            std::vector<float> y_v80(static_cast<size_t>(sc.M) * sc.N, 0.0f);
            std::vector<float> y_fp16(static_cast<size_t>(sc.M) * sc.N, 0.0f);

            const auto bv = bt.view();
            linear(x.data(), wt.view(), &bv, y_scalar.data(), sc.M, &pool, isa_scalar, false);
            linear(x.data(), wt.view(), &bv, y_v80.data(),    sc.M, &pool, isa_v80,    false);
            linear(x.data(), wt.view(), &bv, y_fp16.data(),   sc.M, &pool, isa_fp16,   false);

            const float fp16_norm_tol = 2e-3f * std::sqrt(static_cast<float>(sc.K)) * sc.x_scale * 1.5f;
            for (size_t i = 0; i < y_scalar.size(); ++i) {
                const float ref = y_scalar[i];
                const float tol_v80  = std::max(1e-4f, std::fabs(ref) * 1e-4f);
                const float tol_fp16 = std::max(fp16_norm_tol, std::fabs(ref) * 1e-2f);
                CHECK_NEAR(y_v80[i],  ref, tol_v80);
                CHECK_NEAR(y_fp16[i], ref, tol_fp16);
            }

            // 3. Test accumulate=true
            std::vector<float> y_acc = y_scalar;
            linear(x.data(), wt.view(), &bv, y_acc.data(), sc.M, &pool, isa_fp16, true);
            for (size_t i = 0; i < y_scalar.size(); ++i) {
                const float expected = 2.0f * y_scalar[i];
                const float tol = std::max(fp16_norm_tol, std::fabs(expected) * 1e-2f);
                CHECK_NEAR(y_acc[i], expected, tol);
            }
        }
    }

    // Test INT8_SYM_PC & FP16 & FP32 across aligned + non-16-divisible shapes
    for (const auto& sc : shapes) {
        auto w_i8 = make_random_int8_tensor("i8", sc.N, sc.K, 555u + sc.N + sc.K);
        std::vector<float> fvals(static_cast<size_t>(sc.N) * sc.K);
        for (float& v : fvals) v = xdist(rng);
        auto w_f16 = make_dense_fp16_tensor("f16", fvals, {sc.N, sc.K});
        auto w_f32 = make_dense_fp32_tensor("f32", fvals, {sc.N, sc.K});

        std::vector<float> x(static_cast<size_t>(sc.M) * sc.K);
        for (float& v : x) v = xdist(rng) * sc.x_scale;

        for (const OwnedTensor* wt : {&w_i8, &w_f16, &w_f32}) {
            std::vector<float> ys(static_cast<size_t>(sc.M) * sc.N);
            std::vector<float> y8(static_cast<size_t>(sc.M) * sc.N);
            std::vector<float> yf(static_cast<size_t>(sc.M) * sc.N);
            linear(x.data(), wt->view(), nullptr, ys.data(), sc.M, &pool, isa_scalar, false);
            linear(x.data(), wt->view(), nullptr, y8.data(), sc.M, &pool, isa_v80,    false);
            linear(x.data(), wt->view(), nullptr, yf.data(), sc.M, &pool, isa_fp16,   false);
            const float tol_fast_norm = (wt->desc.dtype == KBIN_DTYPE_FP16)
                ? (2e-3f * std::sqrt(static_cast<float>(sc.K)) * sc.x_scale)
                : ((wt->desc.dtype == KBIN_DTYPE_INT8_SYM_PC)
                    ? (1.5e-4f * std::sqrt(static_cast<float>(sc.K)) * sc.x_scale * 0.05f * 127.0f)
                    : 1e-4f);
            for (size_t i = 0; i < ys.size(); ++i) {
                CHECK_NEAR(y8[i], ys[i], std::max(1e-4f, std::fabs(ys[i]) * 1e-4f));
                CHECK_NEAR(yf[i], ys[i], std::max(tol_fast_norm, std::fabs(ys[i]) * 2e-4f));
            }
        }
    }
    std::printf("[PASS] test_lut_and_int8_gemm_parity\n");
}

/* ========================================================================== */
/* 4. Real KEBD lut3 Bit-Parity Test vs /tmp/kirinki_parity_baselines.json    */
/* ========================================================================== */

void test_real_kebd_lut3_parity() {
    // Optional local Core ML Decoder weight.bin parity check (set KIRINKI_COREML_GLOBAL_DIR to run).
    const char* env_dir = std::getenv("KIRINKI_COREML_GLOBAL_DIR");
    const std::string base_dir = (env_dir != nullptr && env_dir[0] != '\0')
        ? std::string(env_dir)
        : std::string();
    const std::string weight_path =
        base_dir.empty() ? std::string() : (base_dir + "/CohereDecoderStep.mlmodelc/weights/weight.bin");
    const std::string recipe_path =
        base_dir.empty() ? std::string() : (base_dir + "/embed_lut3_recipe.json");
    std::ifstream wf(weight_path, std::ios::binary);
    std::ifstream rf(recipe_path);
    if (base_dir.empty() || !wf.is_open() || !rf.is_open()) {
        std::printf("[SKIP] test_real_kebd_lut3_parity (local Core ML weights not present)\n");
        return;
    }

    // Parse the two ranges (lut + indices) from embed_lut3_recipe.json
    std::string recipe_txt((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
    auto find_range = [&](const std::string& part, size_t& off, size_t& len) -> bool {
        const size_t p = recipe_txt.find("\"" + part + "\"");
        if (p == std::string::npos) return false;
        const size_t o = recipe_txt.find("\"offset\"", p);
        const size_t l = recipe_txt.find("\"length\"", p);
        if (o == std::string::npos || l == std::string::npos) return false;
        off = static_cast<size_t>(std::strtoull(recipe_txt.c_str() + recipe_txt.find(':', o) + 1, nullptr, 10));
        len = static_cast<size_t>(std::strtoull(recipe_txt.c_str() + recipe_txt.find(':', l) + 1, nullptr, 10));
        return true;
    };
    size_t lut_off = 0, lut_len = 0, idx_off = 0, idx_len = 0;
    CHECK(find_range("lut", lut_off, lut_len));
    CHECK(find_range("indices", idx_off, idx_len));

    constexpr uint32_t V = 16384, D = 1024, G = 1024;
    CHECK(lut_len == G * 8u * 2u);
    CHECK(idx_len == static_cast<size_t>(V) * (D * 3u / 8u));

    std::vector<uint16_t> raw_lut(G * 8u);
    std::vector<uint8_t>  raw_idx(idx_len);
    wf.seekg(static_cast<std::streamoff>(lut_off));
    wf.read(reinterpret_cast<char*>(raw_lut.data()), static_cast<std::streamsize>(lut_len));
    wf.seekg(static_cast<std::streamoff>(idx_off));
    wf.read(reinterpret_cast<char*>(raw_idx.data()), static_cast<std::streamsize>(idx_len));

    // Convert into .kbin v1 pre-split LUT + Block-128 planar layout for selected reference token rows
    struct KebdRef {
        int32_t  tok;
        uint16_t first8[8];
        double   sum_f64;
        double   l2_f64;
    };
    // Exact ground-truth values from /tmp/kirinki_parity_baselines.json fingerprints.kebd_embed.rows
    const KebdRef refs[] = {
        {0,  {5146, 35286, 38489, 5146, 38489, 35286, 35286, 35286}, -0.021974802017211914, 0.03261977446830339},
        {3,  {38489, 40489, 38489, 38489, 5146, 35286, 7095, 40489},  0.16501188278198242,  0.057058963941720185},
        {7,  {35286, 5146, 38489, 35286, 35286, 40489, 7095, 35286},  0.10064339637756348,  0.12300450888869983},
        {21, {3926, 3926, 36154, 36154, 36154, 36154, 36154, 3926},  -0.011798381805419922, 0.032316194802479555},
        {50, {7480, 39303, 2895, 37483, 2895, 39303, 40800, 37483},   0.028279423713684082, 0.10397032569809128},
        {62, {2895, 2895, 37483, 2895, 2895, 37483, 39303, 39303},   -0.021229147911071777, 0.12900705625619086},
    };

    // Build pre-split LUT [G, 16]
    OwnedTensor tbl;
    tbl.name = "dec.embed.weight";
    tbl.desc.dtype            = KBIN_DTYPE_LUT3_PGC16;
    tbl.desc.ndim             = 2;
    tbl.desc.group_size       = 16;
    tbl.desc.lut_bits         = 3;
    tbl.desc.num_groups       = G;
    tbl.desc.shape[0]         = V;
    tbl.desc.shape[1]         = D;
    tbl.desc.shape[2]         = 1;
    tbl.desc.shape[3]         = 1;
    tbl.desc.row_stride_bytes = kbin_row_stride_bytes(KBIN_DTYPE_LUT3_PGC16, D);
    tbl.data.resize(G * 16u);
    for (uint32_t g = 0; g < G; ++g) {
        uint8_t* lo = tbl.data.data() + g * 16u;
        uint8_t* hi = lo + 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint16_t h = raw_lut[g * 8u + k];
            lo[k] = static_cast<uint8_t>(h & 0xFFu);
            hi[k] = static_cast<uint8_t>(h >> 8u);
        }
    }
    tbl.aux.resize(static_cast<size_t>(V) * tbl.desc.row_stride_bytes, 0u);

    // Repack only the tested rows from KEBD linear 24-bit -> .kbin Block-128 planar
    const uint32_t kebd_stride = D * 3u / 8u;
    std::vector<uint8_t> unpacked(D);
    for (const auto& ref : refs) {
        const uint8_t* src = raw_idx.data() + static_cast<size_t>(ref.tok) * kebd_stride;
        for (uint32_t blk = 0; blk < D / 8u; ++blk) {
            const uint32_t w = static_cast<uint32_t>(src[blk * 3u]) |
                               (static_cast<uint32_t>(src[blk * 3u + 1u]) << 8u) |
                               (static_cast<uint32_t>(src[blk * 3u + 2u]) << 16u);
            for (uint32_t k = 0; k < 8u; ++k) {
                unpacked[blk * 8u + k] = static_cast<uint8_t>((w >> (k * 3u)) & 7u);
            }
        }
        auto bp = pack_row_block_planar(KBIN_DTYPE_LUT3_PGC16, unpacked.data(), D);
        std::memcpy(tbl.aux.data() + static_cast<size_t>(ref.tok) * tbl.desc.row_stride_bytes, bp.data(), bp.size());
    }

    std::vector<uint16_t> out_u16(D);
    std::vector<float>    out_f32(D);
    for (const auto& ref : refs) {
        embedding_lookup_f16(tbl.view(), ref.tok, out_u16.data(), 0u);
        for (int i = 0; i < 8; ++i) {
            CHECK(out_u16[static_cast<size_t>(i)] == ref.first8[i]);
        }
        embedding_lookup_f32(tbl.view(), ref.tok, out_f32.data(), 0u);
        double sum = 0.0, l2 = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            sum += static_cast<double>(out_f32[d]);
            l2  += static_cast<double>(out_f32[d]) * static_cast<double>(out_f32[d]);
        }
        CHECK_NEAR(sum, ref.sum_f64, 1e-12);
        CHECK_NEAR(std::sqrt(l2), ref.l2_f64, 1e-12);
    }
    std::printf("[PASS] test_real_kebd_lut3_parity (6/6 real Kirinki-Global rows bit-exact!)\n");
}

/* ========================================================================== */
/* 5. Neural Network Ops Tests                                                */
/* ========================================================================== */

void test_norms_and_activations() {
    // RMSNorm with huge values (fp16_safe prevents overflow and matches scale invariance)
    std::vector<float> x = {1e4f, -2e4f, 3e4f, -4e4f, 5e4f, -6e4f, 7e4f, -8e4f};
    std::vector<float> w(8, 1.5f);
    auto wt = make_dense_fp16_tensor("w", w, {8});
    std::vector<float> y_safe(8), y_raw(8);
    rms_norm(x.data(), wt.view(), y_safe.data(), 1, 8, 2.44140625e-10f, true);
    rms_norm(x.data(), wt.view(), y_raw.data(),  1, 8, 2.44140625e-10f, false);
    for (int i = 0; i < 8; ++i) {
        CHECK(std::isfinite(y_safe[static_cast<size_t>(i)]));
        CHECK_NEAR(y_safe[static_cast<size_t>(i)], y_raw[static_cast<size_t>(i)], 1e-4f);
    }

    // LayerNorm eps=1e-12 (Edit-14M)
    std::vector<float> lx = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> lb(8, 0.25f);
    auto bt = make_dense_fp16_tensor("b", lb, {8});
    std::vector<float> ly(8);
    const auto bv = bt.view();
    layer_norm(lx.data(), wt.view(), &bv, ly.data(), 1, 8, 1e-12f);
    double mean_out = 0.0;
    for (float v : ly) mean_out += v;
    CHECK_NEAR(mean_out / 8.0, 0.25, 1e-5);

    // Exact GELU
    std::vector<float> gx = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    gelu_exact_inplace(gx.data(), gx.size());
    CHECK_NEAR(gx[0], -0.04550026f, 1e-5f);
    CHECK_NEAR(gx[2],  0.0f,        1e-6f);
    CHECK_NEAR(gx[3],  0.84134475f, 1e-5f);
    CHECK_NEAR(gx[4],  1.95449974f, 1e-5f);

    std::printf("[PASS] test_norms_and_activations\n");
}

void test_conv_and_subsampler() {
    ThreadPool pool(4, true);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Conv1d depthwise k=9 parity vs direct naive reference
    const int32_t T = 23, C = 32, K = 9;
    std::vector<float> x(static_cast<size_t>(T) * C), y(static_cast<size_t>(T) * C), ref(static_cast<size_t>(T) * C);
    for (float& v : x) v = dist(rng);
    std::vector<float> w_vals(static_cast<size_t>(C) * K), b_vals(static_cast<size_t>(C));
    for (float& v : w_vals) v = dist(rng);
    for (float& v : b_vals) v = dist(rng);
    auto wt = make_dense_fp32_tensor("dw.w", w_vals, {static_cast<uint32_t>(C), 1u, static_cast<uint32_t>(K)});
    auto bt = make_dense_fp32_tensor("dw.b", b_vals, {static_cast<uint32_t>(C)});
    const auto bv = bt.view();
    conv1d_depthwise_time_major(x.data(), wt.view(), &bv, y.data(), T, C, K, /*apply_silu=*/true, &pool);

    for (int32_t t = 0; t < T; ++t) {
        for (int32_t c = 0; c < C; ++c) {
            float s = b_vals[static_cast<size_t>(c)];
            for (int32_t k = 0; k < K; ++k) {
                const int32_t ti = t + k - K / 2;
                if (ti >= 0 && ti < T) {
                    s += x[static_cast<size_t>(ti) * C + c] * w_vals[static_cast<size_t>(c) * K + k];
                }
            }
            ref[static_cast<size_t>(t) * C + c] = s / (1.0f + std::exp(-s));
            CHECK_NEAR(y[static_cast<size_t>(t) * C + c], ref[static_cast<size_t>(t) * C + c], 1e-5f);
        }
    }

    // 2. Full 5-Conv2d masked FastConformer subsampler (Global-like 128-mel -> 16 freq bins)
    const int32_t t_mel = 33, n_mels = 32, sub_c = 16, d_out = 32;
    const int32_t t_out = subsampler_out_frames(t_mel); // 33->17->9->5
    CHECK(t_out == 5);
    const int32_t f_out = subsampler_out_frames(n_mels); // 32->16->8->4
    CHECK(f_out == 4);

    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& e : v) e = dist(rng) * 0.25f;
        return v;
    };
    auto c0_w  = make_dense_fp16_tensor("c0.w",  rand_vec(sub_c * 9), {static_cast<uint32_t>(sub_c), 1, 3, 3});
    auto c0_b  = make_dense_fp16_tensor("c0.b",  rand_vec(sub_c),     {static_cast<uint32_t>(sub_c)});
    auto dw1_w = make_dense_fp16_tensor("dw1.w", rand_vec(sub_c * 9), {static_cast<uint32_t>(sub_c), 1, 3, 3});
    auto dw1_b = make_dense_fp16_tensor("dw1.b", rand_vec(sub_c),     {static_cast<uint32_t>(sub_c)});
    auto pw1_w = make_random_lut_tensor("pw1.w", KBIN_DTYPE_LUT4_PGC16, sub_c, sub_c, 201);
    auto pw1_b = make_dense_fp16_tensor("pw1.b", rand_vec(sub_c),     {static_cast<uint32_t>(sub_c)});
    auto dw2_w = make_dense_fp16_tensor("dw2.w", rand_vec(sub_c * 9), {static_cast<uint32_t>(sub_c), 1, 3, 3});
    auto dw2_b = make_dense_fp16_tensor("dw2.b", rand_vec(sub_c),     {static_cast<uint32_t>(sub_c)});
    auto pw2_w = make_random_lut_tensor("pw2.w", KBIN_DTYPE_LUT4_PGC16, sub_c, sub_c, 202);
    auto pw2_b = make_dense_fp16_tensor("pw2.b", rand_vec(sub_c),     {static_cast<uint32_t>(sub_c)});
    auto out_w = make_random_lut_tensor("out.w", KBIN_DTYPE_LUT4_PGC16, d_out, sub_c * f_out, 203);
    auto out_b = make_dense_fp16_tensor("out.b", std::vector<float>(d_out, 0.0f), {static_cast<uint32_t>(d_out)});

    FastConformerSubsamplerWeights sw;
    sw.c0_w = c0_w.view();   sw.c0_b = c0_b.view();
    sw.dw1_w = dw1_w.view(); sw.dw1_b = dw1_b.view();
    sw.pw1_w = pw1_w.view(); sw.pw1_b = pw1_b.view();
    sw.dw2_w = dw2_w.view(); sw.dw2_b = dw2_b.view();
    sw.pw2_w = pw2_w.view(); sw.pw2_b = pw2_b.view();
    sw.out_w = out_w.view(); sw.out_b = out_b.view();
    sw.activation = SubsamplerAct::SiLU;
    sw.mask_after_all_conv = true;

    std::vector<float> mel = rand_vec(static_cast<size_t>(t_mel) * n_mels);
    std::vector<float> mask(static_cast<size_t>(t_mel), 0.0f);
    for (int32_t t = 0; t < 17; ++t) mask[static_cast<size_t>(t)] = 1.0f; // m3 valid for t=0,1,2; masked for t=3,4!

    std::vector<float> out(static_cast<size_t>(t_out) * d_out, 123.0f);
    std::vector<float> out_mask(static_cast<size_t>(t_out), 0.0f);
    std::vector<float> scratch(fastconformer_subsampler_scratch_floats(t_mel, n_mels, sub_c));
    fastconformer_subsampler(mel.data(), mask.data(), sw, t_mel, n_mels, out.data(), out_mask.data(), scratch.data(), &pool);

    CHECK(out_mask[0] == 1.0f && out_mask[1] == 1.0f && out_mask[2] == 1.0f);
    CHECK(out_mask[3] == 0.0f && out_mask[4] == 0.0f);
    // With zero out_b and strict 5-Conv2d masking, masked output frames [3, 4] must be exact 0.0!
    for (int32_t t = 3; t < t_out; ++t) {
        for (int32_t d = 0; d < d_out; ++d) {
            CHECK_NEAR(out[static_cast<size_t>(t) * d_out + d], 0.0f, 1e-6f);
        }
    }
    std::printf("[PASS] test_conv_and_subsampler\n");
}

void test_attention_rope_relpos_and_lstm() {
    ThreadPool pool(4, true);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. RoPE norm preservation
    const int32_t S = 8, H = 4, D = 16;
    std::vector<float> cos_h(static_cast<size_t>(S) * (D / 2)), sin_h(static_cast<size_t>(S) * (D / 2));
    rope_build_cache(S, D, 10000.0f, cos_h.data(), sin_h.data());
    std::vector<float> rx(static_cast<size_t>(S) * H * D);
    for (float& v : rx) v = dist(rng);
    std::vector<float> rx_orig = rx;
    rope_apply_inplace(rx.data(), S, H, D, 0, cos_h.data(), sin_h.data());
    for (int32_t sh = 0; sh < S * H; ++sh) {
        double n0 = 0.0, n1 = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            n0 += rx_orig[static_cast<size_t>(sh) * D + d] * rx_orig[static_cast<size_t>(sh) * D + d];
            n1 += rx[static_cast<size_t>(sh) * D + d] * rx[static_cast<size_t>(sh) * D + d];
        }
        CHECK_NEAR(n0, n1, 1e-5);
    }

    // 2. Causal GQA KV-cache: step-by-step (prefill 3 + 5 single steps) == full prefill 8
    const int32_t HQ = 8, HKV = 4, HD = 16, MAX_L = 16;
    std::vector<float> q(static_cast<size_t>(S) * HQ * HD);
    std::vector<float> k(static_cast<size_t>(S) * HKV * HD);
    std::vector<float> v(static_cast<size_t>(S) * HKV * HD);
    for (float& e : q) e = dist(rng);
    for (float& e : k) e = dist(rng);
    for (float& e : v) e = dist(rng);

    std::vector<float> kc1(static_cast<size_t>(HKV) * MAX_L * HD, 0.0f);
    std::vector<float> vc1(static_cast<size_t>(HKV) * MAX_L * HD, 0.0f);
    std::vector<float> out_full(static_cast<size_t>(S) * HQ * HD, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    sdpa_causal_kv_cache(q.data(), k.data(), v.data(), kc1.data(), vc1.data(), out_full.data(),
                         S, 0, MAX_L, HQ, HKV, HD, scale, &pool);

    std::vector<float> kc2(static_cast<size_t>(HKV) * MAX_L * HD, 0.0f);
    std::vector<float> vc2(static_cast<size_t>(HKV) * MAX_L * HD, 0.0f);
    std::vector<float> out_step(static_cast<size_t>(S) * HQ * HD, 0.0f);
    sdpa_causal_kv_cache(q.data(), k.data(), v.data(), kc2.data(), vc2.data(), out_step.data(),
                         3, 0, MAX_L, HQ, HKV, HD, scale, &pool);
    for (int32_t s = 3; s < S; ++s) {
        sdpa_causal_kv_cache(
            q.data() + static_cast<size_t>(s) * HQ * HD,
            k.data() + static_cast<size_t>(s) * HKV * HD,
            v.data() + static_cast<size_t>(s) * HKV * HD,
            kc2.data(), vc2.data(),
            out_step.data() + static_cast<size_t>(s) * HQ * HD,
            1, s, MAX_L, HQ, HKV, HD, scale, &pool);
    }
    for (size_t i = 0; i < out_full.size(); ++i) {
        CHECK_NEAR(out_step[i], out_full[i], 1e-5f);
    }

    // 3. 110M RelPos MHA vs explicit NeMo pad(1,0)->view->drop_row0->view rel_shift reference
    const int32_t T = 11, RH = 4, RD = 16, P_LEN = 375;
    std::vector<float> rq(static_cast<size_t>(T) * RH * RD);
    std::vector<float> rk(static_cast<size_t>(T) * RH * RD);
    std::vector<float> rv(static_cast<size_t>(T) * RH * RD);
    std::vector<float> ru(static_cast<size_t>(RH) * RD);
    std::vector<float> rvb(static_cast<size_t>(RH) * RD);
    std::vector<float> rpos(static_cast<size_t>(RH) * RD * P_LEN);
    for (float& e : rq) e = dist(rng);
    for (float& e : rk) e = dist(rng);
    for (float& e : rv) e = dist(rng);
    for (float& e : ru) e = dist(rng);
    for (float& e : rvb) e = dist(rng);
    for (float& e : rpos) e = dist(rng);
    auto u_t   = make_dense_fp32_tensor("u", ru, {static_cast<uint32_t>(RH), static_cast<uint32_t>(RD)});
    auto v_t   = make_dense_fp32_tensor("v", rvb, {static_cast<uint32_t>(RH), static_cast<uint32_t>(RD)});
    auto pos_t = make_dense_fp32_tensor("pos", rpos, {static_cast<uint32_t>(RH), static_cast<uint32_t>(RD), static_cast<uint32_t>(P_LEN)});
    std::vector<float> vmask(static_cast<size_t>(T), 1.0f);
    vmask[T - 1] = 0.0f; vmask[T - 2] = 0.0f;

    std::vector<float> rel_out(static_cast<size_t>(T) * RH * RD, 0.0f);
    rel_pos_mha_110m(rq.data(), rk.data(), rv.data(), u_t.view(), v_t.view(), pos_t.view(),
                     vmask.data(), rel_out.data(), T, RH, RD, &pool);

    // Explicit NeMo rel_shift reference on sliced [188 - T : 187 + T]
    const int32_t center = P_LEN / 2; // 187
    const int32_t rel_len = 2 * T - 1;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(RD));
    for (int32_t h = 0; h < RH; ++h) {
        // matrix_bd_raw [T, 2*T-1]
        std::vector<float> bd_raw(static_cast<size_t>(T) * rel_len, 0.0f);
        for (int32_t i = 0; i < T; ++i) {
            for (int32_t p = 0; p < rel_len; ++p) {
                float s = 0.0f;
                const int32_t col = (center - (T - 1)) + p;
                for (int32_t d = 0; d < RD; ++d) {
                    const float qv_d = rq[(i * RH + h) * RD + d] + rvb[h * RD + d];
                    s += qv_d * rpos[(h * RD + d) * P_LEN + col];
                }
                bd_raw[static_cast<size_t>(i) * rel_len + p] = s;
            }
        }
        // pad(1, 0) -> [T, 2*T] -> flat drop first T -> [T, 2*T-1]
        std::vector<float> padded(static_cast<size_t>(T) * (rel_len + 1), 0.0f);
        for (int32_t i = 0; i < T; ++i) {
            for (int32_t p = 0; p < rel_len; ++p) {
                padded[static_cast<size_t>(i) * (rel_len + 1) + (p + 1)] = bd_raw[static_cast<size_t>(i) * rel_len + p];
            }
        }
        for (int32_t i = 0; i < T; ++i) {
            if (vmask[static_cast<size_t>(i)] <= 0.5f) {
                for (int32_t d = 0; d < RD; ++d) {
                    CHECK_NEAR(rel_out[(i * RH + h) * RD + d], 0.0f, 1e-6f);
                }
                continue;
            }
            std::vector<float> sc(static_cast<size_t>(T));
            for (int32_t j = 0; j < T; ++j) {
                if (vmask[static_cast<size_t>(j)] <= 0.5f) {
                    sc[static_cast<size_t>(j)] = -1e30f;
                    continue;
                }
                float ac = 0.0f;
                for (int32_t d = 0; d < RD; ++d) {
                    ac += (rq[(i * RH + h) * RD + d] + ru[h * RD + d]) * rk[(j * RH + h) * RD + d];
                }
                const float bd = padded[static_cast<size_t>(T) + static_cast<size_t>(i) * rel_len + j];
                sc[static_cast<size_t>(j)] = (ac + bd) * inv_s;
            }
            softmax_inplace(sc.data(), static_cast<size_t>(T));
            for (int32_t d = 0; d < RD; ++d) {
                float ref_v = 0.0f;
                for (int32_t j = 0; j < T; ++j) {
                    if (vmask[static_cast<size_t>(j)] > 0.5f) {
                        ref_v += sc[static_cast<size_t>(j)] * rv[(j * RH + h) * RD + d];
                    }
                }
                CHECK_NEAR(rel_out[(i * RH + h) * RD + d], ref_v, 1e-5f);
            }
        }
    }

    // 4. 1-layer LSTM step (INT8_SYM_PC, canonical [i, f, g, o], aliasing h/c in-place)
    const uint32_t LH = 64;
    auto w_ih = make_random_int8_tensor("ih", 4 * LH, LH, 701);
    auto w_hh = make_random_int8_tensor("hh", 4 * LH, LH, 702);
    std::vector<float> lb(4 * LH);
    for (float& e : lb) e = dist(rng);
    auto b_l = make_dense_fp16_tensor("lb", lb, {4 * LH});

    std::vector<float> lx(LH), lh(LH), lc(LH);
    for (float& e : lx) e = dist(rng);
    for (float& e : lh) e = dist(rng);
    for (float& e : lc) e = dist(rng);

    std::vector<float> lh_ref = lh, lc_ref = lc;
    std::vector<float> lh_neon = lh, lc_neon = lc;
    lstm_step_ifgo(lx.data(), lh_ref.data(), lc_ref.data(), w_ih.view(), w_hh.view(), b_l.view(),
                   lh_ref.data(), lc_ref.data(), nullptr, nullptr, KIRINKI_ISA_FORCE_SCALAR);
    lstm_step_ifgo(lx.data(), lh_neon.data(), lc_neon.data(), w_ih.view(), w_hh.view(), b_l.view(),
                   lh_neon.data(), lc_neon.data(), nullptr, &pool, 0u);
    for (uint32_t i = 0; i < LH; ++i) {
        CHECK_NEAR(lh_neon[i], lh_ref[i], 2e-3f);
        CHECK_NEAR(lc_neon[i], lc_ref[i], 2e-3f);
    }

    std::printf("[PASS] test_attention_rope_relpos_and_lstm\n");
}

/* ========================================================================== */
/* 6. Mel Frontend Tests (128-mel Parity vs Baselines + 80-mel Reflect Pad)   */
/* ========================================================================== */

bool load_wav_pcm16_mono(const std::string& path, std::vector<float>& samples) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() < 44) return false;
    size_t off = 12, data_start = 44, data_size = data.size() - 44;
    while (off + 8 <= data.size()) {
        const uint32_t sz = static_cast<uint32_t>(data[off + 4]) |
                            (static_cast<uint32_t>(data[off + 5]) << 8u) |
                            (static_cast<uint32_t>(data[off + 6]) << 16u) |
                            (static_cast<uint32_t>(data[off + 7]) << 24u);
        if (std::memcmp(data.data() + off, "data", 4) == 0) {
            data_start = off + 8;
            data_size = std::min<size_t>(sz, data.size() - data_start);
            break;
        }
        off += 8 + sz + (sz & 1u);
    }
    const size_t n = data_size / 2u;
    samples.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int16_t s = static_cast<int16_t>(
            static_cast<uint16_t>(data[data_start + i * 2u]) |
            (static_cast<uint16_t>(data[data_start + i * 2u + 1u]) << 8u));
        samples[i] = static_cast<float>(s) / 32768.0f;
    }
    return true;
}

void test_mel_frontends() {
    MelFrontend mel128;
    std::string err;
    CHECK(mel128.init(MelFrontend::config_global_128(), nullptr, nullptr, &err) == KIRINKI_OK);

    // Real WAV parity against /tmp/kirinki_parity_baselines.json fingerprints.slaney_mel
    struct MelRef {
        const char* wav;
        int32_t t_mel;
        int32_t feat_len;
        double  l2_norm;
        float   frame0_first4[4];
        int32_t mid_idx;
        float   mid_first4[4];
    };
    const MelRef refs[] = {
        {
            "/tmp/kirinki_parity_clips/en_short_filler_itn_3s.wav",
            313, 312, 199.51881936775132,
            {-1.225553f, -1.329374f, -1.342534f, -1.367706f},
            156,
            {-0.517663f, -0.097588f, 0.058237f, 0.730665f},
        },
        {
            "/tmp/kirinki_parity_clips/fleurs_en_10s.wav",
            1003, 1002, 357.94360791910714,
            {-0.860325f, -1.037504f, -1.0439f, -0.527193f},
            501,
            {-0.649236f, -0.174747f, 0.679357f, -0.043238f},
        },
        {
            "/tmp/kirinki_parity_clips/fleurs_zh_10s.wav",
            1001, 1000, 357.59049677506897,
            {-0.777896f, -0.792375f, -0.812637f, -0.929137f},
            500,
            {0.684796f, 1.632445f, 1.647196f, 1.600812f},
        },
    };

    int tested_real = 0;
    for (const auto& r : refs) {
        std::vector<float> pcm;
        if (!load_wav_pcm16_mono(r.wav, pcm)) continue;
        const MelOutput out = mel128.extract(pcm.data(), pcm.size());
        CHECK(out.t_mel == r.t_mel);
        CHECK(out.feat_len == r.feat_len);
        CHECK(out.n_mels == 128);
        double sq = 0.0;
        for (float v : out.features) sq += static_cast<double>(v) * static_cast<double>(v);
        CHECK_NEAR(std::sqrt(sq), r.l2_norm, 2e-3);
        for (int i = 0; i < 4; ++i) {
            CHECK_NEAR(out.features[static_cast<size_t>(i)], r.frame0_first4[i], 2e-4f);
            CHECK_NEAR(out.features[static_cast<size_t>(r.mid_idx) * 128u + static_cast<size_t>(i)],
                       r.mid_first4[i], 2e-4f);
        }
        // Trailing padded frame (>= feat_len) must be strictly zero
        for (int32_t t = out.feat_len; t < out.t_mel; ++t) {
            for (int f = 0; f < 128; ++f) {
                CHECK(out.features[static_cast<size_t>(t) * 128u + static_cast<size_t>(f)] == 0.0f);
            }
        }
        ++tested_real;
    }

    // 80-mel Slaney STFT loaded via KBIN_ASSET_MEL_FRONTEND with KBIN_MEL_FLAG_REFLECT_PAD + embedded fb/win
    auto fb80  = MelFrontend::build_slaney_filterbank(257, 80, 0.0, 8000.0, 16000.0, true);
    auto win400 = MelFrontend::build_hann_window(400, false);

    kbin_mel_frontend_header_t mhdr{};
    mhdr.struct_size    = sizeof(mhdr);
    mhdr.sample_rate    = 16000;
    mhdr.n_fft          = 512;
    mhdr.win_length     = 400;
    mhdr.hop_length     = 160;
    mhdr.n_mels         = 80;
    mhdr.n_freq_bins    = 257;
    mhdr.flags          = KBIN_MEL_FLAG_HAS_FB_F32 | KBIN_MEL_FLAG_HAS_WINDOW_F32 |
                          KBIN_MEL_FLAG_SLANEY_NORM | KBIN_MEL_FLAG_REFLECT_PAD;
    mhdr.preemphasis    = 0.97f;
    mhdr.log_zero_guard = 5.960464477539063e-8f;
    mhdr.norm_eps       = 1e-5f;
    mhdr.fmin           = 0.0f;
    mhdr.fmax           = 8000.0f;
    mhdr.dither         = 0.0f;
    mhdr.fb_offset      = 64u;
    mhdr.window_offset  = static_cast<uint32_t>(kbin_align_up(64u + fb80.size() * 4u, 64u));

    std::vector<uint8_t> masset(mhdr.window_offset + win400.size() * 4u, 0u);
    std::memcpy(masset.data(), &mhdr, sizeof(mhdr));
    std::memcpy(masset.data() + mhdr.fb_offset, fb80.data(), fb80.size() * 4u);
    std::memcpy(masset.data() + mhdr.window_offset, win400.data(), win400.size() * 4u);

    kbin_asset_desc_t adesc{};
    adesc.kind = KBIN_ASSET_MEL_FRONTEND;
    AssetView av;
    av.desc  = &adesc;
    av.name  = "asr.mel";
    av.name_length = 7;
    av.data  = masset.data();
    av.bytes = masset.size();

    MelFrontend mel80;
    CHECK(mel80.init_from_asset(av, &err) == KIRINKI_OK);
    CHECK(mel80.config().n_mels == 80u);
    CHECK(mel80.config().reflect_pad == true);
    CHECK(mel80.config().feat_len_floor == false);

    // Test normal + ultra-short edge lengths with reflect pad (no OOB!)
    for (size_t n : {size_t{1}, size_t{10}, size_t{160}, size_t{400}, size_t{16000}}) {
        std::vector<float> sine(n);
        for (size_t i = 0; i < n; ++i) sine[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
        auto out80 = mel80.extract(sine.data(), sine.size());
        CHECK(out80.n_mels == 80);
        CHECK(out80.t_mel == static_cast<int32_t>(1u + n / 160u));
        CHECK(out80.feat_len == out80.t_mel);
        for (float v : out80.features) CHECK(std::isfinite(v));
    }

    std::printf("[PASS] test_mel_frontends (128-mel real WAV clips verified=%d/3, 80-mel asset+reflect OK)\n", tested_real);
}

void test_real_exported_kbin_files() {
    const char* global_path = "/tmp/kirinki_portable_kbin/kirinki-global-v1.kbin";
    const char* m110_path   = "/tmp/kirinki_portable_kbin/kirinki-110m-v1.kbin";
    if (::access(global_path, R_OK) != 0 || ::access(m110_path, R_OK) != 0) {
        std::printf("[SKIP] test_real_exported_kbin_files (real .kbin artifacts not present)\n");
        return;
    }

    ThreadPool pool(4, true);
    std::string err;

    // 1. Open real kirinki-global-v1.kbin via read-only MAP_SHARED mmap + full SHA-256 verification
    KbinFile kg;
    CHECK(KbinFile::open(global_path, /*use_mmap=*/true, /*verify_checksum=*/true, kg, &err) == KIRINKI_OK);
    CHECK(kg.is_mmap());
    CHECK(kg.model_kind() == KBIN_MODEL_KIRINKI_GLOBAL);
    CHECK(kg.num_tensors() == 785u);
    CHECK(kg.mapped_weight_bytes() == kg.file_size());
    CHECK(kg.heap_weight_bytes() == 0u);

    auto emb = kg.find_tensor("dec.embed.weight");
    auto lm  = kg.find_tensor("dec.lm_head.weight");
    CHECK(emb.has_value() && lm.has_value());
    CHECK(emb->data == lm->data && emb->aux == lm->aux);

    // Verify real KEBD lut3 bit-parity directly out of kirinki-global-v1.kbin!
    const uint16_t tok0_ref[8]  = {5146, 35286, 38489, 5146, 38489, 35286, 35286, 35286};
    const uint16_t tok62_ref[8] = {2895, 2895, 37483, 2895, 2895, 37483, 39303, 39303};
    std::vector<uint16_t> row16(1024);
    embedding_lookup_f16(*emb, 0, row16.data(), 0u);
    for (int i = 0; i < 8; ++i) CHECK(row16[static_cast<size_t>(i)] == tok0_ref[i]);
    embedding_lookup_f16(*lm, 62, row16.data(), 0u);
    for (int i = 0; i < 8; ++i) CHECK(row16[static_cast<size_t>(i)] == tok62_ref[i]);

    // Verify global.mel asset loads cleanly with reflect_pad == false
    auto gmel_asset = kg.find_asset("global.mel");
    CHECK(gmel_asset.has_value());
    MelFrontend gmel;
    CHECK(gmel.init_from_asset(*gmel_asset, &err) == KIRINKI_OK);
    CHECK(gmel.config().n_mels == 128u && !gmel.config().reflect_pad && gmel.config().feat_len_floor);

    // Helper: verify Scalar vs ARMv8.0 NEON FP32 (<1e-4) AND vs ARMv8.2 FP16 (L2-scaled FP16 tol)
    auto verify_real_tensor = [&](const TensorView& tv, float freq) {
        const uint32_t N = tv.rows(), K = tv.cols();
        std::vector<float> x(K);
        double x_sq = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            x[k] = std::cos(static_cast<float>(k) * freq);
            x_sq += static_cast<double>(x[k]) * static_cast<double>(x[k]);
        }
        const float x_l2 = static_cast<float>(std::sqrt(x_sq));

        std::vector<float> ys(N), y8(N), yf(N), wrow(K);
        linear(x.data(), tv, nullptr, ys.data(), 1, &pool, KIRINKI_ISA_FORCE_SCALAR, false);
        linear(x.data(), tv, nullptr, y8.data(), 1, &pool, KIRINKI_ISA_ARM_NEON, false);
        linear(x.data(), tv, nullptr, yf.data(), 1, &pool, 0u, false);

        for (uint32_t n = 0; n < N; ++n) {
            CHECK_NEAR(y8[n], ys[n], std::max(1e-4f, std::fabs(ys[n]) * 1e-4f));
            if (tv.dtype() == KBIN_DTYPE_FP32) {
                CHECK_NEAR(yf[n], ys[n], std::max(1e-4f, std::fabs(ys[n]) * 1e-4f));
            } else if (tv.dtype() == KBIN_DTYPE_INT8_SYM_PC) {
                dequantize_row_f32(tv, n, wrow.data(), KIRINKI_ISA_FORCE_SCALAR);
                double w_sq = 0.0;
                for (uint32_t k = 0; k < K; ++k) w_sq += static_cast<double>(wrow[k]) * static_cast<double>(wrow[k]);
                // 15-bit Split-INT8 SDOT: 20x tighter than FP16 tolerance.
                const float tol_dp = std::max(2e-4f, 1e-4f * x_l2 * static_cast<float>(std::sqrt(w_sq)));
                CHECK_NEAR(yf[n], ys[n], tol_dp);
            } else {
                dequantize_row_f32(tv, n, wrow.data(), KIRINKI_ISA_FORCE_SCALAR);
                double w_sq = 0.0;
                for (uint32_t k = 0; k < K; ++k) w_sq += static_cast<double>(wrow[k]) * static_cast<double>(wrow[k]);
                const float tol_f16 = std::max(1e-3f, 2e-3f * x_l2 * static_cast<float>(std::sqrt(w_sq)));
                CHECK_NEAR(yf[n], ys[n], tol_f16);
            }
        }
    };

    // Verify live lut_gemm NEON vs Scalar parity on real LUT2/LUT3/LUT4 weights from kirinki-global-v1.kbin
    for (const char* tname : {"enc.layers.0.ffn1.gate.weight", "dec.layers.0.sa.q.weight", "enc.subs.out.weight"}) {
        auto tv = kg.find_tensor(tname);
        CHECK(tv.has_value());
        verify_real_tensor(*tv, 0.03f);
    }

    // 2. Open real kirinki-110m-v1.kbin via mmap + full SHA-256 verification
    KbinFile k110;
    CHECK(KbinFile::open(m110_path, /*use_mmap=*/true, /*verify_checksum=*/true, k110, &err) == KIRINKI_OK);
    CHECK(k110.model_kind() == KBIN_MODEL_KIRINKI_110M_EDIT_BUNDLE);
    CHECK(k110.num_tensors() == 818u);

    auto amel_asset = k110.find_asset("asr.mel");
    CHECK(amel_asset.has_value());
    MelFrontend amel;
    CHECK(amel.init_from_asset(*amel_asset, &err) == KIRINKI_OK);
    CHECK(amel.config().n_mels == 80u && amel.config().reflect_pad && !amel.config().feat_len_floor);

    // Verify live LUT6 & INT8_SYM_PC & LUT4 parity on real 110M + Edit-14M weights (incl. non-16-divisible [1030, 640]!)
    for (const char* tname : {"asr.enc.layers.0.ffn1.linear1.weight", "asr.dec.lstm.weight_ih", "asr.joint.out.weight", "edit.classifier.weight"}) {
        auto tv = k110.find_tensor(tname);
        CHECK(tv.has_value());
        verify_real_tensor(*tv, 0.05f);
    }

    std::printf("[PASS] test_real_exported_kbin_files (kirinki-global-v1.kbin 785t + kirinki-110m-v1.kbin 818t verified live!)\n");
}

/* ========================================================================== */
/* 7. ARM64 Throughput Benchmarks (--bench)                                   */
/* ========================================================================== */

void run_benchmarks() {
    kirinki_isa_info_t info;
    fill_isa_info(&info);
    ThreadPool pool(0, true);
    ThreadPool::ScopedPerfAffinity perf_scope(&pool);

    std::printf("\n=== Kirinki Core Kernels ARM64 Benchmark ===\n");
    std::printf("ISA: %s | Threads: %d (cores=%u, perf=%u)\n",
                info.isa_name, pool.num_threads(), info.cpu_cores_total, info.cpu_cores_perf);

    auto bench_linear = [&](const char* label, uint16_t dtype, uint32_t N, uint32_t K, int32_t M, int iters) {
        OwnedTensor wt = (dtype == KBIN_DTYPE_INT8_SYM_PC)
            ? make_random_int8_tensor(label, N, K, 1234)
            : make_random_lut_tensor(label, dtype, N, K, 1234);

        std::vector<float> x(static_cast<size_t>(M) * K, 0.25f);
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        // Warmup
        linear(x.data(), wt.view(), nullptr, y.data(), M, &pool, 0u, false);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            linear(x.data(), wt.view(), nullptr, y.data(), M, &pool, 0u, false);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double weight_bytes = static_cast<double>(wt.data.size() + wt.aux.size());
        const double gbps = (weight_bytes / 1e9) / (ms / 1e3);
        const double gflops = (2.0 * static_cast<double>(M) * N * K / 1e9) / (ms / 1e3);
        std::printf("  %-28s M=%3d [%5u x %4u]: %6.3f ms | %6.1f GB/s | %6.1f GFLOP/s\n",
                    label, M, N, K, ms, gbps, gflops);
        return ms;
    };

    std::printf("\n--- GEMV (M = 1, Autoregressive Decoder & 110M LSTM/Joint) ---\n");
    const double ms_dec_qkv  = bench_linear("LUT3 Dec SA/CA [1024x1024]",  KBIN_DTYPE_LUT3_PGC16, 1024,  1024, 1, 80);
    const double ms_dec_kv   = bench_linear("LUT3 Dec GQA KV [512x1024]",  KBIN_DTYPE_LUT3_PGC16, 512,   1024, 1, 80);
    const double ms_dec_mlp  = bench_linear("LUT3 Dec MLP [3072x1024]",    KBIN_DTYPE_LUT3_PGC16, 3072,  1024, 1, 40);
    const double ms_lm_head  = bench_linear("LUT3 LM Head [16384x1024]",   KBIN_DTYPE_LUT3_PGC16, 16384, 1024, 1, 20);
    const double ms_lstm     = bench_linear("INT8 110M LSTM [2560x640]",   KBIN_DTYPE_INT8_SYM_PC, 2560, 640,  1, 80);
    bench_linear("INT8 110M Joint [1030x640]",   KBIN_DTYPE_INT8_SYM_PC, 1030, 640,  1, 80);
    bench_linear("LUT2 Enc FFN [2304x768]",      KBIN_DTYPE_LUT2_PGC16, 2304, 768,  1, 60);
    bench_linear("LUT4 Subs Out [768x4096]",     KBIN_DTYPE_LUT4_PGC16, 768,  4096, 1, 40);
    bench_linear("LUT6 110M FFN [2048x512]",     KBIN_DTYPE_LUT6_PGC16, 2048, 512,  1, 60);

    // 4L Global decoder step linear budget:
    // per layer: 2x [1024x1024] SA (q,o) + 2x [512x1024] SA (k,v) + 2x [1024x1024] CA (q,o) + 3x [3072x1024] MLP
    // + 1x [16384x1024] LM head
    const double est_dec_step_ms = 4.0 * (4.0 * ms_dec_qkv + 2.0 * ms_dec_kv + 3.0 * ms_dec_mlp) + ms_lm_head;
    std::printf("  => Est. Kirinki-Global 4L Decoder step (linears): %.2f ms (%.0f tok/s)\n",
                est_dec_step_ms, 1000.0 / est_dec_step_ms);
    std::printf("  => Est. Kirinki-110M LSTM step (2x INT8 GEMV):    %.3f ms\n", 2.0 * ms_lstm);

    std::printf("\n--- Tiled GEMM (5s M=63 & 15s M=188 FastConformer Encoder) ---\n");
    for (int32_t M : {63, 188}) {
        const double ms_ffn  = bench_linear("LUT2 Enc FFN [2304x768]",  KBIN_DTYPE_LUT2_PGC16, 2304, 768,  M, 10);
        const double ms_attn = bench_linear("LUT3 Enc Attn [768x768]",  KBIN_DTYPE_LUT3_PGC16, 768,  768,  M, 10);
        const double ms_pw1  = bench_linear("LUT3 Enc Conv [1536x768]", KBIN_DTYPE_LUT3_PGC16, 1536, 768,  M, 10);
        const double ms_subs = bench_linear("LUT4 Subs Out [768x4096]", KBIN_DTYPE_LUT4_PGC16, 768,  4096, M, 10);
        const double ms_110  = bench_linear("LUT6 110M FFN [2048x512]", KBIN_DTYPE_LUT6_PGC16, 2048, 512,  M, 10);
        if (M == 188) {
            bench_linear("LUT4 Subs PW1 [256x256]", KBIN_DTYPE_LUT4_PGC16, 256, 256, 12000, 10);
            bench_linear("INT8 110M JEnc [640x512]", KBIN_DTYPE_INT8_SYM_PC, 640, 512, M, 10);
        }
        // 24L Global encoder linear budget: per layer ~6x FFN(2304x768), 4x Attn(768x768), 1x PW1(1536x768), 1x PW2(768x768)
        const double est_enc_ms = 24.0 * (6.0 * ms_ffn + 5.0 * ms_attn + ms_pw1) + ms_subs;
        const double audio_s = (M == 63) ? 5.0 : 15.0;
        std::printf("  => Est. Kirinki-Global 24L Enc (%.0fs, linears): %.1f ms (%.1fx RTFx)\n",
                    audio_s, est_enc_ms, (audio_s * 1000.0) / est_enc_ms);
        (void)ms_110;
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    test_sha256();
    test_kbin_loader();
    test_isa_and_thread_pool();
    test_big_little_affinity_and_scheduling();
    test_fp16_conversion();
    test_lut_and_int8_gemm_parity();
    test_real_kebd_lut3_parity();
    test_norms_and_activations();
    test_conv_and_subsampler();
    test_attention_rope_relpos_and_lstm();
    test_mel_frontends();
    test_real_exported_kbin_files();

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL KERNEL TESTS PASSED (0 failures)\n");

    if (do_bench) {
        run_benchmarks();
    }
    return 0;
}
