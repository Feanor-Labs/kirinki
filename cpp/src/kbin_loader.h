/*
 * kbin_loader.h — Read-only mmap / fd / memory loader for .kbin v1 containers
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIRINKI_KBIN_LOADER_H
#define KIRINKI_KBIN_LOADER_H

#include "../include/kbin_format.h"
#include "../include/kirinki.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirinki {

/** Self-contained FIPS 180-4 SHA-256 (zero external dependencies). */
class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    void finish(uint8_t out_digest[32]);

    static void hash(const void* data, size_t len, uint8_t out_digest[32]);

private:
    void compress(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t total_bytes_;
    uint8_t  buffer_[64];
    size_t   buffer_len_;
};

/** Non-owning view of an embedded binary asset inside an open KbinFile. */
struct AssetView {
    const kbin_asset_desc_t* desc        = nullptr;
    const char*              name        = nullptr;
    uint32_t                 name_length = 0;
    const uint8_t*           data        = nullptr;
    uint64_t                 bytes       = 0;

    bool valid() const noexcept { return desc != nullptr && data != nullptr; }
    kbin_asset_kind_t kind() const noexcept {
        return desc ? static_cast<kbin_asset_kind_t>(desc->kind)
                    : static_cast<kbin_asset_kind_t>(0);
    }
    std::string_view name_view() const noexcept {
        return name ? std::string_view(name, name_length) : std::string_view();
    }
};

/** Non-owning view of a tensor inside an open KbinFile. */
struct TensorView {
    const kbin_tensor_desc_t* desc        = nullptr;
    const char*               name        = nullptr;
    uint32_t                  name_length = 0;
    const uint8_t*            data        = nullptr; /**< Dense weights OR pre-split LUT / INT8 scales. */
    uint64_t                  data_bytes  = 0;
    const uint8_t*            aux         = nullptr; /**< Packed LUT indices OR int8 weights (nullptr if dense). */
    uint64_t                  aux_bytes   = 0;

    bool valid() const noexcept { return desc != nullptr && data != nullptr; }
    std::string_view name_view() const noexcept {
        return name ? std::string_view(name, name_length) : std::string_view();
    }
    kbin_dtype_t dtype() const noexcept {
        return desc ? static_cast<kbin_dtype_t>(desc->dtype)
                    : static_cast<kbin_dtype_t>(0);
    }
    uint8_t ndim() const noexcept { return desc ? desc->ndim : 0; }
    uint32_t shape(int dim) const noexcept {
        return (desc && dim >= 0 && dim < 4) ? desc->shape[dim] : 0;
    }
    uint32_t rows() const noexcept { return desc ? desc->shape[0] : 0; }
    uint32_t cols() const noexcept {
        if (!desc) return 0;
        if (desc->ndim <= 1) return 1;
        return desc->shape[1] * desc->shape[2] * desc->shape[3];
    }
    uint64_t numel() const noexcept {
        if (!desc) return 0;
        return static_cast<uint64_t>(desc->shape[0]) *
               static_cast<uint64_t>(desc->shape[1]) *
               static_cast<uint64_t>(desc->shape[2]) *
               static_cast<uint64_t>(desc->shape[3]);
    }
    uint32_t row_stride_bytes() const noexcept { return desc ? desc->row_stride_bytes : 0; }
    uint16_t group_size() const noexcept { return desc ? desc->group_size : 0; }
    uint16_t lut_bits() const noexcept { return desc ? desc->lut_bits : 0; }
    uint32_t num_groups() const noexcept { return desc ? desc->num_groups : 0; }
    uint32_t flags() const noexcept { return desc ? desc->flags : 0; }

    const float* fp32() const noexcept {
        return (desc && desc->dtype == KBIN_DTYPE_FP32)
            ? reinterpret_cast<const float*>(data)
            : nullptr;
    }
    const uint16_t* fp16() const noexcept {
        return (desc && desc->dtype == KBIN_DTYPE_FP16)
            ? reinterpret_cast<const uint16_t*>(data)
            : nullptr;
    }
    const int32_t* i32() const noexcept {
        return (desc && desc->dtype == KBIN_DTYPE_INT32)
            ? reinterpret_cast<const int32_t*>(data)
            : nullptr;
    }
    const uint16_t* i8_scales() const noexcept {
        return (desc && desc->dtype == KBIN_DTYPE_INT8_SYM_PC)
            ? reinterpret_cast<const uint16_t*>(data)
            : nullptr;
    }
    const int8_t* i8_weights() const noexcept {
        return (desc && desc->dtype == KBIN_DTYPE_INT8_SYM_PC)
            ? reinterpret_cast<const int8_t*>(aux)
            : nullptr;
    }
};

/**
 * Owns a validated read-only mapping (POSIX MAP_SHARED mmap, heap copy, or
 * caller-owned memory buffer) of a .kbin v1 container.
 *
 * Thread-safe for concurrent read-only queries after open().
 */
class KbinFile {
public:
    KbinFile() = default;
    ~KbinFile();

    KbinFile(const KbinFile&) = delete;
    KbinFile& operator=(const KbinFile&) = delete;
    KbinFile(KbinFile&& other) noexcept;
    KbinFile& operator=(KbinFile&& other) noexcept;

    /** Open from filesystem path. `use_mmap=true` uses read-only MAP_SHARED mmap. */
    static kirinki_status_t open(
        const char*  path,
        bool         use_mmap,
        bool         verify_checksum,
        KbinFile&    out,
        std::string* err = nullptr
    );

    /**
     * Open from an open POSIX file descriptor (e.g. Android AssetFileDescriptor).
     * Does NOT take ownership of `fd`. Handles non-page-aligned `byte_offset` via
     * page-down mmap alignment; when `use_mmap == true`, `byte_offset % 64 == 0` is
     * required (returns KIRINKI_ERR_INVALID_ARG otherwise). Any `byte_offset` is
     * permitted when `use_mmap == false`.
     * If `byte_size == 0`, derives size from `fstat(fd) - byte_offset`.
     */
    static kirinki_status_t open_fd(
        int          fd,
        uint64_t     byte_offset,
        uint64_t     byte_size,
        bool         use_mmap,
        bool         verify_checksum,
        KbinFile&    out,
        std::string* err = nullptr
    );

    /**
     * Open from a caller-owned buffer. Caller keeps `data` alive until close()/destroy.
     */
    static kirinki_status_t open_memory(
        const void*  data,
        size_t       size,
        bool         verify_checksum,
        KbinFile&    out,
        std::string* err = nullptr
    );

    void close() noexcept;

    bool is_open() const noexcept { return base_ != nullptr; }
    const kbin_header_t& header() const noexcept { return *header_; }
    kbin_model_kind_t model_kind() const noexcept {
        return header_ ? static_cast<kbin_model_kind_t>(header_->model_kind)
                       : KBIN_MODEL_UNKNOWN;
    }
    uint64_t file_size() const noexcept { return size_; }
    const uint8_t* raw_bytes() const noexcept { return base_; }

    /** Memory accounting for kirinki_memory_stats_t. */
    bool is_mmap() const noexcept { return backing_ == Backing::Mmap; }
    uint64_t mapped_weight_bytes() const noexcept {
        return backing_ == Backing::Mmap ? size_ : 0u;
    }
    uint64_t heap_weight_bytes() const noexcept {
        return backing_ == Backing::HeapCopy ? size_ : 0u;
    }

    uint32_t num_assets() const noexcept { return header_ ? header_->num_assets : 0u; }
    uint32_t num_tensors() const noexcept { return header_ ? header_->num_tensors : 0u; }

    /** O(log A) asset lookup by exact UTF-8 name. */
    std::optional<AssetView> find_asset(std::string_view name) const noexcept;
    /** Linear scan over assets (tiny A) by kind. */
    std::optional<AssetView> find_asset_by_kind(kbin_asset_kind_t kind) const noexcept;
    AssetView asset_at(uint32_t index) const noexcept;

    /** O(log N) tensor lookup by canonical UTF-8 name. */
    std::optional<TensorView> find_tensor(std::string_view name) const noexcept;
    kirinki_status_t require_tensor(
        std::string_view name,
        TensorView&      out,
        std::string*     err = nullptr
    ) const;
    TensorView tensor_at(uint32_t index) const noexcept;

    /** Compute and verify whole-file SHA-256 against header.content_sha256. */
    bool verify_sha256(std::string* err = nullptr) const;

    /** Typed config asset readers with size/bounds validation. */
    kirinki_status_t read_global_config(kbin_global_config_t& out, std::string* err = nullptr) const;
    kirinki_status_t read_110m_config(kbin_110m_config_t& out, std::string* err = nullptr) const;
    kirinki_status_t read_edit_config(kbin_edit_config_t& out, std::string* err = nullptr) const;

private:
    enum class Backing { None, Mmap, HeapCopy, ExternalMemory };

    kirinki_status_t parse_and_validate(bool verify_checksum, std::string* err);
    void move_from(KbinFile&& other) noexcept;

    Backing                   backing_     = Backing::None;
    void*                     map_ptr_     = nullptr; /**< Original mmap() or aligned heap ptr. */
    size_t                    map_len_     = 0;       /**< Original mmap() length (incl. page delta). */
    const uint8_t*            base_        = nullptr; /**< Logical start of .kbin image. */
    uint64_t                  size_        = 0;
    const kbin_header_t*      header_      = nullptr;
    const kbin_asset_desc_t*  assets_      = nullptr;
    const kbin_tensor_desc_t* tensors_     = nullptr;
    const char*               strings_     = nullptr;
    uint64_t                  strings_len_ = 0;
};

} // namespace kirinki

#endif /* KIRINKI_KBIN_LOADER_H */
