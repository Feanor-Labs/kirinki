/*
 * kbin_loader.cpp — Read-only mmap / fd / memory loader for .kbin v1 containers
 *
 * Copyright (c) 2026 Feanor Labs
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kbin_loader.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace kirinki {

namespace {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
}

inline void write_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v >> 24u);
    p[1] = static_cast<uint8_t>(v >> 16u);
    p[2] = static_cast<uint8_t>(v >> 8u);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

const char* validate_err_str(kbin_validate_err_t e) noexcept {
    switch (e) {
        case KBIN_VALID_OK:                return "ok";
        case KBIN_VALID_ERR_NULL:          return "null header";
        case KBIN_VALID_ERR_TOO_SMALL:     return "file smaller than 128-byte header";
        case KBIN_VALID_ERR_BAD_MAGIC:     return "bad .kbin magic";
        case KBIN_VALID_ERR_BAD_VERSION:   return "unsupported .kbin major version";
        case KBIN_VALID_ERR_BAD_SIZES:     return "unexpected header or descriptor size";
        case KBIN_VALID_ERR_BAD_ALIGNMENT: return "section offset or file size not 64-byte aligned";
        case KBIN_VALID_ERR_OUT_OF_BOUNDS: return "header table range exceeds file bounds";
        case KBIN_VALID_ERR_MISSING_FLAG:  return "missing mandatory KBIN_FLAG_NEON_SPLIT_LUT flag";
        case KBIN_VALID_ERR_BAD_MODEL_KIND:return "unknown model_kind in .kbin header";
        case KBIN_VALID_ERR_SECTION_ORDER: return "overlapping or out-of-order .kbin sections";
        default:                           return "invalid .kbin header";
    }
}

uint64_t get_page_size() noexcept {
    long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<uint64_t>(ps) : 4096u;
}

} // namespace

/* ========================================================================== */
/* Sha256                                                                     */
/* ========================================================================== */

Sha256::Sha256() {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    total_bytes_ = 0u;
    buffer_len_  = 0u;
}

void Sha256::compress(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = read_be32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1    = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch    = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0    = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, size_t len) {
    if (len == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_bytes_ += static_cast<uint64_t>(len);

    if (buffer_len_ > 0) {
        const size_t take = std::min(len, size_t{64} - buffer_len_);
        std::memcpy(buffer_ + buffer_len_, p, take);
        buffer_len_ += take;
        p += take;
        len -= take;
        if (buffer_len_ == 64) {
            compress(buffer_);
            buffer_len_ = 0;
        }
    }

    while (len >= 64) {
        compress(p);
        p += 64;
        len -= 64;
    }

    if (len > 0) {
        std::memcpy(buffer_, p, len);
        buffer_len_ = len;
    }
}

void Sha256::finish(uint8_t out_digest[32]) {
    const uint64_t total_bits = total_bytes_ * 8u;
    buffer_[buffer_len_++] = 0x80u;
    if (buffer_len_ > 56) {
        std::memset(buffer_ + buffer_len_, 0, 64 - buffer_len_);
        compress(buffer_);
        buffer_len_ = 0;
    }
    std::memset(buffer_ + buffer_len_, 0, 56 - buffer_len_);
    write_be32(buffer_ + 56, static_cast<uint32_t>(total_bits >> 32u));
    write_be32(buffer_ + 60, static_cast<uint32_t>(total_bits & 0xFFFFFFFFu));
    compress(buffer_);
    buffer_len_ = 0;

    for (int i = 0; i < 8; ++i) {
        write_be32(out_digest + i * 4, state_[i]);
    }
}

void Sha256::hash(const void* data, size_t len, uint8_t out_digest[32]) {
    Sha256 ctx;
    ctx.update(data, len);
    ctx.finish(out_digest);
}

/* ========================================================================== */
/* KbinFile                                                                   */
/* ========================================================================== */

KbinFile::~KbinFile() {
    close();
}

KbinFile::KbinFile(KbinFile&& other) noexcept {
    move_from(std::move(other));
}

KbinFile& KbinFile::operator=(KbinFile&& other) noexcept {
    if (this != &other) {
        close();
        move_from(std::move(other));
    }
    return *this;
}

void KbinFile::move_from(KbinFile&& other) noexcept {
    backing_     = other.backing_;
    map_ptr_     = other.map_ptr_;
    map_len_     = other.map_len_;
    base_        = other.base_;
    size_        = other.size_;
    header_      = other.header_;
    assets_      = other.assets_;
    tensors_     = other.tensors_;
    strings_     = other.strings_;
    strings_len_ = other.strings_len_;

    other.backing_     = Backing::None;
    other.map_ptr_     = nullptr;
    other.map_len_     = 0;
    other.base_        = nullptr;
    other.size_        = 0;
    other.header_      = nullptr;
    other.assets_      = nullptr;
    other.tensors_     = nullptr;
    other.strings_     = nullptr;
    other.strings_len_ = 0;
}

void KbinFile::close() noexcept {
    if (backing_ == Backing::Mmap && map_ptr_ != nullptr) {
        ::munmap(map_ptr_, map_len_);
    } else if (backing_ == Backing::HeapCopy && map_ptr_ != nullptr) {
        std::free(map_ptr_);
    }
    backing_     = Backing::None;
    map_ptr_     = nullptr;
    map_len_     = 0;
    base_        = nullptr;
    size_        = 0;
    header_      = nullptr;
    assets_      = nullptr;
    tensors_     = nullptr;
    strings_     = nullptr;
    strings_len_ = 0;
}

kirinki_status_t KbinFile::open(
    const char*  path,
    bool         use_mmap,
    bool         verify_checksum,
    KbinFile&    out,
    std::string* err
) {
    if (!path || path[0] == '\0') {
        set_err(err, "kbin path is null or empty");
        return KIRINKI_ERR_INVALID_ARG;
    }

    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        set_err(err, std::string("failed to open .kbin file '") + path + "': " + std::strerror(errno));
        return KIRINKI_ERR_IO;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        set_err(err, std::string("fstat failed on '") + path + "': " + std::strerror(e));
        return KIRINKI_ERR_IO;
    }
    if (st.st_size < static_cast<off_t>(KBIN_HEADER_SIZE)) {
        ::close(fd);
        set_err(err, "file smaller than 128-byte .kbin header");
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    const kirinki_status_t status = open_fd(
        fd, 0u, static_cast<uint64_t>(st.st_size), use_mmap, verify_checksum, out, err);
    ::close(fd);
    return status;
}

kirinki_status_t KbinFile::open_fd(
    int          fd,
    uint64_t     byte_offset,
    uint64_t     byte_size,
    bool         use_mmap,
    bool         verify_checksum,
    KbinFile&    out,
    std::string* err
) {
    if (fd < 0) {
        set_err(err, "invalid file descriptor");
        return KIRINKI_ERR_INVALID_ARG;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        set_err(err, std::string("fstat(fd) failed: ") + std::strerror(errno));
        return KIRINKI_ERR_IO;
    }
    if (st.st_size < 0) {
        set_err(err, "negative file size from fstat");
        return KIRINKI_ERR_IO;
    }
    const uint64_t file_len = static_cast<uint64_t>(st.st_size);
    if (byte_offset > file_len) {
        set_err(err, "byte_offset exceeds file length");
        return KIRINKI_ERR_INVALID_ARG;
    }
    if (byte_size == 0u) {
        byte_size = file_len - byte_offset;
    }
    if (byte_size > file_len - byte_offset) {
        set_err(err, "byte_offset + byte_size exceeds file length");
        return KIRINKI_ERR_INVALID_ARG;
    }
    if (byte_size < KBIN_HEADER_SIZE) {
        set_err(err, "slice smaller than 128-byte .kbin header");
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    KbinFile tmp;

    if (use_mmap) {
        if ((byte_offset % KBIN_ALIGNMENT) != 0u) {
            set_err(err, "open_fd with use_mmap=1 requires 64-byte aligned byte_offset");
            return KIRINKI_ERR_INVALID_ARG;
        }
        const uint64_t page_size = get_page_size();
        const uint64_t map_off   = byte_offset & ~(page_size - 1u);
        const uint64_t delta     = byte_offset - map_off;
        if (byte_size > std::numeric_limits<size_t>::max() - delta ||
            map_off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
            set_err(err, "mmap range overflow");
            return KIRINKI_ERR_INVALID_ARG;
        }
        const size_t map_len = static_cast<size_t>(byte_size + delta);
        void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
        if (mapped == MAP_FAILED) {
            set_err(err, std::string("mmap failed: ") + std::strerror(errno));
            return KIRINKI_ERR_IO;
        }
        tmp.backing_ = Backing::Mmap;
        tmp.map_ptr_ = mapped;
        tmp.map_len_ = map_len;
        tmp.base_    = static_cast<const uint8_t*>(mapped) + delta;
        tmp.size_    = byte_size;
    } else {
        if (byte_size > std::numeric_limits<size_t>::max()) {
            set_err(err, "file size exceeds address space");
            return KIRINKI_ERR_OUT_OF_MEMORY;
        }
        void* buf = nullptr;
        if (::posix_memalign(&buf, KBIN_ALIGNMENT, static_cast<size_t>(byte_size)) != 0 || !buf) {
            set_err(err, "failed to allocate 64B-aligned buffer for .kbin heap copy");
            return KIRINKI_ERR_OUT_OF_MEMORY;
        }
        auto* dst = static_cast<uint8_t*>(buf);
        uint64_t done = 0;
        while (done < byte_size) {
            const uint64_t cur_off = byte_offset + done;
            if (cur_off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                std::free(buf);
                set_err(err, "pread offset overflow");
                return KIRINKI_ERR_IO;
            }
            const size_t want = static_cast<size_t>(std::min<uint64_t>(byte_size - done, 16u * 1024u * 1024u));
            const ssize_t n = ::pread(fd, dst + done, want, static_cast<off_t>(cur_off));
            if (n < 0) {
                if (errno == EINTR) continue;
                const int e = errno;
                std::free(buf);
                set_err(err, std::string("pread failed: ") + std::strerror(e));
                return KIRINKI_ERR_IO;
            }
            if (n == 0) {
                std::free(buf);
                set_err(err, "unexpected EOF while reading .kbin from fd");
                return KIRINKI_ERR_IO;
            }
            done += static_cast<uint64_t>(n);
        }
        tmp.backing_ = Backing::HeapCopy;
        tmp.map_ptr_ = buf;
        tmp.map_len_ = static_cast<size_t>(byte_size);
        tmp.base_    = dst;
        tmp.size_    = byte_size;
    }

    const kirinki_status_t st_val = tmp.parse_and_validate(verify_checksum, err);
    if (st_val != KIRINKI_OK) {
        return st_val;
    }
    out = std::move(tmp);
    return KIRINKI_OK;
}

kirinki_status_t KbinFile::open_memory(
    const void*  data,
    size_t       size,
    bool         verify_checksum,
    KbinFile&    out,
    std::string* err
) {
    if (!data) {
        set_err(err, "open_memory data pointer is null");
        return KIRINKI_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(data) % alignof(kbin_header_t)) != 0u) {
        set_err(err, "open_memory buffer must be at least 8-byte aligned (64-byte recommended)");
        return KIRINKI_ERR_INVALID_ARG;
    }
    if (size < KBIN_HEADER_SIZE) {
        set_err(err, "memory buffer smaller than 128-byte .kbin header");
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    KbinFile tmp;
    tmp.backing_ = Backing::ExternalMemory;
    tmp.base_    = static_cast<const uint8_t*>(data);
    tmp.size_    = static_cast<uint64_t>(size);

    const kirinki_status_t st_val = tmp.parse_and_validate(verify_checksum, err);
    if (st_val != KIRINKI_OK) {
        return st_val;
    }
    out = std::move(tmp);
    return KIRINKI_OK;
}

kirinki_status_t KbinFile::parse_and_validate(bool verify_checksum, std::string* err) {
    header_ = reinterpret_cast<const kbin_header_t*>(base_);
    const kbin_validate_err_t verr = kbin_validate_header(header_, size_);
    if (verr != KBIN_VALID_OK) {
        set_err(err, std::string("invalid .kbin header: ") + validate_err_str(verr));
        return KIRINKI_ERR_INVALID_FORMAT;
    }

    assets_      = reinterpret_cast<const kbin_asset_desc_t*>(base_ + header_->assets_offset);
    tensors_     = reinterpret_cast<const kbin_tensor_desc_t*>(base_ + header_->tensors_offset);
    strings_     = reinterpret_cast<const char*>(base_ + header_->strings_offset);
    strings_len_ = header_->strings_size;

    // Validate asset directory (bounds, 64B payload alignment, lexicographical order)
    std::string_view prev_asset;
    for (uint32_t i = 0; i < header_->num_assets; ++i) {
        const kbin_asset_desc_t& a = assets_[i];
        if (a.name_offset > strings_len_ ||
            a.name_length > strings_len_ - a.name_offset ||
            (a.name_offset + a.name_length < strings_len_ && strings_[a.name_offset + a.name_length] != '\0')) {
            set_err(err, "asset descriptor name out of string table bounds");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        const std::string_view name(strings_ + a.name_offset, a.name_length);
        if (i > 0 && !(prev_asset < name)) {
            set_err(err, "asset directory is not strictly lexicographically sorted");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        prev_asset = name;

        if ((a.data_offset % KBIN_ALIGNMENT) != 0u ||
            a.data_offset < header_->payload_offset ||
            a.data_offset > size_ ||
            a.data_bytes > size_ - a.data_offset) {
            set_err(err, "asset payload out of bounds or misaligned: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }
    }

    // Validate tensor directory (bounds, alignment, hash, sort order, dtype payload sizes)
    std::string_view prev_tensor;
    for (uint32_t i = 0; i < header_->num_tensors; ++i) {
        const kbin_tensor_desc_t& t = tensors_[i];
        if (t.name_offset > strings_len_ ||
            t.name_length > strings_len_ - t.name_offset ||
            (t.name_offset + t.name_length < strings_len_ && strings_[t.name_offset + t.name_length] != '\0')) {
            set_err(err, "tensor descriptor name out of string table bounds");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        const std::string_view name(strings_ + t.name_offset, t.name_length);
        if (t.name_hash != kbin_fnv1a64(name.data(), name.size())) {
            set_err(err, "tensor name_hash mismatch: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        if (i > 0 && !(prev_tensor < name)) {
            set_err(err, "tensor directory is not strictly lexicographically sorted");
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        prev_tensor = name;

        if (t.reserved0 != 0u || t.reserved1 != 0u) {
            set_err(err, "non-zero reserved field in tensor descriptor: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        if (t.ndim < 1u || t.ndim > 4u || t.shape[0] == 0u) {
            set_err(err, "invalid tensor ndim/shape: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        for (int d = t.ndim; d < 4; ++d) {
            if (t.shape[d] != 1u) {
                set_err(err, "non-1 trailing shape dim in tensor descriptor: " + std::string(name));
                return KIRINKI_ERR_INVALID_FORMAT;
            }
        }
        uint64_t numel = 1u;
        for (int d = 0; d < 4; ++d) {
            if (t.shape[d] == 0u || numel > std::numeric_limits<uint64_t>::max() / t.shape[d]) {
                set_err(err, "tensor shape overflow or zero dim: " + std::string(name));
                return KIRINKI_ERR_INVALID_FORMAT;
            }
            numel *= t.shape[d];
        }
        const uint32_t R = t.shape[0];
        const uint64_t C64 = (t.ndim <= 1u) ? 1u : (numel / R);
        if (C64 > std::numeric_limits<uint32_t>::max()) {
            set_err(err, "tensor row elements overflow: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }
        const uint32_t C = static_cast<uint32_t>(C64);

        if ((t.data_offset % KBIN_ALIGNMENT) != 0u ||
            t.data_offset < header_->payload_offset ||
            t.data_offset > size_ ||
            t.data_bytes > size_ - t.data_offset) {
            set_err(err, "tensor data payload out of bounds or misaligned: " + std::string(name));
            return KIRINKI_ERR_INVALID_FORMAT;
        }

        if (t.dtype == KBIN_DTYPE_FP32 || t.dtype == KBIN_DTYPE_FP16 || t.dtype == KBIN_DTYPE_INT32) {
            const uint64_t elem_sz = (t.dtype == KBIN_DTYPE_FP16) ? 2u : 4u;
            if (t.aux_offset != 0u || t.aux_bytes != 0u || t.data_bytes != numel * elem_sz) {
                set_err(err, "dense tensor payload size mismatch: " + std::string(name));
                return KIRINKI_ERR_INVALID_FORMAT;
            }
        } else if (kbin_dtype_is_lut(t.dtype)) {
            const uint16_t bits = kbin_dtype_lut_bits(t.dtype);
            const uint32_t expected_groups = kbin_num_groups(R, t.group_size);
            const uint64_t expected_lut = kbin_lut_payload_bytes(R, t.group_size, bits);
            const uint32_t expected_stride = kbin_row_stride_bytes(t.dtype, C);
            const uint64_t expected_aux = static_cast<uint64_t>(R) * static_cast<uint64_t>(expected_stride);
            if (t.group_size == 0u || t.lut_bits != bits || t.num_groups != expected_groups ||
                t.data_bytes != expected_lut || t.row_stride_bytes != expected_stride ||
                (t.aux_offset % KBIN_ALIGNMENT) != 0u ||
                t.aux_offset < header_->payload_offset ||
                t.aux_offset > size_ ||
                t.aux_bytes > size_ - t.aux_offset ||
                t.aux_bytes != expected_aux) {
                set_err(err, "LUT tensor metadata/payload mismatch: " + std::string(name));
                return KIRINKI_ERR_INVALID_FORMAT;
            }
        } else if (t.dtype == KBIN_DTYPE_INT8_SYM_PC) {
            const uint64_t expected_scales = kbin_int8_scales_bytes(R);
            const uint64_t expected_aux = static_cast<uint64_t>(R) * static_cast<uint64_t>(C);
            if (t.data_bytes != expected_scales || t.row_stride_bytes != C ||
                (t.aux_offset % KBIN_ALIGNMENT) != 0u ||
                t.aux_offset < header_->payload_offset ||
                t.aux_offset > size_ ||
                t.aux_bytes > size_ - t.aux_offset ||
                t.aux_bytes != expected_aux) {
                set_err(err, "INT8_SYM_PC tensor metadata/payload mismatch: " + std::string(name));
                return KIRINKI_ERR_INVALID_FORMAT;
            }
        } else {
            set_err(err, "unsupported tensor dtype in .kbin: " + std::string(name));
            return KIRINKI_ERR_UNSUPPORTED;
        }
    }

    if (verify_checksum) {
        if ((header_->flags & KBIN_FLAG_HAS_SHA256) == 0u) {
            set_err(err, "checksum verification requested but KBIN_FLAG_HAS_SHA256 is not set");
            return KIRINKI_ERR_CHECKSUM_MISMATCH;
        }
        if (!verify_sha256(err)) {
            return KIRINKI_ERR_CHECKSUM_MISMATCH;
        }
    }

    return KIRINKI_OK;
}

bool KbinFile::verify_sha256(std::string* err) const {
    if (!is_open()) {
        set_err(err, "cannot verify SHA-256 on closed KbinFile");
        return false;
    }
    static constexpr uint8_t kZero32[32] = {};
    constexpr size_t kShaOff = offsetof(kbin_header_t, content_sha256);

    Sha256 ctx;
    ctx.update(base_, kShaOff);
    ctx.update(kZero32, 32);
    if (size_ > kShaOff + 32u) {
        ctx.update(base_ + kShaOff + 32u, static_cast<size_t>(size_ - (kShaOff + 32u)));
    }
    uint8_t digest[32];
    ctx.finish(digest);

    uint8_t diff = 0u;
    for (int i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(digest[i] ^ header_->content_sha256[i]);
    }
    if (diff != 0u) {
        set_err(err, ".kbin content SHA-256 mismatch");
        return false;
    }
    return true;
}

AssetView KbinFile::asset_at(uint32_t index) const noexcept {
    AssetView v;
    if (!header_ || index >= header_->num_assets) return v;
    const kbin_asset_desc_t& a = assets_[index];
    v.desc        = &a;
    v.name        = strings_ + a.name_offset;
    v.name_length = a.name_length;
    v.data        = base_ + a.data_offset;
    v.bytes       = a.data_bytes;
    return v;
}

std::optional<AssetView> KbinFile::find_asset(std::string_view name) const noexcept {
    if (!header_ || header_->num_assets == 0u) return std::nullopt;
    uint32_t lo = 0u;
    uint32_t hi = header_->num_assets;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const kbin_asset_desc_t& a = assets_[mid];
        const std::string_view cur(strings_ + a.name_offset, a.name_length);
        if (cur < name) {
            lo = mid + 1u;
        } else if (name < cur) {
            hi = mid;
        } else {
            return asset_at(mid);
        }
    }
    return std::nullopt;
}

std::optional<AssetView> KbinFile::find_asset_by_kind(kbin_asset_kind_t kind) const noexcept {
    if (!header_) return std::nullopt;
    for (uint32_t i = 0; i < header_->num_assets; ++i) {
        if (assets_[i].kind == static_cast<uint32_t>(kind)) {
            return asset_at(i);
        }
    }
    return std::nullopt;
}

TensorView KbinFile::tensor_at(uint32_t index) const noexcept {
    TensorView v;
    if (!header_ || index >= header_->num_tensors) return v;
    const kbin_tensor_desc_t& t = tensors_[index];
    v.desc        = &t;
    v.name        = strings_ + t.name_offset;
    v.name_length = t.name_length;
    v.data        = base_ + t.data_offset;
    v.data_bytes  = t.data_bytes;
    v.aux         = (t.aux_bytes > 0u) ? (base_ + t.aux_offset) : nullptr;
    v.aux_bytes   = t.aux_bytes;
    return v;
}

std::optional<TensorView> KbinFile::find_tensor(std::string_view name) const noexcept {
    if (!header_ || header_->num_tensors == 0u) return std::nullopt;
    uint32_t lo = 0u;
    uint32_t hi = header_->num_tensors;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const kbin_tensor_desc_t& t = tensors_[mid];
        const std::string_view cur(strings_ + t.name_offset, t.name_length);
        if (cur < name) {
            lo = mid + 1u;
        } else if (name < cur) {
            hi = mid;
        } else {
            return tensor_at(mid);
        }
    }
    return std::nullopt;
}

kirinki_status_t KbinFile::require_tensor(
    std::string_view name,
    TensorView&      out,
    std::string*     err
) const {
    auto found = find_tensor(name);
    if (!found.has_value()) {
        set_err(err, "missing required tensor: " + std::string(name));
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    out = *found;
    return KIRINKI_OK;
}

kirinki_status_t KbinFile::read_global_config(kbin_global_config_t& out, std::string* err) const {
    auto asset = find_asset("global.config");
    if (!asset) asset = find_asset_by_kind(KBIN_ASSET_GLOBAL_CONFIG);
    if (!asset) {
        set_err(err, "missing global.config asset");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    if (asset->bytes < sizeof(kbin_global_config_t)) {
        set_err(err, "global.config asset truncated");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    std::memcpy(&out, asset->data, sizeof(kbin_global_config_t));
    if (out.struct_size != sizeof(kbin_global_config_t)) {
        set_err(err, "global.config struct_size mismatch");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    return KIRINKI_OK;
}

kirinki_status_t KbinFile::read_110m_config(kbin_110m_config_t& out, std::string* err) const {
    auto asset = find_asset("asr.config");
    if (!asset) asset = find_asset_by_kind(KBIN_ASSET_110M_CONFIG);
    if (!asset) {
        set_err(err, "missing asr.config asset");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    if (asset->bytes < sizeof(kbin_110m_config_t)) {
        set_err(err, "asr.config asset truncated");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    std::memcpy(&out, asset->data, sizeof(kbin_110m_config_t));
    if (out.struct_size != sizeof(kbin_110m_config_t)) {
        set_err(err, "asr.config struct_size mismatch");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    return KIRINKI_OK;
}

kirinki_status_t KbinFile::read_edit_config(kbin_edit_config_t& out, std::string* err) const {
    auto asset = find_asset("edit.config");
    if (!asset) asset = find_asset_by_kind(KBIN_ASSET_EDIT_CONFIG);
    if (!asset) {
        set_err(err, "missing edit.config asset");
        return KIRINKI_ERR_MISSING_COMPONENT;
    }
    if (asset->bytes < sizeof(kbin_edit_config_t)) {
        set_err(err, "edit.config asset truncated");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    std::memcpy(&out, asset->data, sizeof(kbin_edit_config_t));
    if (out.struct_size != sizeof(kbin_edit_config_t)) {
        set_err(err, "edit.config struct_size mismatch");
        return KIRINKI_ERR_INVALID_FORMAT;
    }
    return KIRINKI_OK;
}

} // namespace kirinki
