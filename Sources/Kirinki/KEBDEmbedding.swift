import CoreML
import CryptoKit
import Darwin
import Foundation

public struct KEBDEmbedRecipeRange: Codable, Sendable {
    public let part: String
    public let offset: Int
    public let length: Int
}

public struct KEBDEmbedRecipe: Codable, Sendable {
    public let decoder_path: String
    public let decoder_sha256: String
    public let header_hex: String
    public let ranges: [KEBDEmbedRecipeRange]
    public let embedding_sha256: String
}

public struct KEBDRebuildResult: Codable, Sendable {
    public let rebuiltFresh: Bool
    public let rebuildMs: Double
    public let embeddingBytes: Int
    public let embeddingSHA256: String
}

public enum KEBDError: Error, LocalizedError {
    case invalidHeaderHex
    case shortRead(String)
    case checksumMismatch(decoderMatched: Bool, embeddingMatched: Bool)
    case openFailed(String)
    case statFailed(String)
    case mmapFailed(String)
    case badHeader
    case unsupportedBitWidth(Int)

    public var errorDescription: String? {
        switch self {
        case .invalidHeaderHex: return "Invalid header_hex in embed_lut3_recipe.json"
        case .shortRead(let part): return "Unexpected EOF while slicing \(part)"
        case .checksumMismatch(let d, let e):
            return "KEBD SHA-256 verification failed (decoderMatched=\(d), embeddingMatched=\(e))"
        case .openFailed(let p): return "Failed to open KEBD file: \(p)"
        case .statFailed(let p): return "Failed to stat KEBD file: \(p)"
        case .mmapFailed(let p): return "Failed to mmap KEBD file: \(p)"
        case .badHeader: return "Invalid KEBD v1 magic or version header"
        case .unsupportedBitWidth(let b): return "Unsupported KEBD bit-width: \(b)"
        }
    }
}

/// Reconstructs Kirinki-Global's tied `embed_lut3.bin` directly from `CohereDecoderStep.mlmodelc/weights/weight.bin`.
///
/// Deduplicating the tied token-embedding and LM-head planes saves 6.17 MB compressed on download
/// and enables clean read-only `MAP_SHARED` `mmap` lookup with 0 dirty Jetsam bytes.
public enum KEBDEmbeddingBuilder {
    public static func hexToData(_ hex: String) -> Data? {
        let chars = Array(hex)
        guard chars.count % 2 == 0 else { return nil }
        var out = Data(capacity: chars.count / 2)
        var i = 0
        while i < chars.count {
            guard let byte = UInt8(String(chars[i...(i + 1)]), radix: 16) else { return nil }
            out.append(byte)
            i += 2
        }
        return out
    }

    public static func sha256Hex(fileURL: URL) throws -> String {
        let fh = try FileHandle(forReadingFrom: fileURL)
        defer { try? fh.close() }
        var hasher = SHA256()
        while true {
            let chunk = try fh.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    @discardableResult
    public static func ensureReconstructed(
        bundleURL: URL,
        destinationURL: URL? = nil,
        forceRebuild: Bool = false
    ) throws -> KEBDRebuildResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        let dstURL = destinationURL ?? bundleURL.appendingPathComponent("embed_lut3.bin")
        let recipeURL = bundleURL.appendingPathComponent("embed_lut3_recipe.json")
        let recipe = try JSONDecoder().decode(KEBDEmbedRecipe.self, from: Data(contentsOf: recipeURL))

        let fm = FileManager.default
        if !forceRebuild && fm.fileExists(atPath: dstURL.path) {
            let existingSha = try sha256Hex(fileURL: dstURL)
            let sz = (try? dstURL.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            if existingSha == recipe.embedding_sha256 {
                return KEBDRebuildResult(
                    rebuiltFresh: false,
                    rebuildMs: ((CFAbsoluteTimeGetCurrent() - t0) * 1000.0 * 100.0).rounded() / 100.0,
                    embeddingBytes: sz,
                    embeddingSHA256: existingSha
                )
            }
        }

        let weightURL = bundleURL.appendingPathComponent(recipe.decoder_path)
        let decSha = try sha256Hex(fileURL: weightURL)
        let decMatched = (decSha == recipe.decoder_sha256)
        guard let headerData = hexToData(recipe.header_hex) else {
            throw KEBDError.invalidHeaderHex
        }

        try fm.createDirectory(at: dstURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmpURL = dstURL.appendingPathExtension("tmp")
        try? fm.removeItem(at: tmpURL)
        fm.createFile(atPath: tmpURL.path, contents: nil)

        let outFH = try FileHandle(forWritingTo: tmpURL)
        let inFH = try FileHandle(forReadingFrom: weightURL)
        var hasher = SHA256()
        var totalBytes = 0

        do {
            try outFH.write(contentsOf: headerData)
            hasher.update(data: headerData)
            totalBytes += headerData.count

            for range in recipe.ranges {
                try inFH.seek(toOffset: UInt64(range.offset))
                var remaining = range.length
                while remaining > 0 {
                    let count = min(remaining, 1024 * 1024)
                    let buf = try inFH.read(upToCount: count) ?? Data()
                    guard buf.count == count else {
                        throw KEBDError.shortRead(range.part)
                    }
                    try outFH.write(contentsOf: buf)
                    hasher.update(data: buf)
                    totalBytes += buf.count
                    remaining -= count
                }
            }
            try outFH.close()
            try inFH.close()
        } catch {
            try? outFH.close()
            try? inFH.close()
            try? fm.removeItem(at: tmpURL)
            throw error
        }

        let embSha = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        let embMatched = (embSha == recipe.embedding_sha256)
        guard decMatched && embMatched else {
            try? fm.removeItem(at: tmpURL)
            throw KEBDError.checksumMismatch(decoderMatched: decMatched, embeddingMatched: embMatched)
        }
        try? fm.removeItem(at: dstURL)
        try fm.moveItem(at: tmpURL, to: dstURL)

        return KEBDRebuildResult(
            rebuiltFresh: true,
            rebuildMs: ((CFAbsoluteTimeGetCurrent() - t0) * 1000.0 * 100.0).rounded() / 100.0,
            embeddingBytes: totalBytes,
            embeddingSHA256: embSha
        )
    }
}

/// Read-only `MAP_SHARED` `mmap` lookup table for KEBD v1 3-bit / 4-bit `pgc16` palettized embeddings.
///
/// Because clean read-only file-backed pages are evictable by Darwin VM, `embed_lut3.bin`
/// contributes 0 dirty bytes to the process's Jetsam `phys_footprint`.
public final class MmapPalettizedEmbedding {
    public let path: String
    public let fileSize: Int
    public let vocabSize: Int
    public let hiddenDim: Int
    public let nbits: Int
    public let groupSize: Int
    public let numGroups: Int

    private let fd: Int32
    private let basePtr: UnsafeRawPointer
    private let lutPtr: UnsafePointer<UInt16>
    private let indicesPtr: UnsafePointer<UInt8>
    private let kEntries: Int
    private let rowStrideBytes: Int

    public init(path: String) throws {
        self.path = path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw KEBDError.openFailed(path)
        }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size >= 32 else {
            close(fd)
            throw KEBDError.statFailed(path)
        }
        let sz = Int(st.st_size)
        let mapped = mmap(nil, sz, PROT_READ, MAP_SHARED, fd, 0)
        guard mapped != MAP_FAILED, let ptr = mapped else {
            close(fd)
            throw KEBDError.mmapFailed(path)
        }
        self.fd = fd
        self.fileSize = sz
        self.basePtr = UnsafeRawPointer(ptr)

        let hdr = basePtr.bindMemory(to: UInt32.self, capacity: 8)
        guard hdr[0] == 0x4442454B, hdr[1] == 1 else {
            munmap(ptr, sz)
            close(fd)
            throw KEBDError.badHeader
        }
        self.vocabSize = Int(hdr[2])
        self.hiddenDim = Int(hdr[3])
        self.nbits = Int(hdr[4])
        self.groupSize = Int(hdr[5])
        self.numGroups = Int(hdr[6])
        let lutOffset = Int(hdr[7])
        guard nbits == 3 || nbits == 4 else {
            munmap(ptr, sz)
            close(fd)
            throw KEBDError.unsupportedBitWidth(nbits)
        }
        self.kEntries = 1 << nbits
        let lutBytes = numGroups * kEntries * 2
        self.rowStrideBytes = (nbits == 4) ? (hiddenDim / 2) : (hiddenDim * 3 / 8)
        self.lutPtr = basePtr.advanced(by: lutOffset).bindMemory(to: UInt16.self, capacity: numGroups * kEntries)
        self.indicesPtr = basePtr.advanced(by: lutOffset + lutBytes).bindMemory(to: UInt8.self, capacity: vocabSize * rowStrideBytes)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: basePtr), fileSize)
        close(fd)
    }

    /// Dequantizes a single vocabulary row as raw IEEE-754 float16 bit patterns into `dst`.
    public func dequantizeRow(tokenId: Int, into dst: UnsafeMutablePointer<UInt16>) {
        let tok = ((tokenId % vocabSize) + vocabSize) % vocabSize
        let group = tok / groupSize
        let lutBase = lutPtr.advanced(by: group * kEntries)
        let rowBase = indicesPtr.advanced(by: tok * rowStrideBytes)

        if nbits == 4 {
            let nBytes = hiddenDim / 2
            for j in 0..<nBytes {
                let b = Int(rowBase[j])
                dst[j &* 2] = lutBase[b & 0x0F]
                dst[j &* 2 &+ 1] = lutBase[b >> 4]
            }
        } else {
            let nBlocks = hiddenDim / 8
            for blk in 0..<nBlocks {
                let off = blk &* 3
                let w = Int(rowBase[off]) | (Int(rowBase[off &+ 1]) << 8) | (Int(rowBase[off &+ 2]) << 16)
                let dOff = blk &* 8
                dst[dOff]      = lutBase[w & 7]
                dst[dOff &+ 1] = lutBase[(w >> 3) & 7]
                dst[dOff &+ 2] = lutBase[(w >> 6) & 7]
                dst[dOff &+ 3] = lutBase[(w >> 9) & 7]
                dst[dOff &+ 4] = lutBase[(w >> 12) & 7]
                dst[dOff &+ 5] = lutBase[(w >> 15) & 7]
                dst[dOff &+ 6] = lutBase[(w >> 18) & 7]
                dst[dOff &+ 7] = lutBase[(w >> 21) & 7]
            }
        }
    }

    /// Dequantizes a single vocabulary row directly into a `[1, hiddenDim]` `.float16` `MLMultiArray`.
    public func dequantizeRow(tokenId: Int, into array: MLMultiArray) {
        let dst = array.dataPointer.bindMemory(to: UInt16.self, capacity: hiddenDim)
        dequantizeRow(tokenId: tokenId, into: dst)
    }

    /// Returns a dequantized row as `[UInt16]` IEEE-754 float16 bit patterns.
    public func dequantizeRowUInt16(tokenId: Int) -> [UInt16] {
        var out = [UInt16](repeating: 0, count: hiddenDim)
        out.withUnsafeMutableBufferPointer { buf in
            dequantizeRow(tokenId: tokenId, into: buf.baseAddress!)
        }
        return out
    }
}
