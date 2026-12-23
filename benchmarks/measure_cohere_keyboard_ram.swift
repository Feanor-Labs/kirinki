import CoreML
import Darwin
import Foundation

// Extended from measure_coreml_ram.swift (read-only original untouched) to genuinely mmap
// embed_lut4.bin / embed_lut3.bin read-only (MAP_SHARED, PROT_READ) and perform the exact
// 1-row FP16 host dequantization lookup on every CohereDecoderStep prediction.

struct MemorySnapshot: Codable {
    let physFootprintMB: Double
    let neuralNoFootprintMB: Double
    let residentMB: Double
}

struct ComponentResult: Codable {
    let name: String
    let diskMB: Double
    let loadMs: Double
    let coldInferMs: Double?
    let warmInferMs: Double?
    let inferError: String?
}

struct EmbedMmapStats: Codable {
    let path: String
    let fileMB: Double
    let vocabSize: Int
    let hiddenDim: Int
    let nbits: Int
    let groupSize: Int
    let lookupCalls: Int
    let medianLookupUs: Double
    let sampleRowChecksum: Double
}

struct DecodeLoopStats: Codable {
    let steps: Int
    let medianStepMs: Double
    let p90StepMs: Double
    let totalLoopMs: Double
}

struct BenchmarkResult: Codable {
    let label: String
    let computeUnits: String
    let diskMB: Double
    let baseline: MemorySnapshot
    let afterLoad: MemorySnapshot
    let afterInfer: MemorySnapshot
    let afterDecodeLoop: MemorySnapshot?
    let peakPhysFootprintMB: Double
    let peakNeuralNoFootprintMB: Double
    let peakResidentMB: Double
    let totalLoadMs: Double
    let embedMmap: EmbedMmapStats?
    let decodeLoop: DecodeLoopStats?
    let components: [ComponentResult]
}

private let mb = 1024.0 * 1024.0

func currentMemory() -> MemorySnapshot {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride
    )
    let kr = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
        }
    }
    guard kr == KERN_SUCCESS else {
        return MemorySnapshot(physFootprintMB: -1, neuralNoFootprintMB: -1, residentMB: -1)
    }
    let phys = Double(info.phys_footprint) / mb
    let neural = Double(info.ledger_tag_neural_nofootprint + info.ledger_tag_neural_nofootprint_compressed) / mb
    let res = Double(info.resident_size) / mb
    return MemorySnapshot(
        physFootprintMB: (phys * 100).rounded() / 100,
        neuralNoFootprintMB: (neural * 100).rounded() / 100,
        residentMB: (res * 100).rounded() / 100
    )
}

final class PeakSampler {
    private let lock = NSLock()
    private var timer: DispatchSourceTimer?
    private var peakPhys: Double = 0
    private var peakNeural: Double = 0
    private var peakRes: Double = 0

    func start() {
        record(currentMemory())
        let t = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInteractive))
        t.schedule(deadline: .now(), repeating: .milliseconds(10), leeway: .milliseconds(2))
        t.setEventHandler { [weak self] in
            self?.record(currentMemory())
        }
        t.resume()
        lock.lock()
        timer = t
        lock.unlock()
    }

    func record(_ snap: MemorySnapshot) {
        lock.lock()
        peakPhys = max(peakPhys, snap.physFootprintMB)
        peakNeural = max(peakNeural, snap.neuralNoFootprintMB)
        peakRes = max(peakRes, snap.residentMB)
        lock.unlock()
    }

    func stop() -> (Double, Double, Double) {
        record(currentMemory())
        lock.lock()
        timer?.cancel()
        timer = nil
        let out = (peakPhys, peakNeural, peakRes)
        lock.unlock()
        return out
    }
}

final class MmapPalettizedEmbedding {
    let path: String
    let fileSize: Int
    let vocabSize: Int
    let hiddenDim: Int
    let nbits: Int
    let groupSize: Int
    let numGroups: Int
    private let fd: Int32
    private let basePtr: UnsafeRawPointer
    private let lutPtr: UnsafePointer<UInt16>
    private let indicesPtr: UnsafePointer<UInt8>
    private let kEntries: Int
    private let rowStrideBytes: Int
    var lookupUsSamples: [Double] = []
    var lastChecksum: Double = 0

    init(path: String) throws {
        self.path = path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "EmbedMmap", code: 1, userInfo: [NSLocalizedDescriptionKey: "open failed: \(path)"])
        }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size >= 32 else {
            close(fd)
            throw NSError(domain: "EmbedMmap", code: 2, userInfo: [NSLocalizedDescriptionKey: "fstat failed: \(path)"])
        }
        let sz = Int(st.st_size)
        let mapped = mmap(nil, sz, PROT_READ, MAP_SHARED, fd, 0)
        guard mapped != MAP_FAILED, let ptr = mapped else {
            close(fd)
            throw NSError(domain: "EmbedMmap", code: 3, userInfo: [NSLocalizedDescriptionKey: "mmap failed: \(path)"])
        }
        self.fd = fd
        self.fileSize = sz
        self.basePtr = UnsafeRawPointer(ptr)

        let hdr = basePtr.bindMemory(to: UInt32.self, capacity: 8)
        let magic = hdr[0]
        let version = hdr[1]
        guard magic == 0x4442454B, version == 1 else {
            munmap(ptr, sz)
            close(fd)
            throw NSError(domain: "EmbedMmap", code: 4, userInfo: [NSLocalizedDescriptionKey: "bad KEBD header in \(path)"])
        }
        self.vocabSize = Int(hdr[2])
        self.hiddenDim = Int(hdr[3])
        self.nbits = Int(hdr[4])
        self.groupSize = Int(hdr[5])
        self.numGroups = Int(hdr[6])
        let lutOffset = Int(hdr[7])
        guard nbits == 4 || nbits == 3 else {
            munmap(ptr, sz)
            close(fd)
            throw NSError(domain: "EmbedMmap", code: 5, userInfo: [NSLocalizedDescriptionKey: "unsupported nbits=\(nbits)"])
        }
        self.kEntries = 1 << nbits
        let lutBytes = numGroups * kEntries * 2
        self.rowStrideBytes = (nbits == 4) ? (hiddenDim / 2) : (hiddenDim * 3 / 8)
        let expectedSize = lutOffset + lutBytes + vocabSize * rowStrideBytes
        guard sz >= expectedSize else {
            munmap(ptr, sz)
            close(fd)
            throw NSError(domain: "EmbedMmap", code: 6, userInfo: [NSLocalizedDescriptionKey: "truncated file \(sz) < \(expectedSize)"])
        }
        self.lutPtr = basePtr.advanced(by: lutOffset).bindMemory(to: UInt16.self, capacity: numGroups * kEntries)
        self.indicesPtr = basePtr.advanced(by: lutOffset + lutBytes).bindMemory(to: UInt8.self, capacity: vocabSize * rowStrideBytes)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: basePtr), fileSize)
        close(fd)
    }

    /// Dequantize 1 vocab row directly into an FP16 MLMultiArray's raw UInt16 buffer.
    func dequantizeRow(tokenId: Int, into arr: MLMultiArray) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let tok = ((tokenId % vocabSize) + vocabSize) % vocabSize
        let group = tok / groupSize
        let lutBase = lutPtr.advanced(by: group * kEntries)
        let rowBase = indicesPtr.advanced(by: tok * rowStrideBytes)
        let dst = arr.dataPointer.bindMemory(to: UInt16.self, capacity: hiddenDim)

        if nbits == 4 {
            let nBytes = hiddenDim / 2
            for j in 0..<nBytes {
                let b = Int(rowBase[j])
                dst[j &* 2] = lutBase[b & 0x0F]
                dst[j &* 2 &+ 1] = lutBase[b >> 4]
            }
        } else {
            // 3-bit packed: 8 indices per 3 bytes (little-endian 24-bit word)
            let nBlocks = hiddenDim / 8
            for blk in 0..<nBlocks {
                let off = blk &* 3
                let w = Int(rowBase[off]) | (Int(rowBase[off &+ 1]) << 8) | (Int(rowBase[off &+ 2]) << 16)
                let dOff = blk &* 8
                dst[dOff] = lutBase[w & 7]
                dst[dOff &+ 1] = lutBase[(w >> 3) & 7]
                dst[dOff &+ 2] = lutBase[(w >> 6) & 7]
                dst[dOff &+ 3] = lutBase[(w >> 9) & 7]
                dst[dOff &+ 4] = lutBase[(w >> 12) & 7]
                dst[dOff &+ 5] = lutBase[(w >> 15) & 7]
                dst[dOff &+ 6] = lutBase[(w >> 18) & 7]
                dst[dOff &+ 7] = lutBase[(w >> 21) & 7]
            }
        }
        let dtUs = (CFAbsoluteTimeGetCurrent() - t0) * 1_000_000.0
        lookupUsSamples.append(dtUs)

        // Compute lightweight FP16 checksum on first 16 elements to prove real values were read
        var acc: Double = 0
        for i in 0..<min(16, hiddenDim) {
            acc += Double(Float16(bitPattern: dst[i]))
        }
        lastChecksum = (acc * 10000).rounded() / 10000
    }

    func stats() -> EmbedMmapStats {
        let sorted = lookupUsSamples.sorted()
        let med = sorted.isEmpty ? 0.0 : sorted[sorted.count / 2]
        return EmbedMmapStats(
            path: path,
            fileMB: ((Double(fileSize) / mb) * 100).rounded() / 100,
            vocabSize: vocabSize,
            hiddenDim: hiddenDim,
            nbits: nbits,
            groupSize: groupSize,
            lookupCalls: lookupUsSamples.count,
            medianLookupUs: (med * 100).rounded() / 100,
            sampleRowChecksum: lastChecksum
        )
    }
}

func directorySizeBytes(at url: URL) -> Int64 {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
    if !isDir.boolValue {
        return Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
    }
    guard let enumerator = fm.enumerator(
        at: url,
        includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
        options: []
    ) else { return 0 }
    var total: Int64 = 0
    for case let fileURL as URL in enumerator {
        if let vals = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
           vals.isRegularFile == true,
           let sz = vals.fileSize {
            total += Int64(sz)
        }
    }
    return total
}

func resolveShape(for desc: MLFeatureDescription, name: String) -> [NSNumber] {
    guard let c = desc.multiArrayConstraint else { return [1] }
    let sc = c.shapeConstraint
    if sc.type == .enumerated, let first = sc.enumeratedShapes.first {
        return first
    }
    var dims: [Int] = c.shape.map { $0.intValue }
    if sc.type == .range {
        let ranges = sc.sizeRangeForDimension
        if dims.count != ranges.count {
            dims = Array(repeating: -1, count: ranges.count)
        }
        for i in 0..<ranges.count {
            let r = ranges[i].rangeValue
            let lo = r.location
            let hi = (r.length == Int.max || r.length > 10_000_000) ? Int.max : (r.location + r.length - 1)
            dims[i] = min(max(dims[i] > 0 ? dims[i] : max(1, lo), max(1, lo)), hi)
        }
    } else {
        for i in 0..<dims.count where dims[i] <= 0 {
            dims[i] = 1
        }
    }
    return dims.map { NSNumber(value: $0) }
}

func makeFeatureDict(for model: MLModel, embed: MmapPalettizedEmbedding?, tokenId: Int, position: Int) throws -> [String: MLFeatureValue] {
    var dict: [String: MLFeatureValue] = [:]
    let inputs = model.modelDescription.inputDescriptionsByName
    for (name, desc) in inputs {
        if desc.type == .multiArray, let c = desc.multiArrayConstraint {
            let shape = resolveShape(for: desc, name: name)
            let arr = try MLMultiArray(shape: shape, dataType: c.dataType)
            let count = arr.count
            let lowerName = name.lowercased()
            if lowerName == "token_embedding", let embed = embed, c.dataType == .float16 {
                embed.dequantizeRow(tokenId: tokenId, into: arr)
            } else {
                switch c.dataType {
                case .int32:
                    let ptr = arr.dataPointer.bindMemory(to: Int32.self, capacity: count)
                    let fillVal: Int32
                    if lowerName == "position" {
                        fillVal = Int32(position)
                    } else if lowerName == "token" {
                        fillVal = Int32(tokenId)
                    } else {
                        fillVal = 1
                    }
                    for i in 0..<count { ptr[i] = fillVal }
                case .float32:
                    let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                    if lowerName.contains("mask") {
                        for i in 0..<count { ptr[i] = 1.0 }
                    } else {
                        for i in 0..<count { ptr[i] = Float(i % 97) * 0.001 }
                    }
                case .float16:
                    let ptr = arr.dataPointer.bindMemory(to: UInt16.self, capacity: count)
                    for i in 0..<count {
                        ptr[i] = (i % 7 == 0) ? 0x2E66 : 0x0000
                    }
                case .double:
                    let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: count)
                    for i in 0..<count { ptr[i] = Double(i % 97) * 0.001 }
                default:
                    break
                }
            }
            dict[name] = MLFeatureValue(multiArray: arr)
        }
    }
    return dict
}

// Parse CLI arguments
var label = "model"
var computeUnitsStr = "ane"
var embedBinPath: String? = nil
var decodeSteps = 67
var modelPaths: [String] = []

var idx = 1
let args = CommandLine.arguments
while idx < args.count {
    switch args[idx] {
    case "--label":
        idx += 1
        if idx < args.count { label = args[idx] }
    case "--compute-units":
        idx += 1
        if idx < args.count { computeUnitsStr = args[idx] }
    case "--embed-bin":
        idx += 1
        if idx < args.count { embedBinPath = args[idx] }
    case "--decode-steps":
        idx += 1
        if idx < args.count, let v = Int(args[idx]) { decodeSteps = v }
    case "--models":
        idx += 1
        while idx < args.count && !args[idx].hasPrefix("--") {
            modelPaths.append(args[idx])
            idx += 1
        }
        idx -= 1
    default:
        break
    }
    idx += 1
}

guard !modelPaths.isEmpty else {
    fputs("Usage: measure_cohere_keyboard_ram --label <name> --compute-units <ane|cpu> [--embed-bin <embed_lut4.bin>] [--decode-steps 67] --models <m1.mlmodelc> ...\n", stderr)
    exit(2)
}

let config = MLModelConfiguration()
switch computeUnitsStr.lowercased() {
case "ane", "cpuandneuralengine":
    config.computeUnits = .cpuAndNeuralEngine
case "cpu", "cpuonly":
    config.computeUnits = .cpuOnly
case "all":
    config.computeUnits = .all
default:
    fputs("Unknown compute-units: \(computeUnitsStr)\n", stderr)
    exit(2)
}

let baseline = currentMemory()
let sampler = PeakSampler()
sampler.start()

var embedMmap: MmapPalettizedEmbedding? = nil
var totalDiskBytes: Int64 = 0
let totalLoadStart = CFAbsoluteTimeGetCurrent()

if let ep = embedBinPath {
    do {
        embedMmap = try MmapPalettizedEmbedding(path: ep)
        totalDiskBytes += Int64(embedMmap!.fileSize)
    } catch {
        fputs("Failed to mmap \(ep): \(error)\n", stderr)
        exit(1)
    }
}

var loadedModels: [(name: String, diskMB: Double, loadMs: Double, model: MLModel)] = []
for path in modelPaths {
    let url = URL(fileURLWithPath: path)
    let bytes = directorySizeBytes(at: url)
    totalDiskBytes += bytes
    let t0 = CFAbsoluteTimeGetCurrent()
    do {
        let model = try MLModel(contentsOf: url, configuration: config)
        let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        loadedModels.append((
            name: url.lastPathComponent,
            diskMB: ((Double(bytes) / mb) * 100).rounded() / 100,
            loadMs: (dt * 10).rounded() / 10,
            model: model
        ))
    } catch {
        fputs("Failed to load \(path): \(error)\n", stderr)
        exit(1)
    }
}

let totalLoadMs = ((CFAbsoluteTimeGetCurrent() - totalLoadStart) * 1000.0 * 10).rounded() / 10
let afterLoad = currentMemory()

var componentResults: [ComponentResult] = []
var decoderModel: MLModel? = nil
for item in loadedModels {
    if item.name.lowercased().contains("decoder") {
        decoderModel = item.model
    }
    var coldMs: Double? = nil
    var warmMs: Double? = nil
    var errMsg: String? = nil
    do {
        let dict = try makeFeatureDict(for: item.model, embed: embedMmap, tokenId: 13764, position: 0)
        let provider = try MLDictionaryFeatureProvider(dictionary: dict)
        let t0 = CFAbsoluteTimeGetCurrent()
        _ = try item.model.prediction(from: provider)
        coldMs = (((CFAbsoluteTimeGetCurrent() - t0) * 1000.0) * 100).rounded() / 100

        var warmTimes: [Double] = []
        let warmToks = [62, 1024]
        for (wi, tok) in warmToks.enumerated() {
            if let emb = embedMmap, let embArr = dict["token_embedding"]?.multiArrayValue {
                emb.dequantizeRow(tokenId: tok, into: embArr)
            }
            if let posArr = dict["position"]?.multiArrayValue {
                posArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(wi + 1)
            }
            let tw = CFAbsoluteTimeGetCurrent()
            _ = try item.model.prediction(from: provider)
            warmTimes.append((CFAbsoluteTimeGetCurrent() - tw) * 1000.0)
        }
        warmMs = ((warmTimes.reduce(0, +) / Double(warmTimes.count)) * 100).rounded() / 100
    } catch {
        errMsg = error.localizedDescription
    }
    componentResults.append(ComponentResult(
        name: item.name,
        diskMB: item.diskMB,
        loadMs: item.loadMs,
        coldInferMs: coldMs,
        warmInferMs: warmMs,
        inferError: errMsg
    ))
}

let afterInfer = currentMemory()

// Realistic multi-step decode loop touching spread-out token IDs across the 16,384 vocab
// so host mmap pages are genuinely faulted in and KV cache positions advance realistically.
var decodeLoopStats: DecodeLoopStats? = nil
var afterDecodeLoop: MemorySnapshot? = nil
if let dec = decoderModel, decodeSteps > 0 {
    do {
        let dict = try makeFeatureDict(for: dec, embed: embedMmap, tokenId: 13764, position: 0)
        let provider = try MLDictionaryFeatureProvider(dictionary: dict)
        let embArr = dict["token_embedding"]?.multiArrayValue
        let posArr = dict["position"]?.multiArrayValue
        let tokArr = dict["token"]?.multiArrayValue
        var stepTimes: [Double] = []
        stepTimes.reserveCapacity(decodeSteps)
        let tLoop0 = CFAbsoluteTimeGetCurrent()
        for step in 0..<decodeSteps {
            // Spread token IDs across all 1024 vocab groups (stride 241 is coprime to 16384)
            let tokId = (13764 + step * 241) % 16384
            let ts = CFAbsoluteTimeGetCurrent()
            if let emb = embedMmap, let embArr = embArr {
                emb.dequantizeRow(tokenId: tokId, into: embArr)
            } else if let tokArr = tokArr {
                tokArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(tokId)
            }
            if let posArr = posArr {
                posArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(step)
            }
            _ = try dec.prediction(from: provider)
            stepTimes.append((CFAbsoluteTimeGetCurrent() - ts) * 1000.0)
        }
        let totalLoopMs = (CFAbsoluteTimeGetCurrent() - tLoop0) * 1000.0
        let sorted = stepTimes.sorted()
        let med = sorted[sorted.count / 2]
        let p90 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.9))]
        decodeLoopStats = DecodeLoopStats(
            steps: decodeSteps,
            medianStepMs: (med * 1000).rounded() / 1000,
            p90StepMs: (p90 * 1000).rounded() / 1000,
            totalLoopMs: (totalLoopMs * 100).rounded() / 100
        )
        afterDecodeLoop = currentMemory()
    } catch {
        fputs("Decode loop error: \(error)\n", stderr)
    }
}

let (peakPhys, peakNeural, peakRes) = sampler.stop()

withExtendedLifetime((loadedModels, embedMmap)) {}

let result = BenchmarkResult(
    label: label,
    computeUnits: computeUnitsStr,
    diskMB: ((Double(totalDiskBytes) / mb) * 100).rounded() / 100,
    baseline: baseline,
    afterLoad: afterLoad,
    afterInfer: afterInfer,
    afterDecodeLoop: afterDecodeLoop,
    peakPhysFootprintMB: peakPhys,
    peakNeuralNoFootprintMB: peakNeural,
    peakResidentMB: peakRes,
    totalLoadMs: totalLoadMs,
    embedMmap: embedMmap?.stats(),
    decodeLoop: decodeLoopStats,
    components: componentResults
)

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
if let data = try? encoder.encode(result), let str = String(data: data, encoding: .utf8) {
    print(str)
}
