import CoreML
import Darwin
import Foundation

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

struct BenchmarkResult: Codable {
    let label: String
    let computeUnits: String
    let diskMB: Double
    let baseline: MemorySnapshot
    let afterLoad: MemorySnapshot
    let afterInfer: MemorySnapshot
    let peakPhysFootprintMB: Double
    let peakNeuralNoFootprintMB: Double
    let peakResidentMB: Double
    let totalLoadMs: Double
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

func directorySizeBytes(at url: URL) -> Int64 {
    let fm = FileManager.default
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
            if dims[i] <= 0 {
                let lowerName = name.lowercased()
                let desired: Int
                if i == 0 {
                    desired = 1
                } else if lowerName.contains("audio") || lowerName.contains("signal") || lowerName.contains("pcm") {
                    desired = 240_000
                } else if lowerName.contains("mel") || lowerName.contains("logmel") {
                    desired = (i == dims.count - 1) ? 1500 : 80
                } else if lowerName.contains("encoder") {
                    desired = (i == dims.count - 1) ? 188 : 512
                } else if lowerName.contains("input_ids") || lowerName.contains("attention_mask") || lowerName.contains("token") {
                    desired = 192
                } else {
                    desired = max(1, lo)
                }
                dims[i] = min(max(desired, max(1, lo)), hi)
            } else {
                dims[i] = min(max(dims[i], max(1, lo)), hi)
            }
        }
    } else {
        for i in 0..<dims.count where dims[i] <= 0 {
            dims[i] = 1
        }
    }
    return dims.map { NSNumber(value: $0) }
}

func makeFeatureProvider(for model: MLModel) throws -> MLFeatureProvider {
    var dict: [String: MLFeatureValue] = [:]
    let inputs = model.modelDescription.inputDescriptionsByName
    for (name, desc) in inputs {
        if desc.type == .multiArray, let c = desc.multiArrayConstraint {
            let shape = resolveShape(for: desc, name: name)
            let arr = try MLMultiArray(shape: shape, dataType: c.dataType)
            let count = arr.count
            let lowerName = name.lowercased()
            switch c.dataType {
            case .int32:
                let ptr = arr.dataPointer.bindMemory(to: Int32.self, capacity: count)
                let fillVal: Int32
                if lowerName.contains("length") {
                    if lowerName.contains("audio") || lowerName.contains("signal") {
                        fillVal = 240_000
                    } else if lowerName.contains("target") {
                        fillVal = 1
                    } else if lowerName.contains("encoder") {
                        fillVal = 188
                    } else {
                        fillVal = 1
                    }
                } else if lowerName.contains("attention_mask") {
                    fillVal = 1
                } else if lowerName.contains("input_ids") {
                    fillVal = 101
                } else {
                    fillVal = 0
                }
                for i in 0..<count {
                    ptr[i] = fillVal
                }
            case .float32:
                let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: count)
                for i in 0..<count {
                    ptr[i] = Float(i % 97) * 0.001
                }
            case .float16:
                let ptr = arr.dataPointer.bindMemory(to: UInt16.self, capacity: count)
                // 0x3800 = 0.5 in IEEE 754 float16, 0x0000 = 0.0
                for i in 0..<count {
                    ptr[i] = (i % 7 == 0) ? 0x2E66 : 0x0000 // ~0.1
                }
            case .double:
                let ptr = arr.dataPointer.bindMemory(to: Double.self, capacity: count)
                for i in 0..<count {
                    ptr[i] = Double(i % 97) * 0.001
                }
            default:
                break
            }
            dict[name] = MLFeatureValue(multiArray: arr)
        }
    }
    return try MLDictionaryFeatureProvider(dictionary: dict)
}

// Parse CLI arguments
var label = "model"
var computeUnitsStr = "ane"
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
    fputs("Usage: measure_coreml_ram --label <name> --compute-units <ane|cpu> --models <m1.mlmodelc> ...\n", stderr)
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

var loadedModels: [(name: String, diskMB: Double, loadMs: Double, model: MLModel)] = []
var totalDiskBytes: Int64 = 0
let totalLoadStart = CFAbsoluteTimeGetCurrent()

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
for item in loadedModels {
    var coldMs: Double? = nil
    var warmMs: Double? = nil
    var errMsg: String? = nil
    do {
        let provider = try makeFeatureProvider(for: item.model)
        let useState = !item.model.modelDescription.stateDescriptionsByName.isEmpty
        if #available(macOS 15.0, *), useState {
            let state = item.model.makeState()
            let t0 = CFAbsoluteTimeGetCurrent()
            _ = try item.model.prediction(from: provider, using: state)
            coldMs = (((CFAbsoluteTimeGetCurrent() - t0) * 1000.0) * 100).rounded() / 100
            var warmTimes: [Double] = []
            for _ in 0..<2 {
                let s = item.model.makeState()
                let tw = CFAbsoluteTimeGetCurrent()
                _ = try item.model.prediction(from: provider, using: s)
                warmTimes.append((CFAbsoluteTimeGetCurrent() - tw) * 1000.0)
            }
            warmMs = ((warmTimes.reduce(0, +) / Double(warmTimes.count)) * 100).rounded() / 100
        } else {
            let t0 = CFAbsoluteTimeGetCurrent()
            _ = try item.model.prediction(from: provider)
            coldMs = (((CFAbsoluteTimeGetCurrent() - t0) * 1000.0) * 100).rounded() / 100
            var warmTimes: [Double] = []
            for _ in 0..<2 {
                let tw = CFAbsoluteTimeGetCurrent()
                _ = try item.model.prediction(from: provider)
                warmTimes.append((CFAbsoluteTimeGetCurrent() - tw) * 1000.0)
            }
            warmMs = ((warmTimes.reduce(0, +) / Double(warmTimes.count)) * 100).rounded() / 100
        }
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
let (peakPhys, peakNeural, peakRes) = sampler.stop()

// Keep loadedModels alive until after measurement
withExtendedLifetime(loadedModels) {}

let result = BenchmarkResult(
    label: label,
    computeUnits: computeUnitsStr,
    diskMB: ((Double(totalDiskBytes) / mb) * 100).rounded() / 100,
    baseline: baseline,
    afterLoad: afterLoad,
    afterInfer: afterInfer,
    peakPhysFootprintMB: peakPhys,
    peakNeuralNoFootprintMB: peakNeural,
    peakResidentMB: peakRes,
    totalLoadMs: totalLoadMs,
    components: componentResults
)

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
if let data = try? encoder.encode(result), let str = String(data: data, encoding: .utf8) {
    print(str)
}
