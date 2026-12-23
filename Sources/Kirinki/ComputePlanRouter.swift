import CoreML
import Foundation

/// Per-model operator placement summary returned by `MLComputePlan`.
public struct ComputePlanStats: Codable, Sendable {
    public let totalOps: Int
    public let anePreferredOps: Int
    public let cpuPreferredOps: Int
    public let gpuPreferredOps: Int
    public let aneOpPercentage: Double
    public let aneCoreCount: Int?

    public init(
        totalOps: Int,
        anePreferredOps: Int,
        cpuPreferredOps: Int,
        gpuPreferredOps: Int,
        aneOpPercentage: Double,
        aneCoreCount: Int?
    ) {
        self.totalOps = totalOps
        self.anePreferredOps = anePreferredOps
        self.cpuPreferredOps = cpuPreferredOps
        self.gpuPreferredOps = gpuPreferredOps
        self.aneOpPercentage = aneOpPercentage
        self.aneCoreCount = aneCoreCount
    }
}

/// Inspects Core ML `MLComputePlan` before model load to avoid the A13 0%-ANE memory trap.
///
/// On legacy Apple Silicon (such as A13 Bionic / iPhone 11 Pro), grouped-channel palettized
/// LUT graphs have 0% ANE operator coverage. Requesting `.cpuAndNeuralEngine` allocates
/// ~1.18 GiB of staging buffers while running 2.7x slower than `.cpuOnly` (~77 MiB).
public enum ComputePlanRouter {
    @available(iOS 17.4, macOS 14.4, *)
    public static func inspect(
        bundleURL: URL,
        modelNames: [String] = ["CohereEncoder1", "CohereEncoder2", "CohereDecoderStep"],
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) async -> [String: ComputePlanStats] {
        var results: [String: ComputePlanStats] = [:]
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits

        for name in modelNames {
            let modelURL = bundleURL.appendingPathComponent("\(name).mlmodelc")
            guard let plan = try? await MLComputePlan.load(contentsOf: modelURL, configuration: cfg) else {
                continue
            }
            guard case .program(let prog) = plan.modelStructure,
                  let mainFn = prog.functions["main"] else {
                continue
            }
            var total = 0
            var ane = 0
            var cpu = 0
            var gpu = 0
            var neCores: Int? = nil

            for op in mainFn.block.operations {
                guard let usage = plan.deviceUsage(for: op) else { continue }
                total += 1
                switch usage.preferred {
                case .neuralEngine(let ne):
                    ane += 1
                    neCores = ne.totalCoreCount
                case .gpu:
                    gpu += 1
                case .cpu:
                    cpu += 1
                @unknown default:
                    cpu += 1
                }
            }
            let pct = total > 0 ? ((100.0 * Double(ane) / Double(total)) * 100.0).rounded() / 100.0 : 0.0
            results[name] = ComputePlanStats(
                totalOps: total,
                anePreferredOps: ane,
                cpuPreferredOps: cpu,
                gpuPreferredOps: gpu,
                aneOpPercentage: pct,
                aneCoreCount: neCores
            )
        }
        return results
    }

    /// Resolves optimal `MLComputeUnits` for a deployment profile and bundle.
    public static func recommendedComputeUnits(
        bundleURL: URL,
        profile: DeploymentProfile,
        modelNames: [String] = ["CohereEncoder1", "CohereEncoder2", "CohereDecoderStep"]
    ) async -> MLComputeUnits {
        switch profile {
        case .keyboardResident5s, .cpuOnly15s:
            return .cpuOnly
        case .mainAppANE:
            return .cpuAndNeuralEngine
        case .mainAppAutomatic:
            if #available(iOS 17.4, macOS 14.4, *) {
                let stats = await inspect(
                    bundleURL: bundleURL,
                    modelNames: modelNames,
                    computeUnits: .cpuAndNeuralEngine
                )
                if !stats.isEmpty {
                    let anyANESupport = stats.values.contains { $0.anePreferredOps > 0 }
                    return anyANESupport ? .cpuAndNeuralEngine : .cpuOnly
                }
            }
            return .cpuAndNeuralEngine
        }
    }
}
