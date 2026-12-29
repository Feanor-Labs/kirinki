import Foundation
import Kirinki

/// Example: Running Kirinki-Global (Main App + iOS Keyboard Extension) and Kirinki-110M in Swift.
func runKirinkiExamples(globalBundleURL: URL, en110MBundleURL: URL, wavURL: URL) async throws {
    // 1. Kirinki-Global — Main App (auto-routes A13 0%-ANE devices to .cpuOnly via MLComputePlan)
    let globalASR = try await KirinkiGlobalTranscriber.load(
        bundleURL: globalBundleURL,
        profile: .mainAppAutomatic
    )
    let cleanResult = try globalASR.transcribe(wavURL: wavURL, language: nil, mode: .clean)
    print("Global (auto-LID, clean): \(cleanResult.text) [\(String(format: "%.1f", cleanResult.rtfx))x RTFx]")

    // 2. Kirinki-Global — iOS Keyboard Extension (resident 5 s .cpuOnly, ~56.3 MiB peak phys_footprint)
    let keyboardASR = try KirinkiGlobalTranscriber(
        bundleURL: globalBundleURL,
        profile: .keyboardResident5s
    )
    let kbResult = try keyboardASR.transcribe(wavURL: wavURL, language: .en, mode: .clean)
    print("Keyboard 5s resident: \(kbResult.text) [chunks=\(kbResult.numChunks)]")

    // 3. Kirinki-110M v2 + Kirinki-Edit-14M — Ultra-fast English Dictation Stack (77.5 MB ZIP)
    let enASR = try Kirinki110MTranscriber(bundleURL: en110MBundleURL)
    let enResult = try enASR.transcribe(wavURL: wavURL, mode: .clean)
    print("Kirinki-110M: \(enResult.text) [\(String(format: "%.1f", enResult.rtfx))x RTFx]")
}
