import CoreML
import Foundation

/// Native Apple Silicon & iOS Core ML transcriber for **Kirinki-110M v2 + Kirinki-Edit-14M** (English, 77.5 MB ZIP).
public final class Kirinki110MTranscriber {
    public static let sampleRate = 16_000
    public static let maxAudioSamples = 240_000 // 15.0 s
    public static let chunkOverlapSeconds = 2.0
    public static let chunkStepSamples = 208_000 // 13.0 s
    public static let frameDurationSeconds = 0.08
    public static let blankID: Int32 = 1024
    public static let decoderHidden = 640
    public static let maxSymbolsPerStep = 10

    private let preprocessor: MLModel
    private let decoder: MLModel
    private let joint: MLModel
    private let vocab: [String]
    private let editor: KirinkiEditTagger?

    public init(
        bundleURL: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        loadEditModel: Bool = true,
        deleteThreshold: Double? = nil
    ) throws {
        self.vocab = try Self.loadVocab(bundleURL: bundleURL)

        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.preprocessor = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("Preprocessor.mlmodelc"),
            configuration: cfg
        )
        self.decoder = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("Decoder.mlmodelc"),
            configuration: cfg
        )
        self.joint = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("JointDecision.mlmodelc"),
            configuration: cfg
        )

        let editURL = bundleURL.appendingPathComponent("KirinkiEdit.mlmodelc")
        if loadEditModel && FileManager.default.fileExists(atPath: editURL.path) {
            self.editor = try KirinkiEditTagger(
                bundleURL: bundleURL,
                computeUnits: computeUnits,
                deleteThreshold: deleteThreshold
            )
        } else {
            self.editor = nil
        }
    }

    private static func loadVocab(bundleURL: URL) throws -> [String] {
        let candidates = ["parakeet_vocab.json", "vocab.json"]
        for name in candidates {
            let url = bundleURL.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let data = try Data(contentsOf: url)
            let obj = try JSONSerialization.jsonObject(with: data)
            if let arr = obj as? [String] {
                return arr
            }
            if let dict = obj as? [String: String] {
                let maxKey = dict.keys.compactMap(Int.init).max() ?? 0
                var table = Array(repeating: "", count: maxKey + 1)
                for (k, v) in dict {
                    if let idx = Int(k), idx >= 0 && idx < table.count {
                        table[idx] = v
                    }
                }
                return table
            }
        }
        throw TokenizerError.invalidJSON
    }

    private static func detokenize(vocab: [String], tokenIDs: [Int]) -> String {
        let joined = tokenIDs.compactMap { tid -> String? in
            guard tid >= 0 && tid < vocab.count else { return nil }
            return vocab[tid]
        }.joined().replacingOccurrences(of: "\u{2581}", with: " ")
        return joined.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    private func decodeChunk(samples: [Float], chunkStartSec: Double) throws -> [(Int, Double)] {
        let n = min(samples.count, Self.maxAudioSamples)
        let audioArr = try MLMultiArray(shape: [1, NSNumber(value: Self.maxAudioSamples)], dataType: .float32)
        memset(audioArr.dataPointer, 0, Self.maxAudioSamples * 4)
        let audioPtr = audioArr.dataPointer.bindMemory(to: Float.self, capacity: Self.maxAudioSamples)
        samples.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                audioPtr.update(from: base, count: n)
            }
        }
        let lenArr = try MLMultiArray(shape: [1], dataType: .int32)
        lenArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(n)

        let preOut = try preprocessor.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "audio_signal": MLFeatureValue(multiArray: audioArr),
            "audio_length": MLFeatureValue(multiArray: lenArr),
        ]))
        let enc = preOut.featureValue(for: "encoder")!.multiArrayValue!
        let encLenRaw = preOut.featureValue(for: "encoder_length")!.multiArrayValue![0].intValue
        let encLen = min(encLenRaw, enc.shape[2].intValue)
        let encDim = enc.shape[1].intValue

        let zeroH = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.decoderHidden)], dataType: .float32)
        let zeroC = try MLMultiArray(shape: [1, 1, NSNumber(value: Self.decoderHidden)], dataType: .float32)
        memset(zeroH.dataPointer, 0, Self.decoderHidden * 4)
        memset(zeroC.dataPointer, 0, Self.decoderHidden * 4)

        let targetArr = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let tLenArr = try MLMultiArray(shape: [1], dataType: .int32)
        tLenArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = 1
        targetArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Self.blankID

        let initDecOut = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "targets": MLFeatureValue(multiArray: targetArr),
            "target_length": MLFeatureValue(multiArray: tLenArr),
            "h_in": MLFeatureValue(multiArray: zeroH),
            "c_in": MLFeatureValue(multiArray: zeroC),
        ]))
        var decStep = initDecOut.featureValue(for: "decoder")!.multiArrayValue!
        var hState = zeroH
        var cState = zeroC

        let encStepArr = try MLMultiArray(shape: [1, NSNumber(value: encDim), 1], dataType: .float32)
        let encStepPtr = encStepArr.dataPointer.bindMemory(to: Float.self, capacity: encDim)
        let encS1 = enc.strides[1].intValue
        let encS2 = enc.strides[2].intValue
        let encPtr = enc.dataPointer.bindMemory(to: Float.self, capacity: enc.count)

        var tokens: [(Int, Double)] = []
        var t = 0
        var emittedAtT = 0
        while t < encLen {
            for d in 0..<encDim {
                encStepPtr[d] = encPtr[d * encS1 + t * encS2]
            }
            let jOut = try joint.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "encoder_step": MLFeatureValue(multiArray: encStepArr),
                "decoder_step": MLFeatureValue(multiArray: decStep),
            ]))
            let tok = jOut.featureValue(for: "token_id")!.multiArrayValue![0].intValue
            let dur = jOut.featureValue(for: "duration")!.multiArrayValue![0].intValue
            if tok == Int(Self.blankID) {
                t += max(1, dur)
                emittedAtT = 0
            } else {
                tokens.append((tok, chunkStartSec + Double(t) * Self.frameDurationSeconds))
                targetArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(tok)
                let dOut = try decoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                    "targets": MLFeatureValue(multiArray: targetArr),
                    "target_length": MLFeatureValue(multiArray: tLenArr),
                    "h_in": MLFeatureValue(multiArray: hState),
                    "c_in": MLFeatureValue(multiArray: cState),
                ]))
                decStep = dOut.featureValue(for: "decoder")!.multiArrayValue!
                hState = dOut.featureValue(for: "h_out")!.multiArrayValue!
                cState = dOut.featureValue(for: "c_out")!.multiArrayValue!
                if dur > 0 {
                    t += dur
                    emittedAtT = 0
                } else {
                    emittedAtT += 1
                    if emittedAtT >= Self.maxSymbolsPerStep {
                        t += 1
                        emittedAtT = 0
                    }
                }
            }
        }
        return tokens
    }

    public func transcribe(
        samples: [Float],
        mode: TranscriptMode = .clean,
        deleteThreshold: Double? = nil
    ) throws -> KirinkiTranscription {
        let durSec = Double(samples.count) / Double(Self.sampleRate)
        if samples.isEmpty {
            return KirinkiTranscription(
                text: "",
                rawText: "",
                language: "en",
                mode: mode.rawValue,
                audioDurationSeconds: 0,
                totalLatencyMs: 0,
                numChunks: 0
            )
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        var allTokenIDs: [Int] = []
        var numChunks = 1

        if samples.count <= Self.maxAudioSamples {
            allTokenIDs = try decodeChunk(samples: samples, chunkStartSec: 0.0).map { $0.0 }
        } else {
            var starts: [Int] = []
            var pos = 0
            while pos < samples.count {
                starts.append(pos)
                if pos + Self.maxAudioSamples >= samples.count { break }
                pos += Self.chunkStepSamples
            }
            numChunks = starts.count
            let halfOverlap = Self.chunkOverlapSeconds * 0.5
            for (idx, start) in starts.enumerated() {
                let end = min(start + Self.maxAudioSamples, samples.count)
                let cStart = Double(start) / Double(Self.sampleRate)
                let cEnd = Double(end) / Double(Self.sampleRate)
                let cToks = try decodeChunk(samples: Array(samples[start..<end]), chunkStartSec: cStart)
                let lo = idx > 0 ? (cStart + halfOverlap) : -1.0
                let hi = (idx + 1 < starts.count) ? (cEnd - halfOverlap) : Double.infinity
                for (tid, ts) in cToks where ts >= lo && ts < hi {
                    allTokenIDs.append(tid)
                }
            }
        }

        let rawText = Self.detokenize(vocab: vocab, tokenIDs: allTokenIDs)
        var finalText = rawText
        if mode == .clean, let ed = editor, !rawText.isEmpty {
            finalText = try ed.edit(rawText, deleteThreshold: deleteThreshold)
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        return KirinkiTranscription(
            text: finalText,
            rawText: rawText,
            language: "en",
            mode: mode.rawValue,
            audioDurationSeconds: durSec,
            totalLatencyMs: (elapsedMs * 100.0).rounded() / 100.0,
            numChunks: numChunks
        )
    }

    public func transcribe(
        wavURL: URL,
        mode: TranscriptMode = .clean,
        deleteThreshold: Double? = nil
    ) throws -> KirinkiTranscription {
        let samples = try SlaneyMelFrontend.loadWavPCM16Mono16k(url: wavURL)
        return try transcribe(samples: samples, mode: mode, deleteThreshold: deleteThreshold)
    }
}
