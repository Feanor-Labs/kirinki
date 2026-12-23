import CoreML
import Foundation

/// Native Apple Silicon & iOS Core ML transcriber for **Kirinki-Global** (12 languages + `<|verbatim|>` / `<|clean|>`).
///
/// Keeps all three Core ML subgraphs (`CohereEncoder1`, `CohereEncoder2`, `CohereDecoderStep`)
/// permanently resident in memory (eliminating iOS 27.4 `BNNSGraph` reload leaks) and maps
/// `embed_lut3.bin` read-only via `MAP_SHARED` `mmap` (0 dirty Jetsam bytes).
public final class KirinkiGlobalTranscriber {
    public static let decoderStartID = 13764
    public static let eosID = 3
    public static let cacheLength = 352
    public static let maxEncoderFrames = 188

    public let profile: DeploymentProfile
    public let computeUnits: MLComputeUnits

    private let enc1: MLModel
    private let enc2: MLModel
    private let dec: MLModel
    private let embed: MmapPalettizedEmbedding
    private let mel: SlaneyMelFrontend
    private let tokenizer: CohereTokenizerDecoder

    /// Loads Kirinki-Global using `ComputePlanRouter` to automatically route 0%-ANE devices (e.g. A13) to `.cpuOnly`.
    public static func load(
        bundleURL: URL,
        profile: DeploymentProfile = .mainAppAutomatic,
        embeddingCacheURL: URL? = nil
    ) async throws -> KirinkiGlobalTranscriber {
        let cu = await ComputePlanRouter.recommendedComputeUnits(bundleURL: bundleURL, profile: profile)
        return try KirinkiGlobalTranscriber(
            bundleURL: bundleURL,
            profile: profile,
            computeUnits: cu,
            embeddingCacheURL: embeddingCacheURL
        )
    }

    public init(
        bundleURL: URL,
        profile: DeploymentProfile = .mainAppANE,
        computeUnits: MLComputeUnits? = nil,
        embeddingCacheURL: URL? = nil
    ) throws {
        self.profile = profile
        let resolvedCU: MLComputeUnits
        if let explicit = computeUnits {
            resolvedCU = explicit
        } else {
            switch profile {
            case .keyboardResident5s, .cpuOnly15s:
                resolvedCU = .cpuOnly
            case .mainAppANE, .mainAppAutomatic:
                resolvedCU = .cpuAndNeuralEngine
            }
        }
        self.computeUnits = resolvedCU

        let embedURL = embeddingCacheURL ?? bundleURL.appendingPathComponent("embed_lut3.bin")
        try KEBDEmbeddingBuilder.ensureReconstructed(bundleURL: bundleURL, destinationURL: embedURL)
        self.embed = try MmapPalettizedEmbedding(path: embedURL.path)
        self.mel = try SlaneyMelFrontend()
        self.tokenizer = try CohereTokenizerDecoder(
            tokenizerJSONURL: bundleURL.appendingPathComponent("tokenizer.json")
        )

        let cfg = MLModelConfiguration()
        cfg.computeUnits = resolvedCU
        self.enc1 = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("CohereEncoder1.mlmodelc"),
            configuration: cfg
        )
        self.enc2 = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("CohereEncoder2.mlmodelc"),
            configuration: cfg
        )
        self.dec = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("CohereDecoderStep.mlmodelc"),
            configuration: cfg
        )
    }

    public static func encoderFrames(forMelFrames tMel: Int) -> Int {
        var t = tMel
        for _ in 0..<3 { t = (t - 1) / 2 + 1 }
        return t
    }

    public static func makePromptIDs(language: Core12Language?, mode: TranscriptMode) -> [Int] {
        let langID = language?.promptTokenID ?? Core12Language.autoTokenID
        return [decoderStartID, 7, 4, 5, mode.globalPromptTokenID, langID]
    }

    public static func detectRepeatLoop(_ ids: [Int]) -> Bool {
        let n = ids.count
        if n < 20 { return false }
        let tail = ids[(n - 4)..<n]
        var consecutive = 1
        var idx = n - 8
        while idx >= 0 {
            if ids[idx..<(idx + 4)].elementsEqual(tail) {
                consecutive += 1
                if consecutive >= 5 { return true }
                idx -= 4
            } else {
                break
            }
        }
        return false
    }

    public static func sliceChunks(samples: [Float], windowSec: Double, overlapSec: Double) -> [[Float]] {
        let sr = 16_000
        let winN = Int(round(windowSec * Double(sr)))
        let strideN = max(1, Int(round((windowSec - overlapSec) * Double(sr))))
        if samples.count <= winN { return [samples] }
        var out: [[Float]] = []
        var start = 0
        let minTail = Int(0.35 * Double(sr))
        while start < samples.count {
            let end = min(samples.count, start + winN)
            out.append(Array(samples[start..<end]))
            if end >= samples.count { break }
            start += strideN
            if samples.count - start < minTail { break }
        }
        return out
    }

    private func decodeSingleChunk(
        samples: [Float],
        language: Core12Language?,
        mode: TranscriptMode,
        force5sWindow: Bool
    ) throws -> String {
        let (melData, tMel, featLen) = mel.extract(samples: samples)
        let use5s = force5sWindow || (tMel <= 501)
        let tmWin = use5s ? 501 : 1501
        let teWin = use5s ? 63 : 188

        let fArr = try MLMultiArray(shape: [1, NSNumber(value: tmWin), 128], dataType: .float32)
        let fmArr = try MLMultiArray(shape: [1, NSNumber(value: tmWin)], dataType: .float32)
        memset(fArr.dataPointer, 0, tmWin * 128 * 4)
        memset(fmArr.dataPointer, 0, tmWin * 4)
        let tUse = min(tMel, tmWin)
        let fDst = fArr.dataPointer.bindMemory(to: Float.self, capacity: tmWin * 128)
        melData.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                fDst.update(from: base, count: tUse * 128)
            }
        }
        let fmDst = fmArr.dataPointer.bindMemory(to: Float.self, capacity: tmWin)
        let validMel = min(featLen, tmWin)
        for i in 0..<validMel { fmDst[i] = 1.0 }
        let validEnc = validMel > 0 ? min(Self.encoderFrames(forMelFrames: validMel), teWin) : 0

        let e1Out = try enc1.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "features": MLFeatureValue(multiArray: fArr),
            "feature_mask": MLFeatureValue(multiArray: fmArr),
        ]))

        let emArr = try MLMultiArray(shape: [1, NSNumber(value: teWin)], dataType: .float32)
        memset(emArr.dataPointer, 0, teWin * 4)
        let emPtr = emArr.dataPointer.bindMemory(to: Float.self, capacity: teWin)
        for i in 0..<validEnc { emPtr[i] = 1.0 }

        let e2Out = try enc2.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "hidden_in": e1Out.featureValue(for: "hidden_out")!,
            "frame_mask": MLFeatureValue(multiArray: emArr),
        ]))

        let ckArr: MLMultiArray
        let cvArr: MLMultiArray
        let cmArr: MLMultiArray
        let rawCK = e2Out.featureValue(for: "cross_keys")!.multiArrayValue!
        let rawCV = e2Out.featureValue(for: "cross_values")!.multiArrayValue!
        if teWin == Self.maxEncoderFrames {
            ckArr = rawCK
            cvArr = rawCV
            cmArr = emArr
        } else {
            ckArr = try MLMultiArray(shape: [4, 8, 128, NSNumber(value: Self.maxEncoderFrames)], dataType: .float16)
            cvArr = try MLMultiArray(shape: [4, 8, NSNumber(value: Self.maxEncoderFrames), 128], dataType: .float16)
            cmArr = try MLMultiArray(shape: [1, NSNumber(value: Self.maxEncoderFrames)], dataType: .float32)
            memset(ckArr.dataPointer, 0, ckArr.count * 2)
            memset(cvArr.dataPointer, 0, cvArr.count * 2)
            memset(cmArr.dataPointer, 0, cmArr.count * 4)
            let cmPtr = cmArr.dataPointer.bindMemory(to: Float.self, capacity: Self.maxEncoderFrames)
            for i in 0..<validEnc { cmPtr[i] = 1.0 }

            let ckSrc = rawCK.dataPointer.bindMemory(to: UInt16.self, capacity: rawCK.count)
            let ckDst = ckArr.dataPointer.bindMemory(to: UInt16.self, capacity: ckArr.count)
            let ckS0 = rawCK.strides[0].intValue, ckS1 = rawCK.strides[1].intValue, ckS2 = rawCK.strides[2].intValue
            let ckD0 = ckArr.strides[0].intValue, ckD1 = ckArr.strides[1].intValue, ckD2 = ckArr.strides[2].intValue
            for l in 0..<4 {
                for h in 0..<8 {
                    for d in 0..<128 {
                        memcpy(
                            ckDst.advanced(by: l * ckD0 + h * ckD1 + d * ckD2),
                            ckSrc.advanced(by: l * ckS0 + h * ckS1 + d * ckS2),
                            teWin * 2
                        )
                    }
                }
            }
            let cvSrc = rawCV.dataPointer.bindMemory(to: UInt16.self, capacity: rawCV.count)
            let cvDst = cvArr.dataPointer.bindMemory(to: UInt16.self, capacity: cvArr.count)
            let cvS0 = rawCV.strides[0].intValue, cvS1 = rawCV.strides[1].intValue
            let cvD0 = cvArr.strides[0].intValue, cvD1 = cvArr.strides[1].intValue
            for l in 0..<4 {
                for h in 0..<8 {
                    memcpy(
                        cvDst.advanced(by: l * cvD0 + h * cvD1),
                        cvSrc.advanced(by: l * cvS0 + h * cvS1),
                        teWin * 128 * 2
                    )
                }
            }
        }

        let skArr = try MLMultiArray(shape: [4, 4, NSNumber(value: Self.cacheLength), 128], dataType: .float16)
        let svArr = try MLMultiArray(shape: [4, 4, NSNumber(value: Self.cacheLength), 128], dataType: .float16)
        memset(skArr.dataPointer, 0, skArr.count * 2)
        memset(svArr.dataPointer, 0, svArr.count * 2)
        let embArr = try MLMultiArray(shape: [1, 1024], dataType: .float16)
        let posArr = try MLMultiArray(shape: [1], dataType: .int32)
        let posPtr = posArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)

        let decIn = try MLDictionaryFeatureProvider(dictionary: [
            "token_embedding": MLFeatureValue(multiArray: embArr),
            "position": MLFeatureValue(multiArray: posArr),
            "self_keys": MLFeatureValue(multiArray: skArr),
            "self_values": MLFeatureValue(multiArray: svArr),
            "cross_keys": MLFeatureValue(multiArray: ckArr),
            "cross_values": MLFeatureValue(multiArray: cvArr),
            "cross_mask": MLFeatureValue(multiArray: cmArr),
        ])

        let skPtr = skArr.dataPointer.bindMemory(to: UInt16.self, capacity: skArr.count)
        let svPtr = svArr.dataPointer.bindMemory(to: UInt16.self, capacity: svArr.count)
        let skS0 = skArr.strides[0].intValue, skS1 = skArr.strides[1].intValue, skS2 = skArr.strides[2].intValue

        func step(tokenID: Int, pos: Int) throws -> Int {
            try autoreleasepool {
                embed.dequantizeRow(tokenId: tokenID, into: embArr)
                posPtr[0] = Int32(pos)
                let out = try dec.prediction(from: decIn)
                let nk = out.featureValue(for: "new_keys")!.multiArrayValue!
                let nv = out.featureValue(for: "new_values")!.multiArrayValue!
                let nkPtr = nk.dataPointer.bindMemory(to: UInt16.self, capacity: nk.count)
                let nvPtr = nv.dataPointer.bindMemory(to: UInt16.self, capacity: nv.count)
                let nkS0 = nk.strides[0].intValue, nkS1 = nk.strides[1].intValue
                for l in 0..<4 {
                    for kh in 0..<4 {
                        let sOff = l * nkS0 + kh * nkS1
                        let dOff = l * skS0 + kh * skS1 + pos * skS2
                        memcpy(skPtr.advanced(by: dOff), nkPtr.advanced(by: sOff), 128 * 2)
                        memcpy(svPtr.advanced(by: dOff), nvPtr.advanced(by: sOff), 128 * 2)
                    }
                }
                let logits = out.featureValue(for: "logits")!.multiArrayValue!
                let lPtr = logits.dataPointer.bindMemory(to: Float.self, capacity: 16384)
                var bestIdx = 0
                var bestVal: Float = -Float.greatestFiniteMagnitude
                for v in 0..<16384 {
                    let x = lPtr[v]
                    if x.isFinite && x > bestVal {
                        bestVal = x
                        bestIdx = v
                    }
                }
                return bestIdx
            }
        }

        let promptIDs = Self.makePromptIDs(language: language, mode: mode)
        var pos = 0
        var nextTok = Self.eosID
        for tid in promptIDs {
            nextTok = try step(tokenID: tid, pos: pos)
            pos += 1
        }
        var generated: [Int] = []
        while nextTok != Self.eosID && pos < Self.cacheLength {
            generated.append(nextTok)
            if Self.detectRepeatLoop(generated) { break }
            nextTok = try step(tokenID: nextTok, pos: pos)
            pos += 1
        }
        return tokenizer.decode(generated)
    }

    /// Transcribes 16 kHz mono Float32 PCM samples.
    ///
    /// In `.keyboardResident5s` mode, utterances longer than `5 s` are automatically segmented
    /// with `4 s` stride (`1 s` overlap), chunk-1 language locking via `NLLanguageRecognizer`,
    /// and script-aware boundary stitching.
    public func transcribe(
        samples: [Float],
        language: Core12Language? = nil,
        mode: TranscriptMode = .clean
    ) throws -> KirinkiTranscription {
        let durSec = Double(samples.count) / 16_000.0
        if samples.isEmpty {
            return KirinkiTranscription(
                text: "",
                rawText: "",
                language: language?.rawValue ?? "auto",
                mode: mode.rawValue,
                audioDurationSeconds: 0,
                totalLatencyMs: 0,
                numChunks: 0
            )
        }

        let isKeyboard = (profile == .keyboardResident5s)
        let windowSec = isKeyboard ? 5.0 : 15.0
        let overlapSec = isKeyboard ? 1.0 : 2.0
        let chunks = Self.sliceChunks(samples: samples, windowSec: windowSec, overlapSec: overlapSec)

        let t0 = CFAbsoluteTimeGetCurrent()
        var acc = ""
        var lockedLang: Core12Language? = language

        for (idx, seg) in chunks.enumerated() {
            let chunkText = try autoreleasepool {
                try decodeSingleChunk(
                    samples: seg,
                    language: lockedLang,
                    mode: mode,
                    force5sWindow: isKeyboard
                )
            }
            if idx == 0 && lockedLang == nil && chunks.count > 1 {
                lockedLang = OverlapStitcher.detectCore12Language(from: chunkText)
            }
            acc = OverlapStitcher.merge(accumulated: acc, next: chunkText, languageHint: lockedLang?.rawValue)
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        return KirinkiTranscription(
            text: acc,
            rawText: acc,
            language: lockedLang?.rawValue ?? "auto",
            mode: mode.rawValue,
            audioDurationSeconds: durSec,
            totalLatencyMs: (elapsedMs * 100.0).rounded() / 100.0,
            numChunks: chunks.count
        )
    }

    /// Transcribes a 16 kHz, 16-bit PCM mono WAV file.
    public func transcribe(
        wavURL: URL,
        language: Core12Language? = nil,
        mode: TranscriptMode = .clean
    ) throws -> KirinkiTranscription {
        let samples = try SlaneyMelFrontend.loadWavPCM16Mono16k(url: wavURL)
        return try transcribe(samples: samples, language: language, mode: mode)
    }
}
