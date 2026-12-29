import CryptoKit
import Foundation
import XCTest
@testable import Kirinki

final class KirinkiTests: XCTestCase {
    func testModelRegistryAndCore12Metadata() {
        XCTAssertEqual(KirinkiModel.en110M.huggingFaceRepoID, "FeanorLabs/Kirinki-110M")
        XCTAssertEqual(KirinkiModel.global.huggingFaceRepoID, "FeanorLabs/Kirinki-Global")
        XCTAssertEqual(KirinkiModel.en110M.coreMLArchivePath, "coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip")
        XCTAssertEqual(
            KirinkiModel.en110M.coreMLArchiveSHA256,
            "f88fb40a6f1ae65eb5055b1cb0bf6b2566b343563fee6aa478f9ee2fc66bd355"
        )
        XCTAssertEqual(KirinkiModel.en110M.coreMLArchiveSHA256.count, 64)
        XCTAssertEqual(KirinkiModel.global.coreMLArchiveSHA256.count, 64)
        XCTAssertEqual(Core12Language.allCases.count, 12)
        XCTAssertEqual(Set(Core12Language.allCases.map(\.promptTokenID)).count, 12)
        XCTAssertEqual(
            KirinkiGlobalTranscriber.makePromptIDs(language: nil, mode: .clean),
            [13764, 7, 4, 5, 222, 21]
        )
        XCTAssertEqual(
            KirinkiGlobalTranscriber.makePromptIDs(language: .en, mode: .verbatim),
            [13764, 7, 4, 5, 221, 62]
        )
    }

    func testSlaneyMelFilterbankAndExtraction() throws {
        let frontend = try SlaneyMelFrontend()
        XCTAssertEqual(frontend.melFilters.count, 128 * 257)
        XCTAssertTrue(frontend.melFilters.allSatisfy { $0.isFinite && $0 >= 0 })

        // Verify every mel filter band has non-zero energy
        for m in 0..<128 {
            let rowSum = frontend.melFilters[(m * 257)..<((m + 1) * 257)].reduce(0, +)
            XCTAssertGreaterThan(rowSum, 0.0, "Mel filter \(m) has zero area")
        }

        // 1.0 s 440 Hz tone at 16 kHz
        var tone = [Float](repeating: 0, count: 16_000)
        for i in 0..<16_000 {
            tone[i] = 0.25 * sinf(2.0 * Float.pi * 440.0 * Float(i) / 16_000.0)
        }
        let (mel, tMel, featLen) = frontend.extract(samples: tone)
        XCTAssertEqual(tMel, 101)
        XCTAssertEqual(featLen, 100)
        XCTAssertEqual(mel.count, 101 * 128)
        XCTAssertTrue(mel.allSatisfy(\.isFinite))
        // Last padded frame (t=100) must be zeroed
        for f in 0..<128 {
            XCTAssertEqual(mel[100 * 128 + f], 0.0)
        }
    }

    func testKEBDv1RebuildAndMmap3BitDequantization() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("kebd3-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let vocabSize = 32
        let hiddenDim = 16
        let nbits = 3
        let groupSize = 16
        let numGroups = vocabSize / groupSize // 2
        let lutOffset = 32

        // Header: 8 x UInt32 little-endian
        var header = Data()
        for v: UInt32 in [0x4442454B, 1, UInt32(vocabSize), UInt32(hiddenDim), UInt32(nbits), UInt32(groupSize), UInt32(numGroups), UInt32(lutOffset)] {
            var le = v.littleEndian
            header.append(Data(bytes: &le, count: 4))
        }

        // LUT: 2 groups x 8 Float16 centroids
        var lutValues: [[UInt16]] = [[], []]
        var lutData = Data()
        for g in 0..<numGroups {
            for k in 0..<8 {
                let bits = Float16(Float(g * 10 + k) * 0.25).bitPattern
                lutValues[g].append(bits)
                var le = bits.littleEndian
                lutData.append(Data(bytes: &le, count: 2))
            }
        }

        // Indices: 32 rows x (16 * 3 / 8 = 6 bytes per row)
        var idxData = Data()
        var expectedRow17: [UInt16] = []
        for tok in 0..<vocabSize {
            let group = tok / groupSize
            for blk in 0..<(hiddenDim / 8) {
                var word: UInt32 = 0
                for j in 0..<8 {
                    let code = UInt32((tok + blk + j) & 7)
                    word |= (code << (3 * j))
                    if tok == 17 {
                        expectedRow17.append(lutValues[group][Int(code)])
                    }
                }
                idxData.append(UInt8(word & 0xFF))
                idxData.append(UInt8((word >> 8) & 0xFF))
                idxData.append(UInt8((word >> 16) & 0xFF))
            }
        }

        // Pack into a synthetic decoder weight.bin with arbitrary prefix/gap bytes
        let weightDir = tmp.appendingPathComponent("CohereDecoderStep.mlmodelc/weights")
        try FileManager.default.createDirectory(at: weightDir, withIntermediateDirectories: true)
        let weightURL = weightDir.appendingPathComponent("weight.bin")
        var weightBlob = Data(repeating: 0xAA, count: 64)
        let idxOffsetInWeight = weightBlob.count
        weightBlob.append(idxData)
        weightBlob.append(Data(repeating: 0x55, count: 32))
        let lutOffsetInWeight = weightBlob.count
        weightBlob.append(lutData)
        try weightBlob.write(to: weightURL)

        var expectedEmb = Data()
        expectedEmb.append(header)
        expectedEmb.append(lutData)
        expectedEmb.append(idxData)

        let decSha = SHA256.hash(data: weightBlob).map { String(format: "%02x", $0) }.joined()
        let embSha = SHA256.hash(data: expectedEmb).map { String(format: "%02x", $0) }.joined()
        let recipe = KEBDEmbedRecipe(
            decoder_path: "CohereDecoderStep.mlmodelc/weights/weight.bin",
            decoder_sha256: decSha,
            header_hex: header.map { String(format: "%02x", $0) }.joined(),
            ranges: [
                KEBDEmbedRecipeRange(part: "lut", offset: lutOffsetInWeight, length: lutData.count),
                KEBDEmbedRecipeRange(part: "indices", offset: idxOffsetInWeight, length: idxData.count),
            ],
            embedding_sha256: embSha
        )
        try JSONEncoder().encode(recipe).write(to: tmp.appendingPathComponent("embed_lut3_recipe.json"))

        let res1 = try KEBDEmbeddingBuilder.ensureReconstructed(bundleURL: tmp)
        XCTAssertTrue(res1.rebuiltFresh)
        XCTAssertEqual(res1.embeddingBytes, expectedEmb.count)
        XCTAssertEqual(res1.embeddingSHA256, embSha)

        // Second call must hit cached SHA-256 fast path
        let res2 = try KEBDEmbeddingBuilder.ensureReconstructed(bundleURL: tmp)
        XCTAssertFalse(res2.rebuiltFresh)

        let emb = try MmapPalettizedEmbedding(path: tmp.appendingPathComponent("embed_lut3.bin").path)
        XCTAssertEqual(emb.vocabSize, vocabSize)
        XCTAssertEqual(emb.hiddenDim, hiddenDim)
        XCTAssertEqual(emb.nbits, 3)
        XCTAssertEqual(emb.dequantizeRowUInt16(tokenId: 17), expectedRow17)
    }

    func testCohereTokenizerByteFallbackAndSpecials() throws {
        let json: [String: Any] = [
            "model": [
                "vocab": [
                    "<|endoftext|>": 3,
                    "\u{2581}Hello": 10,
                    ",": 11,
                    "\u{2581}": 12,
                    "<0xE4>": 13,
                    "<0xB8>": 14,
                    "<0xAD>": 15,
                ]
            ],
            "added_tokens": [
                ["id": 3, "content": "<|endoftext|>", "special": true],
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        let decoder = try CohereTokenizerDecoder(tokenizerJSONData: data)
        XCTAssertEqual(decoder.decode([10, 11, 12, 13, 14, 15, 3]), "Hello, 中")
    }

    func testOverlapStitcherLatinRomanceAndCJK() {
        XCTAssertEqual(
            OverlapStitcher.merge(accumulated: "The meeting starts at ten thirty", next: "ten thirty in conference room B"),
            "The meeting starts at ten thirty in conference room B"
        )
        XCTAssertEqual(
            OverlapStitcher.merge(accumulated: "L'université d'Uppsala", next: "Uppsala a publié un rapport", languageHint: "fr"),
            "L'université d'Uppsala a publié un rapport"
        )
        XCTAssertEqual(
            OverlapStitcher.merge(accumulated: "今天天气非常好我们去公园", next: "常好我们去公园散步吧", languageHint: "zh"),
            "今天天气非常好我们去公园散步吧"
        )
    }

    func testEditTaggerWordPieceLabelsAndGuards() {
        let tok = WordPieceTokenizer(vocab: [
            "um": 10,
            ",": 11,
            "meet": 12,
            "play": 13,
            "##ing": 14,
        ])
        let (ids, mask, firstPos) = tok.encodeWords(["Um,", "playing"], seqLen: 8)
        XCTAssertEqual(ids[0], WordPieceTokenizer.clsID)
        XCTAssertEqual(ids[1], 10)
        XCTAssertEqual(ids[2], 11)
        XCTAssertEqual(ids[3], 13)
        XCTAssertEqual(ids[4], 14)
        XCTAssertEqual(ids[5], WordPieceTokenizer.sepID)
        XCTAssertEqual(mask, [1, 1, 1, 1, 1, 1, 0, 0])
        XCTAssertEqual(firstPos, [1, 3])

        // Label 0 = DELETE, Label 6 = (cap, orig), Label 1 = (as_is, orig), Label 4 = (as_is, ".")
        let cleaned = KirinkiEditTagger.applyLabels(
            words: ["Um,", "meet", "us", "now"],
            labels: [0, 6, 1, 4]
        )
        XCTAssertEqual(cleaned, "Meet us now.")

        let longRaw = "This is a sufficiently long dictation sentence with more than sixty alphanumeric characters."
        XCTAssertTrue(KirinkiEditTagger.acceptsCleanup(cleaned: longRaw, raw: longRaw))
        XCTAssertFalse(KirinkiEditTagger.acceptsCleanup(cleaned: "Short.", raw: longRaw))
    }

    func testRepeatLoopGuard() {
        XCTAssertFalse(KirinkiGlobalTranscriber.detectRepeatLoop([1, 2, 3, 4, 5, 6]))
        let looping = Array(repeating: [42, 43, 44, 45], count: 5).flatMap { $0 }
        XCTAssertTrue(KirinkiGlobalTranscriber.detectRepeatLoop(looping))
    }
}
