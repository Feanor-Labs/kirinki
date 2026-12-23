import CoreML
import Foundation

/// Minimal uncased BERT / ELECTRA WordPiece tokenizer matching `ElectraTokenizerFast`.
public final class WordPieceTokenizer {
    public static let padID: Int32 = 0
    public static let unkID: Int32 = 100
    public static let clsID: Int32 = 101
    public static let sepID: Int32 = 102

    private let vocab: [String: Int32]

    public init(vocabURL: URL) throws {
        let raw = try String(contentsOf: vocabURL, encoding: .utf8)
        var map: [String: Int32] = [:]
        for (idx, line) in raw.components(separatedBy: .newlines).enumerated() where !line.isEmpty {
            map[line] = Int32(idx)
        }
        self.vocab = map
    }

    public init(vocab: [String: Int32]) {
        self.vocab = vocab
    }

    private static func isBertPunct(_ scalar: Unicode.Scalar) -> Bool {
        let cp = scalar.value
        if (33...47).contains(cp) || (58...64).contains(cp) || (91...96).contains(cp) || (123...126).contains(cp) {
            return true
        }
        return CharacterSet.punctuationCharacters.contains(scalar)
    }

    public static func basicTokenize(_ word: String) -> [String] {
        let decomposed = word.lowercased().decomposedStringWithCanonicalMapping
        var tokens: [String] = []
        var buf = ""
        for scalar in decomposed.unicodeScalars {
            if scalar.properties.generalCategory == .nonspacingMark { continue }
            let cp = scalar.value
            if cp == 0 || cp == 0xFFFD || scalar.properties.generalCategory == .control || CharacterSet.whitespacesAndNewlines.contains(scalar) {
                if !buf.isEmpty {
                    tokens.append(buf)
                    buf = ""
                }
                continue
            }
            if isBertPunct(scalar) {
                if !buf.isEmpty {
                    tokens.append(buf)
                    buf = ""
                }
                tokens.append(String(scalar))
            } else {
                buf.unicodeScalars.append(scalar)
            }
        }
        if !buf.isEmpty { tokens.append(buf) }
        return tokens
    }

    private func tokenizeSubtoken(_ token: String) -> [Int32] {
        guard !token.isEmpty else { return [] }
        let chars = Array(token)
        if chars.count > 100 { return [Self.unkID] }
        var out: [Int32] = []
        var start = 0
        while start < chars.count {
            var end = chars.count
            var matched: Int32? = nil
            while start < end {
                let sub = String(chars[start..<end])
                let cand = start > 0 ? "##\(sub)" : sub
                if let id = vocab[cand] {
                    matched = id
                    break
                }
                end -= 1
            }
            guard let id = matched else { return [Self.unkID] }
            out.append(id)
            start = end
        }
        return out
    }

    public func encodeWords(_ words: [String], seqLen: Int = 192) -> (inputIDs: [Int32], attentionMask: [Int32], wordFirstPos: [Int]) {
        let maxSubwords = max(0, seqLen - 2)
        var subwords: [Int32] = []
        var wordFirstPos = Array(repeating: -1, count: words.count)
        var stop = false

        for (wid, word) in words.enumerated() {
            for basic in Self.basicTokenize(word) {
                for pid in tokenizeSubtoken(basic) {
                    if subwords.count >= maxSubwords {
                        stop = true
                        break
                    }
                    let pos = 1 + subwords.count
                    if wordFirstPos[wid] == -1 {
                        wordFirstPos[wid] = pos
                    }
                    subwords.append(pid)
                }
                if stop { break }
            }
            if stop { break }
        }

        var inputIDs = Array(repeating: Self.padID, count: seqLen)
        var attnMask = Array(repeating: Int32(0), count: seqLen)
        inputIDs[0] = Self.clsID
        attnMask[0] = 1
        for (i, pid) in subwords.enumerated() {
            inputIDs[i + 1] = pid
            attnMask[i + 1] = 1
        }
        let sepPos = 1 + subwords.count
        inputIDs[sepPos] = Self.sepID
        attnMask[sepPos] = 1
        return (inputIDs, attnMask, wordFirstPos)
    }
}

/// Non-autoregressive 16-class word-edit tagger (`Kirinki-Edit-14M`) for removing fillers, stutters, and self-corrections.
///
/// By construction, every surviving token is copied from stage-1 ASR — it can never hallucinate new words.
public final class KirinkiEditTagger {
    public static let labelDelete = 0
    public static let labelKeepIdentity = 1
    public static let numLabels = 16

    private static let caseModes = ["as_is", "cap", "lower"]
    private static let punctModes = ["orig", "", ",", ".", "?"]

    public let seqLen: Int
    public let defaultDeleteThreshold: Double

    private let tokenizer: WordPieceTokenizer
    private let model: MLModel

    public init(
        bundleURL: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        deleteThreshold: Double? = nil
    ) throws {
        var seqLen = 192
        var threshold = 0.65
        let cfgURL = bundleURL.appendingPathComponent("kirinki_edit_config.json")
        if let data = try? Data(contentsOf: cfgURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let s = obj["seq_len"] as? Int { seqLen = s }
            if let t = obj["default_delete_threshold"] as? Double { threshold = t }
        }
        self.seqLen = seqLen
        self.defaultDeleteThreshold = deleteThreshold ?? threshold

        self.tokenizer = try WordPieceTokenizer(
            vocabURL: bundleURL.appendingPathComponent("kirinki_edit_vocab.txt")
        )
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.model = try MLModel(
            contentsOf: bundleURL.appendingPathComponent("KirinkiEdit.mlmodelc"),
            configuration: cfg
        )
    }

    public static func decodeLabel(_ label: Int) -> (caseMode: String, punctMode: String) {
        if label <= labelDelete || label >= numLabels {
            return ("delete", "")
        }
        let idx = label - 1
        return (caseModes[idx / 5], punctModes[idx % 5])
    }

    public static func applyLabels(words: [String], labels: [Int]) -> String {
        var out: [String] = []
        for (word, lab) in zip(words, labels) {
            let (caseMode, punctMode) = decodeLabel(lab)
            if caseMode == "delete" { continue }
            let core: String
            let origPunct: String
            if let last = word.last, ",.?!".contains(last) {
                core = String(word.dropLast())
                origPunct = String(last)
            } else {
                core = word
                origPunct = ""
            }
            guard !core.isEmpty else { continue }
            let newCore: String
            if caseMode == "cap" {
                newCore = core.prefix(1).uppercased() + core.dropFirst()
            } else if caseMode == "lower" {
                if core == "I" || core.hasPrefix("I'") || (core.count >= 2 && core == core.uppercased()) {
                    newCore = core
                } else {
                    newCore = core.prefix(1).lowercased() + core.dropFirst()
                }
            } else {
                newCore = core
            }
            let newPunct = (punctMode == "orig") ? origPunct : punctMode
            out.append(newCore + newPunct)
        }
        return out.joined(separator: " ")
    }

    public static func acceptsCleanup(cleaned: String, raw: String, minRetainedShare: Double = 0.50) -> Bool {
        let rawCount = raw.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.count
        if rawCount < 60 { return true }
        let cleanCount = cleaned.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.count
        return Double(cleanCount) >= Double(rawCount) * minRetainedShare
    }

    public func edit(_ text: String, deleteThreshold: Double? = nil) throws -> String {
        let stripped = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !stripped.isEmpty else { return text }
        let words = stripped.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        guard words.count > 1 else { return stripped }

        let tau = deleteThreshold ?? defaultDeleteThreshold
        let chunks: [[String]]
        if words.count <= 115 {
            chunks = [words]
        } else {
            chunks = stride(from: 0, to: words.count, by: 110).map {
                Array(words[$0..<min($0 + 110, words.count)])
            }
        }

        var parts: [String] = []
        for ch in chunks {
            let (ids, mask, firstPos) = tokenizer.encodeWords(ch, seqLen: seqLen)
            let idArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
            let maskArr = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
            let idPtr = idArr.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
            let maskPtr = maskArr.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
            for i in 0..<seqLen {
                idPtr[i] = ids[i]
                maskPtr[i] = mask[i]
            }
            let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLFeatureValue(multiArray: idArr),
                "attention_mask": MLFeatureValue(multiArray: maskArr),
            ]))
            let logits = out.featureValue(for: "logits")!.multiArrayValue!
            let s1 = logits.strides[1].intValue
            let s2 = logits.strides[2].intValue

            var preds: [Int] = []
            preds.reserveCapacity(ch.count)
            for pos in firstPos {
                if pos < 0 || pos >= seqLen {
                    preds.append(Self.labelKeepIdentity)
                    continue
                }
                var row = [Double](repeating: 0, count: Self.numLabels)
                var maxVal = -Double.infinity
                for c in 0..<Self.numLabels {
                    let v = logits[pos * s1 + c * s2].doubleValue
                    row[c] = v
                    if v > maxVal { maxVal = v }
                }
                var sumExp = 0.0
                for c in 0..<Self.numLabels {
                    row[c] = exp(row[c] - maxVal)
                    sumExp += row[c]
                }
                var bestIdx = 0
                var bestProb = -1.0
                for c in 0..<Self.numLabels {
                    let p = row[c] / sumExp
                    if p > bestProb {
                        bestProb = p
                        bestIdx = c
                    }
                }
                if bestIdx == Self.labelDelete && (row[0] / sumExp) < tau {
                    var keepBest = 1
                    var keepProb = -1.0
                    for c in 1..<Self.numLabels {
                        let p = row[c] / sumExp
                        if p > keepProb {
                            keepProb = p
                            keepBest = c
                        }
                    }
                    bestIdx = keepBest
                }
                preds.append(bestIdx)
            }
            let cleanedPart = Self.applyLabels(words: ch, labels: preds)
            if !cleanedPart.isEmpty { parts.append(cleanedPart) }
        }

        let edited = parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        if edited.isEmpty || !Self.acceptsCleanup(cleaned: edited, raw: stripped) {
            return stripped
        }
        return edited
    }
}
