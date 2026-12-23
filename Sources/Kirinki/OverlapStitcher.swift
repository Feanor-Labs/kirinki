import Foundation
import NaturalLanguage

/// Script-aware overlap stitcher for long-form chunked transcription (`5 s` keyboard / `15 s` main app).
///
/// Uses character-level fuzzy overlap matching for CJK scripts (`zh`, `ja`) and word-level
/// anchor matching with Romance elision normalization (`d'`, `l'`, `qu'`) for alphabetic scripts.
public enum OverlapStitcher {
    public static let cjkLanguages: Set<String> = ["zh", "ja"]

    public static func isCJKScalar(_ u: Unicode.Scalar) -> Bool {
        let v = u.value
        return (0x4E00...0x9FFF).contains(v)
            || (0x3400...0x4DBF).contains(v)
            || (0x3040...0x30FF).contains(v)
            || (0xF900...0xFAFF).contains(v)
    }

    public static func isCJKText(_ text: String, languageHint: String? = nil) -> Bool {
        if let h = languageHint, cjkLanguages.contains(h) { return true }
        var total = 0
        var cjk = 0
        for u in text.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(u) || CharacterSet.punctuationCharacters.contains(u) {
                continue
            }
            total += 1
            if isCJKScalar(u) { cjk += 1 }
        }
        return total > 0 && (cjk * 4 >= total)
    }

    /// Detects the `Core12Language` of a first-chunk transcript using Apple's `NLLanguageRecognizer`.
    public static func detectCore12Language(from text: String) -> Core12Language? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 4 else { return nil }
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(trimmed)
        guard let dominant = recognizer.dominantLanguage else { return nil }
        switch dominant {
        case .arabic: return .ar
        case .german: return .de
        case .english: return .en
        case .spanish: return .es
        case .french: return .fr
        case .italian: return .it
        case .japanese: return .ja
        case .korean: return .ko
        case .polish: return .pl
        case .portuguese: return .pt
        case .vietnamese: return .vi
        case .simplifiedChinese, .traditionalChinese: return .zh
        default: return nil
        }
    }

    private static func normWord(_ s: String) -> String {
        var t = s.lowercased().trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.symbols))
        if let apo = t.firstIndex(where: { $0 == "'" || $0 == "\u{2019}" }) {
            let dist = t.distance(from: t.startIndex, to: apo)
            if dist >= 1 && dist <= 2 {
                let after = t.index(after: apo)
                if after < t.endIndex {
                    t = String(t[after...])
                }
            }
        }
        return t
    }

    private static func isCJKNormIgnore(_ ch: Character) -> Bool {
        for u in ch.unicodeScalars {
            if !CharacterSet.whitespacesAndNewlines.contains(u)
                && !CharacterSet.punctuationCharacters.contains(u)
                && !CharacterSet.symbols.contains(u) {
                return false
            }
        }
        return true
    }

    public static func mergeCJK(accumulated: String, next: String) -> String {
        let a = accumulated.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = next.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }

        let aChars = Array(a)
        let bChars = Array(b)
        var aNorm: [(ch: Character, origIdx: Int)] = []
        for (i, c) in aChars.enumerated() {
            if !isCJKNormIgnore(c) { aNorm.append((Character(String(c).lowercased()), i)) }
        }
        var bNorm: [(ch: Character, origIdx: Int)] = []
        for (i, c) in bChars.enumerated() {
            if !isCJKNormIgnore(c) { bNorm.append((Character(String(c).lowercased()), i)) }
        }
        let na = aNorm.count
        let nb = bNorm.count
        if na == 0 { return b }
        if nb == 0 { return a }

        var bestScore = -1
        var bestTDrop = 0
        var bestHDrop = 0
        var bestK = 0

        let maxTDrop = min(3, na)
        let maxHDrop = min(3, nb)
        for tDrop in 0...maxTDrop {
            let aAvail = na - tDrop
            if aAvail < 2 { continue }
            for hDrop in 0...maxHDrop {
                let bAvail = nb - hDrop
                if bAvail < 2 { continue }
                let maxK = min(20, min(aAvail, bAvail))
                for k in stride(from: maxK, through: 2, by: -1) {
                    var mismatches = 0
                    let maxAllowed = (k >= 6) ? 1 : 0
                    for j in 0..<k {
                        if aNorm[aAvail - k + j].ch != bNorm[hDrop + j].ch {
                            mismatches += 1
                            if mismatches > maxAllowed { break }
                        }
                    }
                    if mismatches <= maxAllowed {
                        if k == 2 && (tDrop + hDrop) > 2 { continue }
                        let score = k * 10 - (tDrop + hDrop) * 2 - mismatches * 6
                        if score > bestScore {
                            bestScore = score
                            bestTDrop = tDrop
                            bestHDrop = hDrop
                            bestK = k
                        }
                        break
                    }
                }
            }
        }

        if bestScore > 0 && bestK >= 2 {
            let aEndOrig = aNorm[na - bestTDrop - 1].origIdx
            let prefix = String(aChars[0...aEndOrig])
            let bNextNormIdx = bestHDrop + bestK
            if bNextNormIdx >= nb {
                return prefix
            }
            let bStartOrig = bNorm[bNextNormIdx].origIdx
            let suffix = String(bChars[bStartOrig..<bChars.count])
            return prefix + suffix
        }
        return a + b
    }

    public static func mergeWords(accumulated: String, next: String) -> String {
        let a = accumulated.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = next.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }

        let aWords = a.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        let bWords = b.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        let aNorm = aWords.map(normWord)
        let bNorm = bWords.map(normWord)
        let na = aWords.count
        let nb = bWords.count

        var bestScore = -1
        var bestTDrop = 0
        var bestHDrop = 0
        var bestK = 0

        let maxTDrop = min(2, na)
        let maxHDrop = min(2, nb)
        for tDrop in 0...maxTDrop {
            let aAvail = na - tDrop
            if aAvail < 1 { continue }
            for hDrop in 0...maxHDrop {
                let bAvail = nb - hDrop
                if bAvail < 1 { continue }
                let maxK = min(12, min(aAvail, bAvail))
                for k in stride(from: maxK, through: 1, by: -1) {
                    if k == 1 {
                        if tDrop != 0 || hDrop != 0 { continue }
                        if aNorm[aAvail - 1].count < 3 { continue }
                    }
                    var matched = true
                    for j in 0..<k {
                        if aNorm[aAvail - k + j].isEmpty || aNorm[aAvail - k + j] != bNorm[hDrop + j] {
                            matched = false
                            break
                        }
                    }
                    if matched {
                        let score = k * 10 - (tDrop + hDrop) * 2
                        if score > bestScore {
                            bestScore = score
                            bestTDrop = tDrop
                            bestHDrop = hDrop
                            bestK = k
                        }
                        break
                    }
                }
            }
        }

        if bestScore > 0 && bestK >= 1 {
            let left = Array(aWords[0..<(na - bestTDrop)])
            let rightStart = bestHDrop + bestK
            let right = rightStart < nb ? Array(bWords[rightStart..<nb]) : []
            return (left + right).joined(separator: " ")
        }
        return a + " " + b
    }

    public static func merge(accumulated: String, next: String, languageHint: String? = nil) -> String {
        if isCJKText(accumulated + next, languageHint: languageHint) {
            return mergeCJK(accumulated: accumulated, next: next)
        }
        return mergeWords(accumulated: accumulated, next: next)
    }
}
