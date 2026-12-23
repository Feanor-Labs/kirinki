import Foundation

public enum TokenizerError: Error, LocalizedError {
    case invalidJSON

    public var errorDescription: String? {
        switch self {
        case .invalidJSON: return "Invalid tokenizer.json format"
        }
    }
}

/// Zero-dependency SentencePiece + `<0xXX>` byte-fallback decoder for Kirinki-Global (`tokenizer.json`).
public final class CohereTokenizerDecoder {
    private let idToPiece: [String]
    private let specialIds: Set<Int>

    public convenience init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        try self.init(tokenizerJSONData: data)
    }

    public init(tokenizerJSONData data: Data) throws {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = obj["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int] else {
            throw TokenizerError.invalidJSON
        }
        let maxId = vocab.values.max() ?? 16383
        var table = Array(repeating: "", count: maxId + 1)
        for (piece, idx) in vocab where idx >= 0 && idx < table.count {
            table[idx] = piece
        }
        var specials = Set<Int>()
        if let added = obj["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let id = item["id"] as? Int {
                    if let content = item["content"] as? String, id >= 0 && id < table.count {
                        table[id] = content
                    }
                    if let isSpec = item["special"] as? Bool, isSpec {
                        specials.insert(id)
                    }
                }
            }
        }
        self.idToPiece = table
        self.specialIds = specials
    }

    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            if specialIds.contains(id) { continue }
            guard id >= 0 && id < idToPiece.count else { continue }
            let piece = idToPiece[id]
            if piece.count == 6 && piece.hasPrefix("<0x") && piece.hasSuffix(">") {
                let hexStr = String(piece.dropFirst(3).dropLast(1))
                if let b = UInt8(hexStr, radix: 16) {
                    bytes.append(b)
                    continue
                }
            }
            let replaced = piece.replacingOccurrences(of: "\u{2581}", with: " ")
            bytes.append(contentsOf: replaced.utf8)
        }
        var s = String(decoding: bytes, as: UTF8.self)
        if s.hasPrefix(" ") {
            s.removeFirst()
        }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
