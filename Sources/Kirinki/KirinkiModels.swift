import CoreML
import Foundation

/// Official Kirinki model families published by Feanor Labs on Hugging Face.
public enum KirinkiModel: String, CaseIterable, Codable, Sendable {
    /// 77.5 MB (73.9 MiB) English dictation stack (Kirinki-110M v2 + Kirinki-Edit-14M + Offline ITN v2).
    case en110M = "110m"
    /// 135.1 MB 12-language (core12) ASR + native `<|verbatim|>` / `<|clean|>` disfluency control.
    case global = "global"

    public var displayName: String {
        switch self {
        case .en110M: return "Kirinki-110M + Kirinki-Edit-14M"
        case .global: return "Kirinki-Global"
        }
    }

    public var huggingFaceRepoID: String {
        switch self {
        case .en110M: return "FeanorLabs/Kirinki-110M"
        case .global: return "FeanorLabs/Kirinki-Global"
        }
    }

    public var coreMLArchivePath: String {
        switch self {
        case .en110M: return "coreml/kirinki-110m-v2-f88fb40a6f1ae65e.zip"
        case .global: return "coreml/kirinki-global-v1-badcb260076e723a.zip"
        }
    }

    public var coreMLArchiveSHA256: String {
        switch self {
        case .en110M: return "f88fb40a6f1ae65eb5055b1cb0bf6b2566b343563fee6aa478f9ee2fc66bd355"
        case .global: return "badcb260076e723a58c4e72f22c154459ff66406c8f55ce33a70bf4373e16b75"
        }
    }

    public var license: String {
        switch self {
        case .en110M: return "CC BY 4.0 (ASR) + Apache-2.0 (Edit-14M)"
        case .global: return "Apache-2.0"
        }
    }

    /// Direct Hugging Face download URL for the Core ML ZIP archive.
    public func coreMLArchiveURL(revision: String = "main") -> URL {
        URL(string: "https://huggingface.co/\(huggingFaceRepoID)/resolve/\(revision)/\(coreMLArchivePath)")!
    }

    /// Companion `config.json` URL (fetch alongside the archive so Hugging Face tracks downloads).
    public func huggingFaceConfigURL(revision: String = "main") -> URL {
        URL(string: "https://huggingface.co/\(huggingFaceRepoID)/resolve/\(revision)/config.json")!
    }
}

/// Primary 12 shipping languages (`core12`) supported by Kirinki-Global.
public enum Core12Language: String, CaseIterable, Codable, Sendable {
    case en, es, fr, de, it, pt, pl, zh, ja, ko, ar, vi

    /// SentencePiece special prompt token ID in Kirinki-Global's 16,384-token vocabulary.
    public var promptTokenID: Int {
        switch self {
        case .ar: return 28
        case .zh: return 50
        case .en: return 62
        case .fr: return 69
        case .de: return 76
        case .it: return 97
        case .ja: return 98
        case .ko: return 110
        case .pl: return 148
        case .pt: return 149
        case .es: return 169
        case .vi: return 194
        }
    }

    /// Automatic language identification (`<|unklang|>`) prompt token ID.
    public static let autoTokenID: Int = 21
}

/// Disfluency handling mode for transcription.
public enum TranscriptMode: String, Codable, Sendable {
    /// Preserves spoken hesitations (`um`, `uh`, false starts) verbatim.
    case verbatim
    /// Removes fillers and disfluencies cleanly.
    case clean

    public var globalPromptTokenID: Int {
        switch self {
        case .verbatim: return 221
        case .clean: return 222
        }
    }
}

/// Hardware deployment envelope for Apple Silicon & iOS.
public enum DeploymentProfile: Sendable {
    /// Automatically inspects `MLComputePlan` on iOS 17.4+/macOS 14.4+:
    /// uses `.cpuAndNeuralEngine` (15 s) on modern ANE devices and `.cpuOnly` on 0%-ANE devices (e.g. A13).
    case mainAppAutomatic
    /// Explicitly uses `.cpuAndNeuralEngine` with 15 s windows (Mac M-series, iPhone A14+ main app).
    case mainAppANE
    /// Production iOS keyboard extension envelope: resident 5 s `.cpuOnly` models (~56.3 MiB peak `phys_footprint`).
    case keyboardResident5s
    /// Explicit `.cpuOnly` with 15 s windows (background execution or legacy 4 GB devices).
    case cpuOnly15s
}

/// Structured transcription result returned by both Kirinki-110M and Kirinki-Global transcribers.
public struct KirinkiTranscription: Codable, Sendable {
    public let text: String
    public let rawText: String
    public let language: String
    public let mode: String
    public let audioDurationSeconds: Double
    public let totalLatencyMs: Double
    public let numChunks: Int

    public var rtfx: Double {
        guard totalLatencyMs > 0 else { return 0 }
        return (audioDurationSeconds * 1000.0) / totalLatencyMs
    }

    public init(
        text: String,
        rawText: String,
        language: String,
        mode: String,
        audioDurationSeconds: Double,
        totalLatencyMs: Double,
        numChunks: Int
    ) {
        self.text = text
        self.rawText = rawText
        self.language = language
        self.mode = mode
        self.audioDurationSeconds = audioDurationSeconds
        self.totalLatencyMs = totalLatencyMs
        self.numChunks = numChunks
    }
}
