import Accelerate
import Foundation

public enum AudioLoadError: Error, LocalizedError {
    case wavTooShort
    case fftSetupFailed

    public var errorDescription: String? {
        switch self {
        case .wavTooShort: return "WAV file is shorter than 44-byte RIFF header"
        case .fftSetupFailed: return "Accelerate vDSP_create_fftsetup failed"
        }
    }
}

/// Pure-Swift + Accelerate exact 16 kHz Slaney 128-mel STFT frontend for Kirinki-Global.
///
/// Computes the Slaney mel filterbank analytically at init (zero external binary filter assets),
/// matching `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney")`.
public final class SlaneyMelFrontend {
    public let sampleRate = 16_000
    public let nFFT = 512
    public let halfFFT = 256
    public let nFreqBins = 257
    public let hopLength = 160
    public let winLength = 400
    public let nMels = 128
    public let preemphasis: Float = 0.97
    public let logZeroGuard: Float = powf(2.0, -24.0)
    public let normEps: Float = 1e-5

    private let fftSetup: FFTSetup
    private let hannWindow: [Float]
    public let melFilters: [Float] // [128, 257] row-major

    public init() throws {
        self.melFilters = SlaneyMelFrontend.buildSlaneyMelFilterbank(
            numFrequencyBins: 257,
            numMelFilters: 128,
            minFrequency: 0.0,
            maxFrequency: 8000.0,
            samplingRate: 16_000.0
        )
        guard let setup = vDSP_create_fftsetup(vDSP_Length(9), FFTRadix(kFFTRadix2)) else {
            throw AudioLoadError.fftSetupFailed
        }
        self.fftSetup = setup

        // periodic=False symmetric Hann window of length 400
        var w = [Float](repeating: 0, count: 400)
        for n in 0..<400 {
            w[n] = 0.5 * (1.0 - cosf(2.0 * Float.pi * Float(n) / 399.0))
        }
        self.hannWindow = w
    }

    deinit {
        vDSP_destroy_fftsetup(fftSetup)
    }

    private static func hzToMelSlaney(_ freq: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp // 15.0
        let logstep = log(6.4) / 27.0
        if freq >= minLogHz {
            return minLogMel + log(freq / minLogHz) / logstep
        }
        return freq / fSp
    }

    private static func melToHzSlaney(_ mel: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp // 15.0
        let logstep = log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHz * exp(logstep * (mel - minLogMel))
        }
        return fSp * mel
    }

    /// Constructs the exact Slaney-scaled, Slaney-area-normalized mel filterbank `[nMels, nFreqBins]` row-major.
    public static func buildSlaneyMelFilterbank(
        numFrequencyBins: Int = 257,
        numMelFilters: Int = 128,
        minFrequency: Double = 0.0,
        maxFrequency: Double = 8000.0,
        samplingRate: Double = 16_000.0
    ) -> [Float] {
        var fftFreqs = [Double](repeating: 0, count: numFrequencyBins)
        let maxFft = samplingRate / 2.0
        let binDenom = Double(max(numFrequencyBins - 1, 1))
        for b in 0..<numFrequencyBins {
            fftFreqs[b] = maxFft * Double(b) / binDenom
        }

        let melMin = hzToMelSlaney(minFrequency)
        let melMax = hzToMelSlaney(maxFrequency)
        let edgeCount = numMelFilters + 2
        var hzEdges = [Double](repeating: 0, count: edgeCount)
        let edgeDenom = Double(edgeCount - 1)
        for i in 0..<edgeCount {
            let m = melMin + (melMax - melMin) * Double(i) / edgeDenom
            hzEdges[i] = melToHzSlaney(m)
        }

        var filters = [Float](repeating: 0, count: numMelFilters * numFrequencyBins)
        for m in 0..<numMelFilters {
            let fLeft = hzEdges[m]
            let fCenter = hzEdges[m + 1]
            let fRight = hzEdges[m + 2]
            let enorm = 2.0 / (fRight - fLeft)
            let leftSpan = fCenter - fLeft
            let rightSpan = fRight - fCenter
            let rowOff = m * numFrequencyBins
            for b in 0..<numFrequencyBins {
                let f = fftFreqs[b]
                let down = (f - fLeft) / leftSpan
                let up = (fRight - f) / rightSpan
                let tri = max(0.0, min(down, up))
                filters[rowOff + b] = Float(tri * enorm)
            }
        }
        return filters
    }

    /// Loads a 16 kHz, 16-bit PCM mono WAV file as Float32 samples in `[-1, 1]`.
    public static func loadWavPCM16Mono16k(url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count >= 44 else {
            throw AudioLoadError.wavTooShort
        }
        var offset = 12
        var dataStart = 44
        var dataSize = data.count - 44
        while offset + 8 <= data.count {
            let tag = String(decoding: data[offset..<(offset + 4)], as: UTF8.self)
            let chunkSize = Int(data[offset + 4])
                | (Int(data[offset + 5]) << 8)
                | (Int(data[offset + 6]) << 16)
                | (Int(data[offset + 7]) << 24)
            if tag == "data" {
                dataStart = offset + 8
                dataSize = min(chunkSize, data.count - dataStart)
                break
            }
            offset += 8 + chunkSize + (chunkSize & 1)
        }
        let nSamples = dataSize / 2
        var out = [Float](repeating: 0, count: nSamples)
        data.withUnsafeBytes { raw in
            let p = raw.baseAddress!.advanced(by: dataStart).assumingMemoryBound(to: Int16.self)
            let scale: Float = 1.0 / 32768.0
            for i in 0..<nSamples {
                out[i] = Float(Int16(littleEndian: p[i])) * scale
            }
        }
        return out
    }

    /// Extracts normalized log-mel features `[T_mel, 128]` row-major alongside `tMel` and valid `featLen`.
    public func extract(samples: [Float]) -> (mel: [Float], tMel: Int, featLen: Int) {
        let n = samples.count
        let pad = nFFT / 2 // 256
        var padded = [Float](repeating: 0, count: n + 2 * pad)
        if n > 0 {
            padded[pad] = samples[0]
            for i in 1..<n {
                padded[pad + i] = samples[i] - preemphasis * samples[i - 1]
            }
        }

        let tMel = 1 + (padded.count - nFFT) / hopLength
        let featLen = min(tMel, n / hopLength)

        var powerAll = [Float](repeating: 0, count: nFreqBins * tMel) // [257, T_mel]
        var frameBuf = [Float](repeating: 0, count: nFFT)
        var realp = [Float](repeating: 0, count: halfFFT)
        var imagp = [Float](repeating: 0, count: halfFFT)
        let winPad = (nFFT - winLength) / 2 // 56

        for t in 0..<tMel {
            let start = t * hopLength
            for i in 0..<nFFT { frameBuf[i] = 0 }
            for i in 0..<winLength {
                frameBuf[winPad + i] = padded[start + winPad + i] * hannWindow[i]
            }
            realp.withUnsafeMutableBufferPointer { rBuf in
                imagp.withUnsafeMutableBufferPointer { iBuf in
                    var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                    frameBuf.withUnsafeBytes { raw in
                        let cPtr = raw.bindMemory(to: DSPComplex.self).baseAddress!
                        vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(halfFFT))
                    }
                    vDSP_fft_zrip(fftSetup, &split, 1, vDSP_Length(9), FFTDirection(kFFTDirection_Forward))
                    let dc = rBuf[0] * 0.5
                    let nyq = iBuf[0] * 0.5
                    powerAll[0 * tMel + t] = dc * dc
                    for k in 1..<halfFFT {
                        let re = rBuf[k] * 0.5
                        let im = iBuf[k] * 0.5
                        powerAll[k * tMel + t] = re * re + im * im
                    }
                    powerAll[halfFFT * tMel + t] = nyq * nyq
                }
            }
        }

        var melRaw = [Float](repeating: 0, count: nMels * tMel)
        vDSP_mmul(
            melFilters, 1,
            powerAll, 1,
            &melRaw, 1,
            vDSP_Length(nMels),
            vDSP_Length(tMel),
            vDSP_Length(nFreqBins)
        )

        var melOut = [Float](repeating: 0, count: tMel * nMels)
        let denomMean = Double(max(featLen, 1))
        let denomVar = Double(max(featLen - 1, 1))
        for f in 0..<nMels {
            let rowOff = f * tMel
            var sum: Double = 0
            for t in 0..<featLen {
                let lv = logf(melRaw[rowOff + t] + logZeroGuard)
                melRaw[rowOff + t] = lv
                sum += Double(lv)
            }
            let mean = Float(sum / denomMean)
            var vsum: Double = 0
            for t in 0..<featLen {
                let d = Double(melRaw[rowOff + t] - mean)
                vsum += d * d
            }
            let std = sqrtf(Float(vsum / denomVar))
            let invStd = 1.0 / (std + normEps)
            for t in 0..<featLen {
                melOut[t * nMels + f] = (melRaw[rowOff + t] - mean) * invStd
            }
        }
        return (melOut, tMel, featLen)
    }
}
