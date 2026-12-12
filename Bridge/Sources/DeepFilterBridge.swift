import Foundation
import DeepFilterNetMLX

@objc(MKDeepFilterModel)
public final class DeepFilterModel: NSObject {
    private let isolator: DeepFilterNetModel

    @objc(loadAtURL:error:)
    public static func load(at url: URL) throws -> DeepFilterModel {
        try DeepFilterModel(url)
    }

    private init(_ url: URL) throws {
        isolator = try DeepFilterNetModel.fromLocal(url.deletingLastPathComponent())
        super.init()
        isolator.configurePerformance(.throughput)
        let warmup = isolator.createStreamer()
        for _ in 0..<12 {
            _ = try warmup.processChunk(Array(repeating: 0.001, count: 960))
        }
    }

    @objc(makeSessionAndReturnError:)
    public func makeSession() throws -> DeepFilterSession {
        DeepFilterSession(isolator.createStreamer())
    }
}

@objc(MKDeepFilterSession)
public final class DeepFilterSession: NSObject {
    private let stream: DeepFilterNetModel.DeepFilterNetStreamer

    fileprivate init(_ stream: DeepFilterNetModel.DeepFilterNetStreamer) {
        self.stream = stream
    }

    @objc(pushStereo:error:)
    public func pushStereo(_ pcm: Data) throws -> Data {
        let mono: [Float] = pcm.withUnsafeBytes { bytes in
            let samples = bytes.bindMemory(to: Float.self)
            return stride(from: 0, to: samples.count - 1, by: 2).map {
                (samples[$0] + samples[$0 + 1]) * 0.5
            }
        }
        let output = try stream.processChunk(mono)
        var stereo = [Float]()
        stereo.reserveCapacity(output.count * 2)
        for sample in output {
            guard sample.isFinite else { throw CocoaError(.coderInvalidValue) }
            stereo.append(sample)
            stereo.append(sample)
        }
        return stereo.withUnsafeBytes { Data($0) }
    }
}
