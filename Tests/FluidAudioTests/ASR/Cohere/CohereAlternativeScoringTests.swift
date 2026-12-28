import Foundation
import XCTest
import os

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CohereAlternativeScoringTests: XCTestCase {
    func testOverlapOnlyMapsSurvivingTokens() {
        func window(_ ids: [Int]) -> CoherePipeline.WindowOutput {
            .init(
                result: .init(
                    text: "", tokenIds: ids, encoderSeconds: 0, decoderSeconds: 0, totalSeconds: 0, cappedWindows: 0),
                timedWordTokenRanges: [])
        }
        let windows = [
            (0..<560_000, window([1, 2, 3, 4, 5, 6, 90])),
            (480_000..<800_000, window([91, 3, 4, 5, 6, 7, 8])),
        ]
        let stitched = CoherePipeline.stitchWindows(windows, vocabulary: [:], mapTokens: true)
        XCTAssertEqual(stitched.tokens, Array(1...8))
        XCTAssertEqual(stitched.slices.map(\.sampleRange), windows.map { $0.0 })
        XCTAssertEqual(stitched.slices.map(\.windowRange), [0..<6, 5..<7])
        XCTAssertEqual(stitched.slices.map(\.transcriptRange), [0..<6, 6..<8])
        XCTAssertTrue(CoherePipeline.stitchWindows(windows, vocabulary: [:]).slices.isEmpty)

        // The third seam drops the entire second slice and trims the first.
        let third = (720_000..<960_000, window([1, 2, 3, 4, 9]))
        let revised = CoherePipeline.stitchWindows(windows + [third], vocabulary: [:], mapTokens: true)
        XCTAssertEqual(revised.tokens, [1, 2, 3, 4, 9])
        XCTAssertEqual(revised.slices.map(\.sampleRange), [windows[0].0, third.0])
        XCTAssertEqual(revised.slices.map(\.windowRange), [0..<4, 4..<5])
        XCTAssertEqual(revised.slices.map(\.transcriptRange), [0..<4, 4..<5])
    }

    func testTokenScoringInputValidation() async throws {
        let models = try await loadModels()
        let audio = try speech("03-diff-explanation-16.9s.wav")
        let pipeline = CoherePipeline()
        let empty = try await pipeline.tokenLogProbabilities(audio: audio, sequences: [[], []], models: models)
        XCTAssertEqual(empty, [[], []])

        let token = CohereAsrConfig.SpecialTokens.eosToken
        let prompt = try models.model.promptSequence(language: .english)
        let tooLong = [Int](repeating: token, count: models.cacheLength - prompt.count + 2)
        for (samples, ids) in [(audio, [-1]), (audio, tooLong), ([], [token])] {
            do {
                _ = try await pipeline.tokenLogProbabilities(audio: samples, sequences: [ids], models: models)
                XCTFail("Expected invalidInput for \(samples.count) samples and \(ids.count) tokens")
            } catch CohereAsrError.invalidInput {}
        }
    }

    func testGainsMatchStandaloneScoring() async throws {
        let models = try await loadModels()
        let audio = try speech("03-diff-explanation-16.9s.wav")
        let pipeline = CoherePipeline()
        let plain = try await pipeline.transcribe(audio: audio, models: models)
        let ids = plain.tokenIds
        guard ids.count > 12 else { return XCTFail("Expected a complete speech window") }
        let last = ids.count - 1
        let different = try XCTUnwrap(ids.first { $0 != ids[5] })
        let requests: [CoherePipeline.TokenAlternative] = [
            .init(range: 3..<5, tokens: [ids[6], ids[7]], followingTokenCount: 3),
            // After two shared tokens, branch away from the original following token and continue both paths.
            .init(range: 3..<5, tokens: [ids[6], ids[7], different], followingTokenCount: 3),
            .init(range: 0..<1, tokens: [ids[1]], followingTokenCount: 2),
            .init(range: 3..<5, tokens: [ids[6], ids[8], ids[9]], followingTokenCount: 3),
            .init(range: last..<ids.count, tokens: [ids[1]], followingTokenCount: 2),
            .init(range: 1..<2, tokens: [ids[1]], followingTokenCount: 5),
        ]
        let variants = requests.map { request -> [Int] in
            let end = request.range.upperBound
            return Array(ids.prefix(request.range.lowerBound)) + request.tokens
                + ids.dropFirst(end).prefix(request.followingTokenCount)
        }
        let scores = try await pipeline.tokenLogProbabilities(audio: audio, sequences: [ids] + variants, models: models)
        let received = expectation(description: "Fresh window scored")
        let scoring = CoherePipeline.AlternativeScoring(
            alternatives: { samples, tokens in
                XCTAssertEqual(samples, audio.indices)
                XCTAssertEqual(tokens, ids)
                return requests
            },
            receive: { _, _, alternatives, gains in
                XCTAssertEqual(gains.count, requests.count)
                for (i, request) in alternatives.enumerated() {
                    let start = request.range.lowerBound
                    let end = min(ids.count, request.range.upperBound + request.followingTokenCount)
                    let original = scores[0][start..<end].reduce(0.0) { $0 + Double($1) }
                    let variant = scores[i + 1][start...].reduce(0.0) { $0 + Double($1) }
                    XCTAssertEqual(try XCTUnwrap(gains[i]), variant - original, accuracy: 1e-4)
                }
                XCTAssertEqual(try XCTUnwrap(gains.last ?? nil), 0, accuracy: 1e-4)
                received.fulfill()
            })
        let checked = try await pipeline.transcribe(audio: audio, models: models, scoring: scoring)
        XCTAssertEqual(checked.tokenIds, ids)
        XCTAssertEqual(checked.text, plain.text)
        XCTAssertEqual(checked.wordTimings?.map(\.startTime), plain.wordTimings?.map(\.startTime))
        await fulfillment(of: [received], timeout: 1)
    }

    func testCachedScoresMatchReplayAcrossThresholds() async throws {
        let models = try await loadModels()
        let audio = try speech("03-diff-explanation-16.9s.wav")
        let pipeline = CoherePipeline()
        let plain = try await pipeline.transcribe(audio: audio, models: models)
        let ids = plain.tokenIds
        var candidates: [CoherePipeline.TokenAlternative] = []
        for i in ids.indices {
            for (j, token) in ids.prefix(16).enumerated() {
                candidates.append(
                    .init(
                        range: i..<(i + 1), tokens: [token], followingTokenCount: j == 0 ? 2 : 0,
                        minimumGain: j.isMultiple(of: 2) ? -8 : -4))
            }
        }
        let requests = candidates
        XCTAssertGreaterThan(requests.count, 500)
        func gains(_ capacity: Int) async throws -> [Double?] {
            let result = OSAllocatedUnfairLock(initialState: [Double?]())
            let scoring = CoherePipeline.AlternativeScoring(
                tokenCacheCapacity: capacity,
                alternatives: { _, tokens in
                    XCTAssertEqual(tokens, ids)
                    return requests
                },
                receive: { _, _, _, values in result.withLock { $0 = values } })
            let decoded = try await pipeline.transcribe(audio: audio, models: models, scoring: scoring)
            XCTAssertEqual(decoded.tokenIds, ids)
            XCTAssertEqual(decoded.text, plain.text)
            let values = result.withLock { $0 }
            XCTAssertEqual(values.count, requests.count)
            return values
        }

        let reference = try await gains(0)
        XCTAssertTrue(reference.contains(nil))
        XCTAssertTrue(reference.contains { $0 != nil })
        for capacity in [1, 8, 64] {
            let cached = try await gains(capacity)
            for (actual, expected) in zip(cached, reference) {
                if let expected {
                    XCTAssertEqual(try XCTUnwrap(actual), expected, accuracy: 1e-4)
                } else {
                    XCTAssertNil(actual)
                }
            }
        }
    }

    func testConcurrentWindowsAndReuse() async throws {
        let models = try await loadModels()
        let audio = try speech("01-validation-request-21.4s.wav") + speech("02-release-readiness-19.8s.wav")
        let pipeline = CoherePipeline()
        let reuse = CohereWindowReuseContext()
        let fresh = expectation(description: "Two fresh windows")
        fresh.expectedFulfillmentCount = 2
        let mapped = expectation(description: "Both calls include token mappings")
        mapped.expectedFulfillmentCount = 2
        let scoring = CoherePipeline.AlternativeScoring(
            alternatives: { _, _ in
                fresh.fulfill()
                return []
            },
            receive: { _, _, _, gains in XCTAssertTrue(gains.isEmpty) },
            didStitch: { slices in
                XCTAssertEqual(slices.map(\.sampleRange), [0..<560_000, 480_000..<audio.count])
                mapped.fulfill()
            })
        let first = try await pipeline.transcribeLong(
            audio: audio, models: models, maxConcurrency: 2, reuse: reuse, scoring: scoring)
        let again = try await pipeline.transcribeLong(audio: audio, models: models, reuse: reuse, scoring: scoring)
        XCTAssertEqual(first.tokenIds, again.tokenIds)
        XCTAssertEqual(again.decoderSeconds, 0)
        await fulfillment(of: [fresh, mapped], timeout: 1)
    }

    func testUnfilteredDecodeAndCallbackFailures() async throws {
        let models = try await loadModels()
        let audio = try speech("03-diff-explanation-16.9s.wav")
        let pipeline = CoherePipeline()
        func decode(_ scoring: CoherePipeline.AlternativeScoring?) async throws -> CoherePipeline.TranscriptionResult {
            try await pipeline.transcribe(
                audio: audio, models: models, maxNewTokens: 10, repetitionPenalty: 1, noRepeatNgram: 0, scoring: scoring
            )
        }
        let plain = try await decode(nil)
        let empty = try await decode(.init(alternatives: { _, _ in [] }, receive: { _, _, _, _ in }))
        XCTAssertEqual(plain.tokenIds, empty.tokenIds)
        XCTAssertEqual(plain.text, empty.text)
        XCTAssertEqual(plain.wordTimings?.map(\.endTime), empty.wordTimings?.map(\.endTime))

        enum Failure: Error { case planning }
        do {
            _ = try await decode(
                .init(
                    alternatives: { _, _ in throw Failure.planning },
                    receive: { _, _, _, _ in XCTFail("No scores after a planning error") }))
            XCTFail("Expected planning error")
        } catch Failure.planning {}

        let cancelled = Task {
            try await pipeline.transcribe(
                audio: audio, models: models, maxNewTokens: 10,
                scoring: .init(
                    alternatives: { _, ids in
                        let first = try XCTUnwrap(ids.first)
                        withUnsafeCurrentTask { $0?.cancel() }
                        return [.init(range: 0..<1, tokens: [first])]
                    },
                    receive: { _, _, _, _ in XCTFail("No scores after cancellation") }))
        }
        do {
            _ = try await cancelled.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {}
    }

    private func loadModels() async throws -> CoherePipeline.LoadedModels {
        guard let name = ProcessInfo.processInfo.environment["FLUIDAUDIO_COHERE_SCORING_MODEL"],
            let model = CohereAsrConfig.Model(rawValue: name)
        else { throw XCTSkip("Set FLUIDAUDIO_COHERE_SCORING_MODEL to a locally installed model, e.g. 2.0-nano") }
        let directory = MLModelConfigurationUtils.defaultModelsDirectory(for: model.repo)
        return try await CoherePipeline.loadModels(
            encoderDir: directory, decoderDir: directory, vocabDir: directory, model: model)
    }

    private func speech(_ name: String) throws -> [Float] {
        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil)
                ?? Bundle.module.url(forResource: name, withExtension: nil))
        return try AudioConverter().resampleAudioFile(url)
    }
}
