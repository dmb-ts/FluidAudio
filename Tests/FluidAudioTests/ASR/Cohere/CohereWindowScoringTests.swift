import XCTest

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CohereWindowScoringTests: XCTestCase {
    typealias Alternative = CoherePipeline.TokenAlternative

    func testReplaysOncePerStartAndSharedPrefixInReverseWindowOrder() throws {
        let alternatives = [
            Alternative(range: 0..<1, tokens: [3], followingTokenCount: 1, minimumGain: -.infinity),
            Alternative(range: 2..<3, tokens: [2], followingTokenCount: .max, minimumGain: -.infinity),
            Alternative(range: 0..<2, tokens: [3, 1], followingTokenCount: 0, minimumGain: -.infinity),
        ]
        var positions: [Int] = []
        var inputs: [Int] = []
        let gains = try CoherePipeline.scoreAlternatives(
            alternatives, tokens: [1, 2, 3], original: [-1, -2, -3],
            prompt: [7, 4], cacheLength: 4, vocabulary: [1: "A", 2: "B", 3: "C"]
        ) { position, token in
            positions.append(position)
            inputs.append(token)
            return [-4, -1, -2, -3]
        }
        XCTAssertEqual(positions, [3, 1, 2])
        XCTAssertEqual(inputs, [2, 4, 3])
        XCTAssertEqual(gains, [-2, 1, -1])
    }

    func testPrunesAtLimitAndSkipsSequencesBeyondCacheCapacity() throws {
        let alternatives = [
            Alternative(range: 0..<1, tokens: [3, 1], minimumGain: -2),
            Alternative(range: 0..<1, tokens: [2, 1], minimumGain: -3),
            Alternative(range: 0..<1, tokens: [1, 2, 3]),
            Alternative(range: 0..<1, tokens: [1, 2], followingTokenCount: 1),
            Alternative(range: 0..<1, tokens: [2, 1], minimumGain: -2),
        ]
        var inputs: [Int] = []
        let gains = try CoherePipeline.scoreAlternatives(
            alternatives, tokens: [1, 2], original: [-1, -2],
            prompt: [7, 4], cacheLength: 3, vocabulary: [1: "A", 2: "B", 3: "C"]
        ) { _, token in
            inputs.append(token)
            return [-4, -1, -2, -3]
        }
        XCTAssertEqual(inputs, [4, 2])
        XCTAssertEqual(gains, [nil, -2, nil, nil, nil])
    }

    func testCachedFirstTokenAndBoundSkipReplayUnlessAnotherCandidateNeedsIt() throws {
        var cache = CohereTokenCache(capacity: 2, steps: 1)
        let row: [Float] = [-10, -1, -3, -9]
        cache.append(row)
        func score(_ limit: Double, steps: inout [Int]) throws -> [Double?] {
            try CoherePipeline.scoreAlternatives(
                [
                    .init(range: 0..<1, tokens: [1, 2]),
                    .init(range: 0..<1, tokens: [2]),
                    .init(range: 0..<1, tokens: [3], minimumGain: limit),
                    .init(range: 0..<1, tokens: [0], minimumGain: -2),
                ], tokens: [1], original: [-1], prompt: [7, 4], cacheLength: 4,
                vocabulary: [0: "A", 1: "B", 2: "C", 3: "D"], cache: cache
            ) { position, _ in
                steps.append(position)
                return row
            }
        }
        var steps: [Int] = []
        XCTAssertEqual(try score(-2, steps: &steps), [-3, -2, nil, nil])
        XCTAssertEqual(steps, [2])
        steps.removeAll()
        XCTAssertEqual(try score(-9, steps: &steps), [-3, -2, -8, nil])
        XCTAssertEqual(steps, [1, 2])
    }

    func testInvalidRequestsFailBeforeReplayingAnyTokens() {
        let invalid = [
            Alternative(range: -1..<1, tokens: [1]),
            Alternative(range: 0..<0, tokens: [1]),
            Alternative(range: 0..<2, tokens: [1]),
            Alternative(range: 0..<1, tokens: []),
            Alternative(range: 0..<1, tokens: [-1]),
            Alternative(range: 0..<1, tokens: [1], followingTokenCount: -1),
            Alternative(range: 0..<1, tokens: [1], minimumGain: .nan),
        ]
        for alternative in invalid {
            XCTAssertThrowsError(
                try CoherePipeline.scoreAlternatives(
                    [alternative], tokens: [1], original: [-1],
                    prompt: [7, 4], cacheLength: 3, vocabulary: [1: "A"]
                ) { _, _ in
                    XCTFail("An invalid alternative must not run a decoder step")
                    return []
                }
            ) { error in
                guard case CohereAsrError.invalidInput = error else { return XCTFail("Unexpected error: \(error)") }
            }
        }
    }
}
