import XCTest

@testable import FluidAudio

@available(macOS 14, iOS 17, *)
final class CohereTokenScoringTests: XCTestCase {

    private let prompt = [7, 4, 16]
    /// Unsorted, with an empty sequence, a duplicate, prefixes and branches at several depths.
    private let sequences = [
        [5, 6, 8, 3], [9, 2], [9], [], [5, 6], [5, 7, 8], [5, 6, 8, 3], [5, 6, 2], [5, 6, 8, 4, 1],
    ]

    func testEachTokenIsPredictedFromThePromptAndTheTokensBeforeIt() {
        let (steps, paths) = CoherePipeline.scoringSteps(prompt: prompt, sequences: sequences)

        // What the decoder attends to at each step: the slots before `position` and the one it writes.
        var cache: [Int] = []
        var attended: [[Int]] = []
        for step in steps {
            XCTAssertLessThanOrEqual(step.position, cache.count, "No step may skip a slot")
            cache = cache.prefix(step.position) + [step.token]
            attended.append(cache)
        }

        XCTAssertEqual(paths.map(\.count), sequences.map(\.count), "One step per token, in the caller's order")
        for (sequence, path) in zip(sequences, paths) {
            for (n, entry) in path.enumerated() {
                XCTAssertEqual(steps[entry.step].targets[entry.target], sequence[n])
                XCTAssertEqual(attended[entry.step], prompt + sequence.prefix(n))
            }
        }
    }

    func testSharedBeginningsAreDecodedOnceInAnyOrder() {
        // What the tokens are predicted from; the empty beginning is the end of the prompt.
        let beginnings = Set(sequences.flatMap { sequence in sequence.indices.map { Array(sequence[..<$0]) } })
        for order in [sequences, sequences.reversed(), sequences.sorted { $0.count > $1.count }] {
            let steps = CoherePipeline.scoringSteps(prompt: prompt, sequences: order).steps
            XCTAssertEqual(steps.count, prompt.count - 1 + beginnings.count)
        }
    }
}
