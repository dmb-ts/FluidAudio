@available(macOS 14, iOS 17, *)
extension CoherePipeline {
    /// A replacement in one decoded window, before overlap removal.
    public struct TokenAlternative: Sendable {
        /// Nonempty range in the window's token IDs.
        public let range: Range<Int>
        /// Nonempty replacement from the model's vocabulary.
        public let tokens: [Int]
        /// Compare this many subsequent original tokens on both paths, up to the window end.
        public let followingTokenCount: Int
        /// Only gains strictly above this value are returned.
        public let minimumGain: Double

        /// Invalid ranges, unknown IDs, negative context lengths and NaN limits throw during scoring.
        public init(
            range: Range<Int>, tokens: [Int], followingTokenCount: Int = 0, minimumGain: Double = -.infinity
        ) {
            self.range = range
            self.tokens = tokens
            self.followingTokenCount = followingTokenCount
            self.minimumGain = minimumGain
        }
    }

    /// The contiguous portion of a window that contributed tokens to the final transcription.
    public struct WindowSlice: Sendable {
        /// Audio samples in the input recording at 16 kHz.
        public let sampleRange: Range<Int>
        /// Retained token indices in the original window.
        public let windowRange: Range<Int>
        /// The corresponding indices in the final token IDs.
        public let transcriptRange: Range<Int>
    }

    /// Optional synchronous callbacks for comparing token replacements during transcription.
    /// Different windows can call concurrently. A thrown error aborts transcription, but earlier
    /// windows may already have delivered scores. Reuse hits skip both scoring callbacks.
    public struct AlternativeScoring: Sendable {
        let tokenCacheCapacity: Int
        let alternatives: @Sendable (Range<Int>, [Int]) throws -> [TokenAlternative]
        let receive: @Sendable (Range<Int>, [Int], [TokenAlternative], [Double?]) throws -> Void
        let didStitch: (@Sendable ([WindowSlice]) -> Void)?

        /// - Parameters:
        ///   - tokenCacheCapacity: Maximum probability entries to retain per emitted token.
        ///     Nonpositive values disable retention. Larger values can reduce decoder replay.
        ///     Each concurrent window uses its own temporary storage. Scores are unchanged.
        ///   - alternatives: Given a fresh window's sample range and token IDs, return replacements to compare.
        ///   - receive: The same range and IDs, the requested replacements, and gains in request order.
        ///     Gain is the replacement's summed natural log probability minus the original's, including
        ///     the requested following tokens and ignoring decoding penalties. A nil entry means the
        ///     gain did not exceed the limit or the sequence exceeded decoder capacity.
        ///   - didStitch: Final token mapping, including reused windows. Empty contributions are omitted.
        public init(
            tokenCacheCapacity: Int = 0,
            alternatives: @escaping @Sendable (Range<Int>, [Int]) throws -> [TokenAlternative],
            receive: @escaping @Sendable (Range<Int>, [Int], [TokenAlternative], [Double?]) throws -> Void,
            didStitch: (@Sendable ([WindowSlice]) -> Void)? = nil
        ) {
            self.tokenCacheCapacity = max(0, tokenCacheCapacity)
            self.alternatives = alternatives
            self.receive = receive
            self.didStitch = didStitch
        }

        func singleWindow(samples: Range<Int>, tokens: Range<Int>) {
            didStitch?(
                tokens.isEmpty ? [] : [.init(sampleRange: samples, windowRange: tokens, transcriptRange: tokens)])
        }
    }

    struct WindowScoring: Sendable {
        let callbacks: AlternativeScoring
        let sampleRange: Range<Int>
        let vocabulary: [Int: String]

        func alternatives(_ tokens: [Int]) throws -> [TokenAlternative] {
            try callbacks.alternatives(sampleRange, tokens)
        }

        func receive(_ tokens: [Int], _ alternatives: [TokenAlternative], _ gains: [Double?]) throws {
            try callbacks.receive(sampleRange, tokens, alternatives, gains)
        }
    }
}
