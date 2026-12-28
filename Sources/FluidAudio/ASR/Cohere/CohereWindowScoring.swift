@available(macOS 14, iOS 17, *)
extension CoherePipeline {
    /// Replay a start only if its cached first-token scores cannot settle all requests.
    /// The caller supplies the same decoder step used during transcription, with later slots masked.
    static func scoreAlternatives(
        _ alternatives: [TokenAlternative], tokens: [Int], original: [Float],
        prompt: [Int], cacheLength: Int, vocabulary: [Int: String], cache: CohereTokenCache? = nil,
        predict: (_ position: Int, _ token: Int) throws -> [Float]
    ) throws -> [Double?] {
        struct Path {
            let index: Int
            let sequence: [Int]
            let baseline: Double
        }
        struct Branch {
            let depth: Int
            let input: Int
            let sum: Double
            let paths: [Path]
        }

        var gains = [Double?](repeating: nil, count: alternatives.count)
        var starts: [Int: [Path]] = [:]
        for (index, alternative) in alternatives.enumerated() {
            try Task.checkCancellation()
            let range = alternative.range
            guard !range.isEmpty, range.lowerBound >= 0, range.upperBound <= tokens.count,
                !alternative.tokens.isEmpty, alternative.followingTokenCount >= 0, !alternative.minimumGain.isNaN
            else { throw CohereAsrError.invalidInput("Invalid token alternative at index \(index)") }
            if let unknown = alternative.tokens.first(where: { vocabulary[$0] == nil }) {
                throw CohereAsrError.invalidInput("Token id \(unknown) is not in the vocabulary")
            }

            let following = min(alternative.followingTokenCount, tokens.count - range.upperBound)
            let capacity = cacheLength - prompt.count + 1 - range.lowerBound
            guard alternative.tokens.count <= capacity - following else { continue }
            let end = range.upperBound + following
            let path = Path(
                index: index, sequence: alternative.tokens + tokens[range.upperBound..<end],
                baseline: original[range.lowerBound..<end].reduce(0.0) { $0 + Double($1) })
            starts[range.lowerBound, default: []].append(path)
        }

        // Later starts go first. Within a start, depth-first traversal preserves every shared
        // prefix in the cache. Only pending paths survive each step, never a stack of logits.
        for (start, paths) in starts.sorted(by: { $0.key > $1.key }) {
            let input = start == 0 ? prompt[prompt.count - 1] : tokens[start - 1]
            var pending = [Branch(depth: 0, input: input, sum: 0, paths: paths)]
            while let branch = pending.popLast() {
                let depth = branch.depth
                var row: [Float]?
                for (token, group) in Dictionary(grouping: branch.paths, by: { $0.sequence[depth] }) {
                    let value: Float
                    if depth == 0, row == nil, let hit = cache?.lookup(step: start, token: token),
                        hit.exact
                            || group.allSatisfy({
                                Double(hit.value) - $0.baseline <= alternatives[$0.index].minimumGain
                            })
                    {
                        // A bound can eliminate a group, but must never contribute to a score.
                        guard hit.exact else { continue }
                        value = hit.value
                    } else {
                        // The first unresolved group pays for one prediction shared by all remaining groups.
                        if row == nil { row = try predict(prompt.count - 1 + start + depth, branch.input) }
                        guard let row, row.indices.contains(token) else {
                            throw CohereAsrError.decodingFailed("Token id outside the decoder logits")
                        }
                        value = row[token]
                    }
                    let sum = branch.sum + Double(value)
                    var continuing: [Path] = []
                    for path in group {
                        // Remaining log probabilities cannot increase this upper bound.
                        let gain = sum - path.baseline
                        guard gain > alternatives[path.index].minimumGain else { continue }
                        if depth + 1 == path.sequence.count {
                            gains[path.index] = gain
                        } else {
                            continuing.append(path)
                        }
                    }
                    if !continuing.isEmpty {
                        pending.append(Branch(depth: depth + 1, input: token, sum: sum, paths: continuing))
                    }
                }
            }
        }
        return gains
    }
}
