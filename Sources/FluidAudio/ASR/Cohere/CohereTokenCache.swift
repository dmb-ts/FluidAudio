/// Bounded per-window log probabilities. A miss supplies an upper bound for pruning,
/// never a substitute for the token's actual score.
struct CohereTokenCache {
    enum Strategy { case topK, buckets }

    private struct Entry {
        let token: Int32
        let value: Float
    }

    private let capacity: Int
    private var steps: Int
    private let strategy: Strategy
    private var vocabulary = 0
    private var width = 0
    private var entries: [Entry] = []

    init(capacity: Int, steps: Int, strategy: Strategy = .topK) {
        self.capacity = capacity
        self.steps = steps
        self.strategy = strategy
    }

    mutating func append(_ row: [Float]) {
        guard capacity > 0, steps > 0 else { return }
        // Never shift later scores to an earlier step if a model changes its output shape.
        guard !row.isEmpty, row.count <= Int32.max, vocabulary == 0 || vocabulary == row.count else {
            steps = 0
            return
        }
        if vocabulary == 0 {
            let count = min(row.count, capacity)
            guard steps <= Int.max / MemoryLayout<Entry>.stride / count else { return }
            vocabulary = row.count
            width = count
            entries.reserveCapacity(steps * width)
        }
        let base = entries.count
        guard base < steps * width else { return }
        for token in 0..<width {
            entries.append(Entry(token: Int32(token), value: row[token]))
        }
        guard width < vocabulary else { return }
        entries.withUnsafeMutableBufferPointer { buffer in
            let slots = UnsafeMutableBufferPointer(rebasing: buffer[base...])
            switch strategy {
            case .topK:
                // The min-heap root is the tightest bound for every omitted token.
                for parent in (0..<(width / 2)).reversed() {
                    Self.siftDown(slots, from: parent)
                }
                for token in width..<vocabulary where row[token] > slots[0].value {
                    slots[0] = Entry(token: Int32(token), value: row[token])
                    Self.siftDown(slots, from: 0)
                }
            case .buckets:
                var bucket = 0
                for token in width..<vocabulary {
                    if row[token] > slots[bucket].value {
                        slots[bucket] = Entry(token: Int32(token), value: row[token])
                    }
                    bucket += 1
                    if bucket == width { bucket = 0 }
                }
            }
        }
    }

    private static func siftDown(_ slots: UnsafeMutableBufferPointer<Entry>, from start: Int) {
        let entry = slots[start]
        var parent = start
        while parent < slots.count / 2 {
            var child = 2 * parent + 1
            if child + 1 < slots.count, slots[child + 1].value < slots[child].value { child += 1 }
            guard slots[child].value < entry.value else { break }
            slots[parent] = slots[child]
            parent = child
        }
        slots[parent] = entry
    }

    func lookup(step: Int, token: Int) -> (value: Float, exact: Bool)? {
        guard width > 0, step >= 0, step < entries.count / width, token >= 0, token < vocabulary else {
            return nil
        }
        let base = step * width
        if width == vocabulary || strategy == .buckets {
            let entry = entries[base + token % width]
            return (entry.value, entry.token == token)
        }
        for index in base..<(base + width) where entries[index].token == token {
            return (entries[index].value, true)
        }
        return (entries[base].value, false)
    }
}
