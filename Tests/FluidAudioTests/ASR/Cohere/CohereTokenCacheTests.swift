import XCTest

@testable import FluidAudio

final class CohereTokenCacheTests: XCTestCase {
    func testTopKReportsExactHitsAndBoundsMissesByTheSmallestHit() throws {
        let rows: [[Float]] = [[-8, -9, -5, -2, -3, -1], [-1, -3, -2, -1, -1, -1]]
        for k in 1...rows[0].count {
            var cache = CohereTokenCache(capacity: k, steps: rows.count)
            for row in rows { cache.append(row) }
            for (step, row) in rows.enumerated() {
                let cutoff = row.sorted(by: >)[k - 1]
                var hits = 0
                for token in row.indices {
                    let result = try XCTUnwrap(cache.lookup(step: step, token: token))
                    if result.exact { hits += 1 }
                    XCTAssertEqual(result.value, result.exact ? row[token] : cutoff)
                    XCTAssertGreaterThanOrEqual(result.value, row[token])
                }
                XCTAssertEqual(hits, k)
            }
        }
    }

    func testBucketMaximaBoundOnlyTheirOwnTokens() throws {
        var cache = CohereTokenCache(capacity: 3, steps: 1, strategy: .buckets)
        let row: [Float] = [-8, -4, -5, -2, -3, -5, -7]
        cache.append(row)
        let maxima: [Float] = [-2, -3, -5]
        for token in row.indices {
            let result = try XCTUnwrap(cache.lookup(step: 0, token: token))
            XCTAssertEqual(result.value, maxima[token % 3])
            XCTAssertEqual(result.exact, [2, 3, 4].contains(token))
        }
    }

    func testUnexpectedRowWidthDoesNotShiftLaterScores() {
        var cache = CohereTokenCache(capacity: 1, steps: 3)
        cache.append([-4, -1])
        cache.append([-3])
        cache.append([-1, -4])
        XCTAssertNil(cache.lookup(step: 1, token: 0))
        XCTAssertNil(cache.lookup(step: 2, token: 0))
    }

    func testLimitsAndInvalidLookups() throws {
        let row: [Float] = [-1, -3]
        for strategy in [CohereTokenCache.Strategy.topK, .buckets] {
            var empty = CohereTokenCache(capacity: 0, steps: 1, strategy: strategy)
            empty.append(row)
            XCTAssertNil(empty.lookup(step: 0, token: 0))

            var cache = CohereTokenCache(capacity: .max, steps: 1, strategy: strategy)
            XCTAssertNil(cache.lookup(step: 0, token: 0))
            cache.append(row)
            cache.append(row)
            XCTAssertNil(cache.lookup(step: -1, token: 0))
            XCTAssertNil(cache.lookup(step: 1, token: 0))
            XCTAssertNil(cache.lookup(step: .max, token: 0))
            XCTAssertNil(cache.lookup(step: 0, token: -1))
            XCTAssertNil(cache.lookup(step: 0, token: row.count))
            for token in row.indices {
                let result = try XCTUnwrap(cache.lookup(step: 0, token: token))
                XCTAssertTrue(result.exact)
                XCTAssertEqual(result.value, row[token])
            }
        }
    }
}
