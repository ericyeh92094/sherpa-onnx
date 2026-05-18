//
//  TranscriptCompressor.swift
//  SherpaOnnx (SecureTalk port)
//
//  Lightweight extractive transcript compression before sending text to the
//  on-device Qwen3 summary model. This keeps long recordings inside the LLM
//  context window without depending on a remote service.
//

import Foundation

struct TranscriptCompressor {
    var maxCharacters: Int = 6_000
    var minLinesBeforeCompression: Int = 18

    func compress(_ lines: [OfflineTranscriptLine]) -> String {
        SecureTalkSummaryLog.info("transcript compression started; inputLines=\(lines.count), maxCharacters=\(maxCharacters), minLinesBeforeCompression=\(minLinesBeforeCompression)")
        let clean = cleanLines(lines)
        guard !clean.isEmpty else {
            SecureTalkSummaryLog.warning("transcript compression produced no clean lines")
            return ""
        }

        let full = render(clean)
        if full.count <= maxCharacters || clean.count < minLinesBeforeCompression {
            SecureTalkSummaryLog.info("transcript compression skipped; cleanLines=\(clean.count), chars=\(full.count)")
            return full
        }

        let target = suggestedLineCount(totalLines: clean.count, textLength: full.count)
        SecureTalkSummaryLog.info("transcript compression selecting lines; cleanLines=\(clean.count), fullChars=\(full.count), targetLines=\(target)")
        let selected = selectMeaningfulLines(clean, topK: target)
        let compact = render(selected)

        if compact.count <= maxCharacters {
            SecureTalkSummaryLog.info("transcript compression finished; selectedLines=\(selected.count), outputChars=\(compact.count)")
            return compact
        }
        SecureTalkSummaryLog.warning("transcript compression truncating output; selectedLines=\(selected.count), compactChars=\(compact.count), maxCharacters=\(maxCharacters)")
        return truncatePreservingLines(compact, maxCharacters: maxCharacters)
    }

    private struct CleanLine {
        let index: Int
        let timestamp: String
        let text: String
    }

    private func cleanLines(_ lines: [OfflineTranscriptLine]) -> [CleanLine] {
        lines.enumerated().compactMap { offset, line in
            let text = normalize(line.text)
            guard text.count >= 2 else { return nil }
            return CleanLine(index: offset, timestamp: line.timestampLabel, text: text)
        }
    }

    private func normalize(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\u{3000}", with: " ")
            .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func render(_ lines: [CleanLine]) -> String {
        lines.map { "[\($0.timestamp)] \($0.text)" }.joined(separator: "\n")
    }

    private func suggestedLineCount(totalLines: Int, textLength: Int) -> Int {
        let ratio = Double(maxCharacters) / Double(max(textLength, 1))
        let estimated = Int((Double(totalLines) * ratio * 1.2).rounded())
        return max(8, min(totalLines, estimated))
    }

    private func selectMeaningfulLines(_ lines: [CleanLine], topK: Int) -> [CleanLine] {
        guard lines.count > topK else { return lines }

        let tokenized = lines.map { tokenize($0.text) }
        let scores = calculateScores(lines: lines, tokenized: tokenized)

        let picked = scores
            .sorted { lhs, rhs in
                if lhs.score == rhs.score { return lhs.index < rhs.index }
                return lhs.score > rhs.score
            }
            .prefix(topK)
            .map { $0.index }

        let pickedSet = Set(picked)
        return lines.filter { pickedSet.contains($0.index) }
    }

    private func tokenize(_ text: String) -> [String] {
        var tokens: [String] = []
        var ascii = ""

        func flushASCII() {
            guard !ascii.isEmpty else { return }
            if ascii.count > 1 { tokens.append(ascii.lowercased()) }
            ascii.removeAll(keepingCapacity: true)
        }

        for scalar in text.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar), scalar.isASCII {
                ascii.unicodeScalars.append(scalar)
            } else {
                flushASCII()
                if isCJK(scalar) {
                    tokens.append(String(scalar))
                }
            }
        }
        flushASCII()
        return tokens.filter { !stopWords.contains($0) }
    }

    private func isCJK(_ scalar: UnicodeScalar) -> Bool {
        switch scalar.value {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0xF900...0xFAFF:
            return true
        default:
            return false
        }
    }

    private var stopWords: Set<String> {
        ["的", "了", "是", "我", "你", "他", "她", "它", "們", "在", "和", "跟", "就", "也", "都", "很", "有", "the", "and", "for", "that", "this", "with"]
    }

    private func calculateScores(
        lines: [CleanLine],
        tokenized: [[String]]
    ) -> [(index: Int, score: Double)] {
        let vectors = tfidfVectors(tokenized)
        let graphScores = textRankScores(vectors)

        return lines.enumerated().map { offset, line in
            let position = 1.0 - (Double(offset) / Double(max(lines.count - 1, 1)))
            let keyword = keywordBoost(line.text)
            let score = graphScores[offset] * 0.62 + position * 0.18 + keyword * 0.20
            return (line.index, score)
        }
    }

    private func tfidfVectors(_ tokenized: [[String]]) -> [[String: Double]] {
        var documentFrequency: [String: Int] = [:]
        for tokens in tokenized {
            for token in Set(tokens) { documentFrequency[token, default: 0] += 1 }
        }

        let documentCount = Double(max(tokenized.count, 1))
        return tokenized.map { tokens in
            var termFrequency: [String: Double] = [:]
            for token in tokens { termFrequency[token, default: 0] += 1 }
            let total = Double(max(tokens.count, 1))

            var vector: [String: Double] = [:]
            for (token, count) in termFrequency {
                let tf = count / total
                let idf = log((documentCount + 1.0) / (Double(documentFrequency[token, default: 0]) + 1.0)) + 1.0
                vector[token] = tf * idf
            }
            return vector
        }
    }

    private func textRankScores(_ vectors: [[String: Double]]) -> [Double] {
        let n = vectors.count
        guard n > 1 else { return Array(repeating: 1, count: n) }

        var weights = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for i in 0..<n {
            for j in (i + 1)..<n {
                let sim = cosine(vectors[i], vectors[j])
                weights[i][j] = sim
                weights[j][i] = sim
            }
        }

        var ranks = Array(repeating: 1.0 / Double(n), count: n)
        let damping = 0.85
        for _ in 0..<24 {
            var next = Array(repeating: (1.0 - damping) / Double(n), count: n)
            for i in 0..<n {
                let outgoing = weights[i].reduce(0, +)
                guard outgoing > 0 else { continue }
                for j in 0..<n where i != j && weights[i][j] > 0 {
                    next[j] += damping * ranks[i] * weights[i][j] / outgoing
                }
            }
            ranks = next
        }
        return ranks
    }

    private func cosine(_ a: [String: Double], _ b: [String: Double]) -> Double {
        guard !a.isEmpty && !b.isEmpty else { return 0 }
        let dot = a.reduce(0.0) { partial, item in partial + item.value * (b[item.key] ?? 0) }
        let normA = sqrt(a.values.reduce(0.0) { $0 + $1 * $1 })
        let normB = sqrt(b.values.reduce(0.0) { $0 + $1 * $1 })
        guard normA > 0 && normB > 0 else { return 0 }
        return dot / (normA * normB)
    }

    private func keywordBoost(_ text: String) -> Double {
        let keywords = ["決定", "決議", "行動", "待辦", "風險", "問題", "確認", "下週", "今天", "明天", "deadline", "action", "risk", "decision", "todo"]
        let lower = text.lowercased()
        let hits = keywords.reduce(0) { $0 + (lower.contains($1.lowercased()) ? 1 : 0) }
        return min(1.0, Double(hits) / 3.0)
    }

    private func truncatePreservingLines(_ text: String, maxCharacters: Int) -> String {
        var output: [String] = []
        var used = 0
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let count = line.count + (output.isEmpty ? 0 : 1)
            if used + count > maxCharacters { break }
            output.append(String(line))
            used += count
        }
        return output.joined(separator: "\n")
    }
}
