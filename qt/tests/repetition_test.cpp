#include "generation.hpp"
#include "repetition.hpp"

#include <QtTest>
#include <string>
#include <vector>

class RepetitionTest : public QObject {
    Q_OBJECT
private slots:
    void detectsRepeatedToken();
    void detectsRepeatedBlocks();
    void ignoresNormalSequences();
    void generationStopsAndTrimsLoop();
};

void RepetitionTest::detectsRepeatedToken() {
    std::vector<int32_t> tokens(7, 5);
    const auto hit = ih::detect_repetition(tokens, 5);
    QVERIFY(hit.detected);
    QCOMPARE(hit.period, size_t(1));
    QCOMPARE(hit.keep, size_t(1));
    QVERIFY(!ih::detect_repetition(std::vector<int32_t>{5, 5, 5}, 5).detected);
}

void RepetitionTest::detectsRepeatedBlocks() {
    std::vector<int32_t> tokens{1, 2, 3, 7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8};
    const auto hit = ih::detect_repetition(tokens, 9);
    QVERIFY(hit.detected);
    QCOMPARE(hit.period, size_t(3));
    QCOMPARE(hit.start, size_t(3));
    QCOMPARE(hit.keep, size_t(6));
    std::vector<int32_t> longBlock(30);
    for (size_t i = 0; i < longBlock.size(); ++i) longBlock[i] = int32_t(100 + i);
    std::vector<int32_t> twice = longBlock;
    twice.insert(twice.end(), longBlock.begin(), longBlock.end() - 1);
    const auto longHit = ih::detect_repetition(twice, longBlock.back());
    QVERIFY(longHit.detected);
    QCOMPARE(longHit.period, size_t(30));
    QCOMPARE(longHit.keep, size_t(30));
}

void RepetitionTest::ignoresNormalSequences() {
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 120; ++i) tokens.push_back((i * 37 + 11) % 101);
    QVERIFY(!ih::detect_repetition(tokens, 7).detected);
}

void RepetitionTest::generationStopsAndTrimsLoop() {
    const std::vector<int32_t> sequence{1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4};
    size_t index = 0;
    ih::GenerationConfig config;
    config.context_length = 128;
    config.vocab_size = 16;
    config.emit_stop_token = false;
    config.token_text = [](int32_t token) -> std::string {
        switch (token) {
        case 1: return "Hola ";
        case 2: return "A";
        case 3: return "B";
        case 4: return "\n";
        default: return "?";
        }
    };
    ih::GenerationSession session(
        config,
        [&](const std::vector<int32_t> &, int64_t, ih::LogitRows, int32_t *greedy) {
            const int32_t token = index < sequence.size() ? sequence[index++] : 15;
            if (greedy) *greedy = token;
            return std::vector<float>{};
        });
    ih::GenerationRequest request;
    request.prompt_tokens = {10};
    request.max_new_tokens = 20;
    request.stop_ids = {15, 16};
    request.use_greedy_token = true;
    request.sampler.temperature = 0.0;
    request.include_top_k = false;
    request.prompt_rows = ih::LogitRows::last;
    const auto result = session.generate(request);
    QCOMPARE(result.finish_reason, std::string("stop"));
    QCOMPARE(result.stop_reason, std::string("repetition"));
    QCOMPARE(std::string(result.output_text), std::string("Hola AB\n"));
    QCOMPARE(result.generated_tokens.size(), size_t(4));
    QCOMPARE(result.steps.size(), size_t(4));
}

QTEST_GUILESS_MAIN(RepetitionTest)
#include "repetition_test.moc"
