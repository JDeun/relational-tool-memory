// SCULL: run one fixed-budget synthetic sign task per macOS process.
// Darwin ru_maxrss measures the entire process high-water mark in bytes.
// stateBytes and sketchBytes count the explicit heap workspace only.
#include "rtm_repair_memodaydory_scull.hpp"

#include <sys/resource.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#ifndef __APPLE__
#error "SCULL uses Darwin ru_maxrss byte units."
#endif

namespace {
using scull::Input;
using scull::Sketch;
using scull::State;
using Clock = std::chrono::steady_clock;

constexpr int rows = 128;
constexpr int batch = 8;
constexpr int passes = 5;
constexpr int batches = rows / batch;
constexpr int words = 2 * scull::D + scull::F + 192 * (scull::D + scull::F);
static_assert(std::is_trivially_copyable_v<Input>);
static_assert(sizeof(Input) == words * sizeof(double));
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
static_assert(rows % batch == 0 && Clock::is_steady);

struct Observation {
    int sign;
    int fallback;
};
using Pass = std::array<Observation, rows>;
using Timings = std::array<long long, batches * passes>;

long peak() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss < 0)
        throw std::runtime_error("Cannot read peak RSS");
    return usage.ru_maxrss;
}

template <std::size_t N>
void check_values(const double (&values)[N]) {
    for (const double v : values)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite input");
}

std::unique_ptr<Input[]> load(const char* path) {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("Little-endian input required");
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
        std::fopen(path, "rb"), &std::fclose);
    if (!file)
        throw std::runtime_error("Cannot open input");
    std::unique_ptr<Input[]> data(new Input[rows]);
    if (std::fread(data.get(), sizeof(Input), rows, file.get()) != rows ||
        std::fgetc(file.get()) != EOF || std::ferror(file.get()))
        throw std::runtime_error("Expected exactly 128 complete inputs");
    // Visit every field, including unused late steps for the eight-token run.
    for (int i = 0; i < rows; ++i) {
        const Input& in = data[i];
        check_values(in.u);
        check_values(in.q);
        check_values(in.w);
        for (const auto& step : in.steps) {
            check_values(step.k);
            check_values(step.v);
        }
    }
    return data;
}

// An opaque memory boundary on both sides of every batch prevents reuse
// across repeated inputs or sinking computations beyond the closing clock.
__attribute__((noinline)) void run_batch(const Input* data, int tokens,
                                         State& state, Sketch* sketch,
                                         bool effect, Observation* output) {
    __asm__ __volatile__("" : : "r"(data), "r"(&state), "r"(sketch) : "memory");
    for (int i = 0; i < batch; ++i) {
        if (sketch) {
            const auto result = scull::certified(data[i], tokens, state, *sketch, effect);
            output[i] = {result.first, static_cast<int>(result.second)};
        } else {
            double score;
            if (effect) {
                const double base = scull::full(data[i], tokens, state, false);
                score = scull::full(data[i], tokens, state, true) - base;
            } else {
                score = scull::full(data[i], tokens, state, true);
            }
            const int sign = (score > 0.0) - (score < 0.0);
            output[i] = {std::isfinite(score) ? sign : 2, 0};
        }
    }
    __asm__ __volatile__("" : : "r"(output) : "memory");
}

long long elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

void verify(const std::array<Pass, passes + 1>& observed) {
    for (const auto& pass : observed) {
        for (int i = 0; i < rows; ++i) {
            const auto item = pass[i];
            if (item.sign < -1 || item.sign > 1 ||
                item.sign != observed[0][i].sign ||
                item.fallback != observed[0][i].fallback)
                throw std::runtime_error("Invalid or nonrepeatable decision");
        }
    }
}

int benchmark(const char* path, const char* mode, const char* length) {
    const std::string_view name(mode);
    const std::string_view n(length);
    const bool oar = name == "oar-total" || name == "oar-effect";
    if (!oar && name != "full-total" && name != "full-effect")
        throw std::runtime_error("Invalid mode");
    const bool effect = name == "full-effect" || name == "oar-effect";
    if (n != "8" && n != "64")
        throw std::runtime_error("Expected 8 or 64 tokens");
    const int tokens = n == "8" ? 8 : 64;
    const auto data = load(path);
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        throw std::runtime_error("Cannot read page size");

    // Common result storage is resident before sampling any path's workspace.
    std::array<Pass, passes + 1> observed{};
    Timings timings{};
    __asm__ __volatile__("" : : "r"(&observed), "r"(&timings) : "memory");
    const long start_peak = peak();
    auto state = std::make_unique<State>();
    std::unique_ptr<Sketch> sketch;
    if (oar)
        sketch = std::make_unique<Sketch>();

    for (int b = 0; b < batches; ++b)
        run_batch(data.get() + batch * b, tokens, *state, sketch.get(), effect,
                  observed[0].data() + batch * b);

    const auto start = Clock::now();
    for (int p = 0; p < passes; ++p) {
        for (int b = 0; b < batches; ++b) {
            const auto begin = Clock::now();
            run_batch(data.get() + batch * b, tokens, *state, sketch.get(), effect,
                      observed[p + 1].data() + batch * b);
            const auto end = Clock::now();
            timings[p * batches + b] = elapsed(begin, end);
        }
    }
    const auto finish = Clock::now();
    const long end_peak = peak();
    verify(observed);
    if (end_peak < start_peak)
        throw std::runtime_error("Peak RSS decreased");

    std::printf("{\"mode\":\"%s\",\"tokens\":%d,\"pageBytes\":%ld,"
                "\"startPeakBytes\":%ld,\"peakBytes\":%ld,\"addedPeakBytes\":%ld,"
                "\"stateBytes\":%zu,\"sketchBytes\":%zu,\"totalNs\":%lld,"
                "\"batchNs\":[",
                mode, tokens, page, start_peak, end_peak, end_peak - start_peak,
                sizeof(State), oar ? sizeof(Sketch) : std::size_t(0),
                elapsed(start, finish));
    for (std::size_t i = 0; i < timings.size(); ++i)
        std::printf("%s%lld", i ? "," : "", timings[i]);
    std::printf("],\"signs\":[");
    for (int i = 0; i < rows; ++i)
        std::printf("%s%d", i ? "," : "", observed[0][i].sign);
    std::printf("],\"fallback\":[");
    for (int i = 0; i < rows; ++i)
        std::printf("%s%d", i ? "," : "", observed[0][i].fallback);
    std::printf("]}\n");
    return std::fflush(stdout) || std::ferror(stdout) ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::runtime_error("Usage: scull path mode tokens");
        return benchmark(argv[1], argv[2], argv[3]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "scull: %s\n", error.what());
        return 1;
    }
}
