#include <bit>
#include <algorithm>
#include <chrono>
#include <memory>
#include <numeric>
#include <vector>
#include <bitset>
#include <iostream>

#define TB_IMPL
#include <queue>

#include "termbox2.h"
#include "matrix.hpp"

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using usize = uintptr_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using isize = std::ptrdiff_t;
using f32 = float;
using f64 = double;

#if defined(__clang__) || defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE
#endif

////////////////////////////////////
// Utility functions

template <typename T>
static T next_power_of_2(T x) {
    T y = 1;
    while (y < x) y <<= 1;
    return y;
}


static volatile u64 sink;

static void black_hole(u64 x) {
    sink += x;
}

template <typename T>
static T sq(T x) {
    return x * x;
}

using WorkBuf = const volatile i8*;


////////////////////////////////////
// Configuration

static struct Config {
    struct Size {
        f64 range_size_exponent = 1.01;
        usize range_size_min_increment = 64;
        usize min_size = 1024;
        usize max_size = 1024 * 1024;
        usize l2_to_l1_min_ratio = 4;
        u8 size_significant_bits = 4;
        f64 target_std = 0.01;
        f64 cut_quantile_low = 0.01;
        f64 cut_quantile_high = 0.95;
        f64 target_r2 = 0.99;
        f64 bad_r2_threshold = 0.9;
        usize count_per_sample = 1e6;
        usize minimum_samples_per_range = 16;
    } size;

    // Type I error, the probability of rejecting the null hypothesis
    // when it is actually true. When predicting cache size, it's
    // the probability that a **single test** predicts a smaller cache size
    // than the actual cache size.
    f64 alpha = 1e-4;

    // Type II error, the probability of failing to reject the null hypothesis
    // when it is actually false. It's when cache hit rate has changed,
    // but we fail to detect it.
    f64 beta = 1e-3;

    // Let tL1 be the latency of L1 cache access,
    // tL2 be the latency of L2 cache access,
    // and t(x) be overhead of code surrounding memory accesses
    // when assuming size of x.
    // Then delta should be between E[(tL1 + t(2x)) / (tL1 + t(x))]
    // and E[(tL2 + tL1 + 2t(2x)) / 2(tL1 + t(x))],
    // preferably closer to the upper bound.
    // 1.25 is rather conservative.
    f64 delta = 1.25;

    // Maximum L1 cache size to consider.
    usize max_l1_size = 1024 * 1024;

    // Something divisible by page size
    usize max_page_size = 256 * 1024;

    std::vector<int> associativities = {1, 2, 4, 8, 16, 32};

    i8 fill = 13;
} config{};


////////////////////////////////////
// Fast xorshift64 RNG, only takes 1 qword

struct Xorshift64 {
    u64 state;

    u64 next() {
        u64 x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return state = x;
    }

    explicit Xorshift64(u64 seed = 1337) : state(seed) {}

    [[nodiscard]] Xorshift64 fork() const {
        return Xorshift64(state);
    }
};

using Rng = Xorshift64;


////////////////////////////////////
// High-precision timer for performance measurements

class Timer {
    std::chrono::steady_clock::time_point start_time;

public:
    Timer() : start_time(std::chrono::steady_clock::now()) {}

    [[nodiscard]] f64 measure() const {
        auto end_time = std::chrono::steady_clock::now();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
    }
};


////////////////////////////////////
// We need pretty good uniform distributions for our experiments,
// and not all queries have range of [0, 2^n).
// Rejection sampling is out of question, because it's not constant time
// of a divisor (powers of 2 are never rejected, 2^n+1 is rejected half the time).
// So as `idiv`/`div` instructions on x64
// (on alder lake latency is anywhere from 11 to 44 cycles).
// Multiplication usually is, though. This makes measurements
// significantly more robust, improving sampled standard deviation
// of means of 100 samples from an order of 0.01ns to an order of 0.001ns.

// https://gmplib.org/~tege/divcnst-pldi94.pdf

struct Divisor {
    u32 value;
    u32 magic;
    u8 shift;

    explicit Divisor(u32 d) : value(d) {
        shift = 31 - std::countl_zero(d - 1) + 1;
        magic = (1ull << 32) * ((1ull << shift) - d) / d + 1;
    }

    friend u32 operator/(u32 x, Divisor d) {
        u64 t = (static_cast<u64>(x) * d.magic) >> 32;
        return (x + t) >> d.shift;
    }

    friend u32 operator%(u32 x, Divisor d) {
        return x - x / d * d.value;
    }
};

////////////////////////////////////

namespace cache_size {
    NOINLINE void do_reads(Rng& rng, WorkBuf buf, Divisor range, usize count) {
        Rng r = rng;
        for (usize i = 0; i < count; i++) {
            i8 value = buf[r.next() % range];
            r.state += value - config.fill;
        }
        rng = r;
    }

    f64 measure_single_range(Rng& rng, WorkBuf buf, usize range, usize count) {
        Divisor range_d(range);

        // preload cache
        do_reads(rng, buf, range_d, range);

        Timer timer;

        do_reads(rng, buf, range_d, count);

        return timer.measure() / static_cast<f64>(count);
    }

    void experiment(Rng& rng, WorkBuf buf) {
        struct Measurements {
            usize range;
            f64 total = 0;
            f64 total_squared = 0;
            usize number = 0;
        };

        std::vector<Measurements> measurements;


        for (
            usize range = config.size.min_size / config.size.l2_to_l1_min_ratio;
            range <= config.size.max_size;
            range = std::max(
                usize((f64)range * config.size.range_size_exponent),
                range + config.size.range_size_min_increment
            )
        ) {
            measurements.push_back(Measurements{range});
        }

        struct Task {
            f64 variance;
            usize index;
            usize count;

            auto operator<=>(const Task& other) const {
                return other.variance <=> this->variance;
            }
        };

        std::priority_queue<Task> worklist;
        for (usize i = 0; i < measurements.size(); i++) {
            worklist.emplace(INFINITY, i, 0);
        }

        while (!worklist.empty()) {
            auto task = worklist.top();
            usize i = task.index;
            worklist.pop();

            auto& m = measurements[i];
            f64 sample = measure_single_range(rng, buf, m.range, config.size.count_per_sample);
            m.total += sample;
            m.total_squared += sq(sample);
            m.number++;

            if (f64 variance = (m.total_squared - sq(m.total)) / (m.number - 1);
                task.count < config.size.minimum_samples_per_range || variance > sq(config.size.target_std)) {
                worklist.emplace(variance, i, task.count + 1);
            }
        }

        feng::matrix<f64> ranges(measurements.size(), 1);
        feng::matrix<f64> y(measurements.size(), 1);
        for (usize i = 0; i < measurements.size(); i++) {
            ranges(i, 0) = measurements[i].range;
            y(i, 0) = measurements[i].total / measurements[i].number;
        }

        // let R - range
        //     Y - time
        //     L1 - size of L1
        //     t1, t2 - time to access L1 and L2 respectively
        // if R > L1:
        //     E(Y) = (L1/R)*t1 + (1 - L1/R)*t2
        //     E(Y) = 1/R * (L1*t1 - L1*t2) + t2
        // if R < L1:
        //     E(Y) = t1

        feng::matrix<f64> left_x(measurements.size(), 2);
    }
}

int main() {
    usize buffer_size = std::max(config.max_l1_size, config.max_page_size) * 16;
    auto* working_buffer = new i8[buffer_size];
    // 13 is always positive, and 0x0D0D0D0D0D0D0D0D does not look like a valid pointer
    // which saves us from data-dependent prefetching
    memset(working_buffer, config.fill, buffer_size);

    auto* working_memory = reinterpret_cast<const i8*>(
        (reinterpret_cast<usize>(working_buffer) + config.max_page_size - 1) & ~(config.max_page_size - 1)
    );

    Rng rng;
    std::vector<f64> x;
    std::vector<std::vector<f64>> y;
    for (f64 range = 32000; range < 52000; range += 64) {
        x.push_back(range);
        y.emplace_back();
    }
    for (i32 i = 0; i < 10000; i++) {
        std::cerr << i << "/" << 10000 << "\n";
        for (i32 j = 0; j < x.size(); j++) {
            usize range = x[j];
            f64 sample = time_range_requests(rng, working_memory, range, 1e5);
            y[j].push_back(sample);
        }
    }

    printf("[");
    for (i32 i = 0; i < x.size(); i++) {
        std::vector<f64>& y_i = y[i];
        std::sort(y_i.begin(), y_i.end());
        printf("(");
        printf("%f, ", x[i]);
        isize percentile5 = y_i.size() * 0.05;
        isize percentile95 = y_i.size() * 0.95;
        f64 mean = std::accumulate(y_i.begin() + percentile5, y_i.begin() + percentile95, 0.0) / (percentile95 -
            percentile5);
        printf("%f), ", mean);
    }
    printf("]");

    if (sink == std::chrono::steady_clock::now().time_since_epoch().count()) {
        std::exit(working_buffer[0] - config.fill);
    }

    delete[] working_buffer;

    return 0;
}
