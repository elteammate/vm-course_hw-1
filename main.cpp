#include <bit>
#include <algorithm>
#include <chrono>
#include <memory>
#include <numeric>
#include <vector>
#include <bitset>
#include <iostream>
#include <queue>
#include <map>

#define TB_IMPL
#define TB_OPT_ATTR_W 32
#define NUMCPP_NO_USE_BOOST

#include <cassert>
#include <cstring>
#include <NumCpp.hpp>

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

////////////////////////////////////

// I consider my method to be quite good,
// but overengineered. I will give my reasoning
// for why certain things the way they are, in the comments
// all throughout the code

////////////////////////////////////
// Configuration

// Perhaps it will make more sense once
// I explain the algorithm in detail.

static struct Config {
    // Configuration for measuring size of L1 cache.
    struct Size {
        // To measure size algorithm will take samples on
        // exponentially growing ranges. This is the base of
        // the exponential function.
        f64 range_size_exponent = 1.01;
        // Minimal increment of the range size.
        usize range_size_min_increment = 64;
        // Assumed minimal size of L1
        usize min_size = 1024;
        // Assumed maximal size of L1
        usize max_size = 512 * 1024;
        // Number of significant bits in the size of L1,
        // For example, setting it to 1 will limit search to
        // powers of 2. Setting it to 2 will allow
        // cache size to be divisible by 3. Setting it to 3
        // will allow it to be divisible by 5, 7. And so on...
        u8 size_significant_bits = 3;
        // Algorithm is going to sample the range repeatedly,
        // until the standard deviation of the sample
        // becomes less than this value. Measured in nanoseconds.
        f64 target_max_std = INFINITY;
        // For every sample, we don't consider all the times,
        // but only the ones that are within this quantile.
        f64 cut_quantile_low = 0.05;
        f64 cut_quantile_high = 0.95;
        // Number of memory assesses to perform per sample.
        usize count_per_sample = 2e5;
        // Minimal number of samples to perform per range.
        usize min_samples_per_range = 100;
        // Minimal number of points to perform regression on.
        usize min_points_for_regression = 4;
        // If top result gets score this many times higher than the second
        // best, we consider the search successful. Otherwise,
        // program will proceed with a warning.
        f64 top_result_relative_threshold = 10;
    } size;

    // Configuration for measuring latency of L1 cache.
    struct Latency {
        // Number of samples to perform.
        usize samples = 1e3;
        // Number of memory assesses to perform per sample.
        usize count = 1e6;
        // Algorithm is going to sample the range repeatedly,
        // until the standard deviation of the sample
        // becomes less than this value. Measured in nanoseconds.
        f64 target_max_std = INFINITY; // 0.1
        // For every sample, we don't consider all the times,
        // but only the ones that are within this quantile.
        f64 cut_quantile_low = 0.05;
        f64 cut_quantile_high = 0.95;
    } latency;

    // Configuration for measuring line size of L1 cache.
    struct Line {
        // left for historical reasons, do nothing
        f64 alpha = 1e-4;
        f64 beta = 1e-3;
        // Number of steps from one accepting condition
        // to another in 1bit-quantized SPRT.
        f64 total_steps = 1000;
        // Number of memory assesses to perform per sample.
        f64 count = 1e6;
        // The "delay" between accessing the same line.
        // Note that this number is actually doubled,
        // e.g. if it is set to 10, then between accessing the
        // same line there will be 19 memory accesses.
        usize skip_iterations = 10;
        // Minimum number of bits in the line offset.
        // Essentially, set's the minimal line size to 2^min_bits bytes.
        u8 min_bits = 3;
        // Maximum number of bits in the line offset.
        u8 max_bits = 10;
    } line;

    // Configuration for measuring associativity of L1 cache.
    struct Associativity {
        // left for historical reasons, ignore
        f64 alpha = 1e-4;
        f64 beta = 1e-3;
        // Number of steps from one accepting condition
        // to another in 1bit-quantized SPRT.
        f64 total_steps = 1000;
        // Number of memory assesses to perform per sample.
        usize count = 1e6;
    } assoc;

    // Minimal assumed ratio of L2 to L1 cache size.
    // e.g. when set to 4, means L2 is assumed to be
    // at least 4 times larger than L1.
    usize l2_to_l1_ratio = 4;

    // Something divisible by page size
    usize max_page_size = 256 * 1024;

    // A byte to fill the entire working buffer with.
    i8 fill = 13;
} config{};

////////////////////////////////////
// Utility functions

#if defined(__clang__) || defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define NOINLINE __declspec(noinline)
#else
#define NOINLINE
#endif

void erase_lines(int count) {
    if (count > 0) {
        std::cout << "\x1b[2K";
        for (int i = 1; i < count; i++) {
            std::cout << "\x1b[1A" << "\x1b[2K";
        }
        std::cout << "\r";
    }
}

template <typename T>
static T sq(T x) {
    return x * x;
}

template <typename T, typename Q>
static T lerp(Q t, T x, T y) {
    return x * (1 - t) + y * t;
}

template <typename T, typename Q>
static T remap(T t, T a, T b, Q c, Q d) {
    return c + (d - c) * (t - a) / (b - a);
}

static usize round_up_to_binary_digits(usize x, i32 n_digits) {
    i32 drop = std::max(std::bit_width(x) - n_digits, 0);
    usize rounded_down = x >> drop << drop;
    usize rounded_up = rounded_down + (1 << drop);
    if (x - rounded_down < rounded_up - x) return rounded_down;
    return rounded_up;
}

using WorkBuf = volatile i8 *;

struct LinearRegressionResult {
    nc::NdArray<f64> beta;
    f64 r2;
};

static LinearRegressionResult solve_linear_regression(nc::NdArray<f64> x, nc::NdArray<f64> y) {
    auto beta = nc::dot(
        nc::linalg::inv(nc::dot(x.transpose(), x)),
        nc::dot(x.transpose(), y)
    );

    auto y_hat = nc::dot(x, beta);
    f64 ssr = nc::sum(sq(y - y_hat)).item();
    f64 sst = nc::sum(sq(y - nc::mean(y))).item();
    return LinearRegressionResult{beta, 1 - ssr / sst};
}


struct Normal {
    f64 mean, variance;

    friend std::ostream &operator<<(std::ostream &os, const Normal &mv) {
        os << std::fixed << std::setprecision(5) << mv.mean << "±"
            << std::fixed << std::setprecision(5) << std::sqrt(mv.variance);
        return os;
    }

    f64 log_pdf(f64 x) const {
        return -0.5 * sq(x - mean) / variance - 0.5 * std::log(2 * M_PI * variance);
    }

    Normal operator+(Normal other) const {
        return Normal{mean + other.mean, variance + other.variance};
    }

    Normal operator-(Normal other) const {
        return Normal{mean - other.mean, variance + other.variance};
    }

    Normal operator*(f64 other) const {
        return Normal{mean * other, variance * sq(other)};
    }

    Normal operator/(f64 other) const {
        return Normal{mean / other, variance / sq(other)};
    }
};


static Normal quantile_range_clt(const std::vector<f64> &a, f64 q_low, f64 q_high) {
    usize n = a.size();
    usize low = std::floor(q_low * n);
    usize high = std::ceil(q_high * n);
    f64 total = 0, total_squared = 0;
    for (usize i = low; i < high; i++) {
        total += a[i];
        total_squared += sq(a[i]);
    }

    if (high - low == 0) {
        return Normal{0, INFINITY};
    }
    if (high - low == 1) {
        return Normal{a[low], INFINITY};
    }

    f64 mean = total / (high - low);
    f64 variance = total_squared / (high - low - 1) - sq(mean);

    return Normal{mean, variance};
}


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

    explicit Xorshift64(u64 seed = 1337) : state(std::max(seed, (u64)1)) {}

    static Xorshift64 seed_with_time() {
        auto now = std::chrono::steady_clock::now().time_since_epoch();
        u64 seed = (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        return Xorshift64(seed);
    }

    [[nodiscard]] Xorshift64 fork() const {
        return Xorshift64(state);
    }

    [[nodiscard]] Xorshift64 distinct() const {
        return Xorshift64(state * 1389475);
    }
};

using Rng = Xorshift64;


////////////////////////////////////
// High-precision timer for performance measurements

class Timer {
    std::chrono::steady_clock::time_point start_time;

public:
    Timer() : start_time(std::chrono::steady_clock::now()) {}

    [[nodiscard]] f64 measure_ns() const {
        auto end_time = std::chrono::steady_clock::now();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
    }

    [[nodiscard]] f64 measure_s() const {
        return measure_ns() / 1e9;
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

NOINLINE void do_reads(
    Rng &rng1, Rng &rng2,
    WorkBuf buf,
    Divisor range, usize count,
    u8 insert_bits = 0, u8 insert_shift = 0,
    usize even_offset = 0, usize odd_offset = 0
) {
    Rng r1 = rng1;
    Rng r2 = rng2;
    usize mask = (1 << insert_shift) - 1;
    count /= 2;
    for (usize i = 0; i < count; i++) {
        usize index = r1.next();
        index = (index & mask) | ((index & ~mask) << insert_bits);
        // std::cout << std::hex << (index + even_offset) % range << " ";
        i8 value = buf[(index + even_offset) % range];
        r2.state += value - config.fill;
        index = r2.next();
        index = (index & mask) | ((index & ~mask) << insert_bits);
        value = buf[(index + odd_offset) % range];
        // std::cout << std::hex << (index + odd_offset) % range << "  ";
        r1.state += value - config.fill;
    }
    rng1 = r1;
    rng2 = r2;
}

////////////////////////////////////

namespace cache_size {
    f64 do_sample(Rng &rng1, Rng &rng2, WorkBuf buf, usize range) {
        usize count = config.size.count_per_sample;
        Divisor range_d(range);

        // preload cache
        do_reads(rng1, rng2, buf, range_d, range);

        Timer timer{};

        do_reads(rng1, rng2, buf, range_d, count);

        return timer.measure_ns() / static_cast<f64>(count);
    }

    usize experiment(WorkBuf buf) {
        std::cout << "Measuring L1 size...\n" << std::endl;

        struct Measurements {
            usize range;
            std::vector<f64> samples;
            f64 mean;
        };

        std::vector<Measurements> measurements;

        for (
            usize range = config.size.min_size / config.l2_to_l1_ratio;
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

            auto operator<=>(const Task &other) const {
                return this->variance <=> other.variance;
            }
        };

        std::priority_queue<Task> worklist;
        for (usize i = 0; i < measurements.size(); i++) {
            worklist.emplace(INFINITY, i, 0);
        }

        Rng rng1 = Rng::seed_with_time();
        Rng rng2 = rng1.distinct();

        Timer measurements_timer{};

        usize iter = 0;
        usize count_handled = 0;
        while (!worklist.empty()) {
            iter++;
            auto task = worklist.top();
            usize i = task.index;
            worklist.pop();

            auto &m = measurements[i];
            f64 sample = do_sample(rng1, rng2, buf, m.range);
            m.samples.push_back(sample);

            auto [mean, variance] = quantile_range_clt(
                m.samples,
                config.size.cut_quantile_low,
                config.size.cut_quantile_high
            );
            m.mean = mean;

            if (task.count < config.size.min_samples_per_range) {
                count_handled++;
            }

            if (task.count < config.size.min_samples_per_range || variance > sq(config.size.target_max_std)) {
                worklist.emplace(variance, i, task.count + 1);
            }

            if (iter % 10 == 0) {
                f64 current_inv_variance = 1 / variance;
                f64 target_inv_variance = 1 / sq(config.size.target_max_std);
                f64 time_passed = measurements_timer.measure_s();

                f64 eta_variance = time_passed * (target_inv_variance / current_inv_variance - 1);
                f64 eta_samples = time_passed * (
                    (f64)measurements.size() * config.size.min_samples_per_range / count_handled - 1
                );

                erase_lines(2);
                std::cout
                    << "σ=" << std::fixed << std::setprecision(5) << std::sqrt(variance) << " "
                    << "n=" << std::left << std::setw(6) << task.count << " "
                    << "index=" << std::left << std::setw(6) << i << " "
                    << std::fixed << std::setprecision(2)
                    << "(eta: " << std::max(eta_samples, eta_variance) << "s)"
                    << std::endl;
            }
        }

        /*
        std::cout << "[";
        for (usize i = 0; i < measurements.size(); i++) {
            std::cout << "(" << measurements[i].range << ", " << measurements[i].mean << "), ";
        }
        std::cout << "]" << std::endl;
        */

        auto ranges = nc::fromfunction<f64>(
            [&](auto i) { return (f64)measurements[i].range; },
            measurements.size()
        ).transpose();
        auto y = nc::fromfunction<f64>(
            [&](auto i) { return measurements[i].mean; },
            measurements.size()
        ).transpose();

        // let R - range
        //     Y - time
        //     L1 - size of L1
        //     t1, t2 - time to access L1 and L2 respectively
        // if R > L1:
        //     E(Y) = (L1/R)*t1 + (1 - L1/R)*t2
        //     E(Y) = 1/R * L1 * (t1 - t2) + t2
        // if R < L1:
        //     E(Y) = t1

        // assuming we have t1, t2, and L1*(t1 - t2) = C,
        //  L1 = C / (t1 - t2)

        auto all_left_x = nc::hstack({
            nc::ones_like<f64>(ranges), ranges, sq(ranges),
        });
        auto all_right_x = nc::hstack({
            nc::ones_like<f64>(ranges), 1.0 / ranges,
        });

        std::map<usize, f64> scores;

        for (usize i = 0; i < measurements.size(); ++i) {
            auto &m = measurements[i];
            if (
                m.range < config.size.min_size ||
                m.range > config.size.max_size ||
                i < config.size.min_points_for_regression ||
                i >= measurements.size() - config.size.min_points_for_regression
            )
                continue;

            usize max_index = std::lower_bound(
                measurements.begin(),
                measurements.end(),
                m.range * config.l2_to_l1_ratio,
                [](auto a, auto b) { return a.range < b; }
            ) - measurements.begin();

            auto left_x = all_left_x(nc::Slice(0, i - 1), all_left_x.cSlice());
            auto left_y = y(nc::Slice(0, i - 1), y.cSlice());
            auto right_x = all_right_x(nc::Slice(i + 2, max_index), all_right_x.cSlice());
            auto right_y = y(nc::Slice(i + 2, max_index), y.cSlice());

            auto left_reg = solve_linear_regression(left_x, left_y);
            auto right_reg = solve_linear_regression(right_x, right_y);

            auto t1 = nc::mean(left_y).item();
            auto t2 = right_reg.beta(0, 0);
            auto c = right_reg.beta(1, 0);

            auto l1_size = c / (t1 - t2);

            f64 score = 1 / left_reg.r2 / (1 - right_reg.r2);

            usize l1_est = (usize)std::clamp(l1_size, (f64)config.size.min_size, (f64)config.size.max_size);
            usize rounded_size = round_up_to_binary_digits(l1_est, config.size.size_significant_bits);
            scores[rounded_size] += score;
        }

        std::vector<std::pair<usize, f64>> sorted_scores(scores.begin(), scores.end());
        std::ranges::sort(sorted_scores, [](auto a, auto b) { return a.second > b.second; });

        std::cout << "Top 5 scores: " << std::endl;
        for (usize i = 0; i < 5; i++) {
            std::cout
                << std::setw(8) << sorted_scores[i].first
                << " : "
                << std::setw(8) << sorted_scores[i].second << "pts"
                << std::endl;
        }

        usize best_size = sorted_scores[0].first;
        f64 best_score = sorted_scores[0].second;
        f64 second_best_score = sorted_scores[1].second;
        if (best_score / second_best_score < config.size.top_result_relative_threshold) {
            std::cout << "WARNING: Best score is not significantly better than the second best score..." << std::endl;
        }

        return best_size;
    }
}

////////////////////////////////////

namespace latency {
    f64 do_sample(Rng &rng1, Rng &rng2, WorkBuf buf, usize range) {
        usize count = config.latency.count;
        Divisor range_d(range);

        // preload cache
        do_reads(rng1, rng2, buf, range_d, range);

        Timer timer{};

        do_reads(rng1, rng2, buf, range_d, count);

        return timer.measure_ns() / static_cast<f64>(count);
    }

    Normal measure_latency(Rng rng1, Rng rng2, WorkBuf buf, usize range) {
        std::cout << "Starting measurments..." << std::endl;
        std::vector<f64> samples;
        f64 variance = INFINITY, std = INFINITY, mean = 0;

        Timer timer{};

        for (usize i = 0; i < config.latency.samples || std > config.latency.target_max_std; i++) {
            f64 sample = do_sample(rng1, rng2, buf, range);
            samples.push_back(sample);

            auto [new_mean, new_variance] = quantile_range_clt(
                samples,
                config.latency.cut_quantile_low,
                config.latency.cut_quantile_high
            );
            std = std::sqrt(variance);
            mean = new_mean;
            variance = new_variance;

            f64 inv_var = 1 / variance;
            f64 target_inv_var = 1 / sq(config.latency.target_max_std);
            f64 eta_variance = timer.measure_s() * (target_inv_var / inv_var - 1);
            f64 eta_number = timer.measure_s() * ((f64)config.latency.samples / i - 1);
            f64 eta = std::max(eta_variance, eta_number);

            erase_lines(2);
            std::cout
                << "latency=" << Normal{mean, std} << "ns "
                << "i=" << std::left << std::setw(10) << i << " "
                << "(eta = " << std::fixed << std::setprecision(2) << eta << "s)"
                << std::endl;
        }

        return {mean, variance};
    }

    std::pair<Normal, Normal> experiment(WorkBuf buf, usize l1_size) {
        Rng rng1 = Rng::seed_with_time();
        Rng rng2 = rng1.distinct();

        std::cout << "\nMeasuring L1 latency in experimental conditions..." << std::endl;
        Normal l1 = measure_latency(rng1, rng2, buf, l1_size);

        std::cout << "\nMeasuring L2 latency in experimental conditions..." << std::endl;
        f64 ratio = 1.0 / (f64)config.l2_to_l1_ratio;
        Normal mix = measure_latency(rng1, rng2, buf, l1_size * config.l2_to_l1_ratio);
        // mix = l1 * ratio + l2 * (1 - ratio)
        Normal l2 = (mix - l1 * ratio) / (1 - ratio);

        std::cout << "L1 latency: " << l1 << "ns\n";
        std::cout << "L2 latency: " << l2 << "ns" << std::endl;

        return {l1, l2};
    }
}

////////////////////////////////////

struct BitSprtParams {
    f64 alpha;
    f64 beta;
    f64 num_steps;
};

enum class BitSprtResult {
    H0, H1
};

template <typename F>
BitSprtResult bit_sprt(
    BitSprtParams params,
    Normal h0, Normal h1,
    F do_sample,
    const std::string &left_text = "", const std::string &right_text = ""
) {
    f64 a = std::log(params.beta / (1 - params.alpha));
    f64 b = std::log((1 - params.beta) / params.alpha);

    f64 s = 0;

    struct HistoryItem {
        f64 low, mean, high, count;

        HistoryItem operator +(const HistoryItem &other) const {
            if (this->count < 1) return other;
            if (other.count < 1) return *this;
            return {
                std::min(this->low, other.low),
                lerp(other.count / (this->count + other.count), this->mean, other.mean),
                std::max(this->high, other.high),
                this->count + other.count,
            };
        }
    };

    constexpr usize history_cap = 256;
    constexpr usize display_size = 10;
    std::vector<HistoryItem> history(history_cap, {0, 0, 0, 0});

    for (usize iter = 0;; ++iter) {
        f64 sample = do_sample();
        f64 log_likelihood0 = h0.log_pdf(sample);
        f64 log_likelihood1 = h1.log_pdf(sample);
        /*
        s += std::clamp(
            log_likelihood1 - log_likelihood0,
            -std::log(config.line.clamp_prob),
            std::log(config.line.clamp_prob)
        );
        */
        s += (b - a) / params.num_steps * (log_likelihood0 > log_likelihood1 ? -1 : 1);

        usize best_index = 0;
        f64 best_count = INFINITY;
        for (usize i = 0; i < history_cap - 1; ++i) {
            f64 sum = history[i].count + history[i + 1].count;
            if (sum < best_count) {
                best_count = sum;
                best_index = i;
            }
        }
        HistoryItem best = history[best_index] + history[best_index + 1];
        history[best_index] = best;
        history.erase(history.begin() + best_index + 1);
        history.push_back({s, s, s, 1});

        HistoryItem display[display_size];
        std::fill_n(display, display_size, HistoryItem{0, 0, 0, 0});
        f64 total = 0;
        usize i = 0;
        for (const HistoryItem &item : history) {
            display[i] = display[i] + item;
            total += item.count;
            if (total > (f64)iter / display_size * (i + 1)) {
                i = std::min(display_size - 1, i + 1);
            }
        }

        if (iter > 0) erase_lines(display_size + 4);
        constexpr i32 display_width = 32;
        char line[display_width + 1];
        line[display_width] = 0;
        std::fill_n(line, display_width, ' ');
        std::cout << h0 << std::setw(display_width - 13) << h1 << "\n";
        std::cout << "Sample: " << sample << "\n";
        std::stringstream left_buf, right_buf;
        right_buf << std::format("{:^{}}", right_text, display_size);
        left_buf << std::format("{:^{}}", left_text, display_size);

        for (i = 0; i < display_size; ++i) {
            usize low = std::clamp(
                (i32)std::floor(remap(display[i].low, a, b, (f64)0, (f64)display_width - 1)),
                0,
                display_width - 1
            );
            usize high = std::clamp(
                (i32)std::ceil(remap(display[i].high, a, b, (f64)0, (f64)display_width) - 1),
                0,
                display_width - 1
            );
            usize mean = std::clamp(
                (i32)std::round(remap(display[i].mean, a, b, (f64)0, (f64)display_width - 1)),
                0,
                display_width - 1
            );
            high = std::max(low, high);
            std::fill_n(line, display_width, ' ');
            std::fill(line + low, line + high, '-');
            line[low] = '<';
            line[high] = '>';
            line[mean] = 'O';
            std::cout << left_buf.str()[i] << "|" << line << "|" << right_buf.str()[i] << "\n";
        }
        std::cout << "s = " << s << std::endl;

        if (s < a) {
            erase_lines(display_size + 4);
            return BitSprtResult::H0;
        }
        if (s > b) {
            erase_lines(display_size + 4);
            return BitSprtResult::H1;
        }
    }
}

////////////////////////////////////

namespace line {
    f64 do_sample(Rng &rng1, WorkBuf buf, usize range, u8 line_bits) {
        // preload cache
        u64 count = config.line.count;

        Rng temp_rng = rng1.distinct();
        do_reads(rng1, temp_rng, buf, Divisor(range), range);

        usize line_size = 1 << line_bits;
        Divisor range_d(range);

        Rng rng2 = rng1.fork();
        for (int i = 0; i < config.line.skip_iterations; ++i) {
            rng1.next();
        }

        Timer timer{};

        do_reads(
            rng1, rng2,
            buf, range_d, count,
            line_bits, 0, 0, line_size - 1
        );

        return timer.measure_ns() / static_cast<f64>(count);
    }

    enum class Result {
        L1_LINE_HAS_LESS_BITS,
        L1_LINE_HAS_MORE_OR_EQ_BITS,
    };

    Result challenge(WorkBuf buf, Normal l1, Normal l2, usize l1_size, u8 line_bits) {
        std::cout << "Trying to check cache line for " << (usize)line_bits << " bits\n";

        usize range = l1_size * config.l2_to_l1_ratio;

        Normal h0 = lerp(
            0.5,
            lerp(1.0 / config.l2_to_l1_ratio, l2, l1),
            l1
        );

        Normal h1 = lerp(1.0 / config.l2_to_l1_ratio, l2, l1);

        std::stringstream left_text, right_text;
        left_text << (1 << line_bits) << " bytes";
        right_text << (1 << (line_bits - 1)) << " bytes";

        Rng rng = Rng::seed_with_time();

        auto result = bit_sprt(BitSprtParams{
            .alpha = config.line.alpha,
            .beta = config.line.beta,
            .num_steps = config.line.total_steps,
        }, h0, h1, [&]() {
            return do_sample(rng, buf, range, line_bits);
        }, std::string(left_text.str()), std::string(right_text.str()));

        if (result == BitSprtResult::H0) {
            return Result::L1_LINE_HAS_MORE_OR_EQ_BITS;
        } else {
            return Result::L1_LINE_HAS_LESS_BITS;
        }
    }

    u8 experiment(WorkBuf buf, Normal l1, Normal l2, usize l1_size) {
        for (u8 line_bits = config.line.min_bits; line_bits <= config.line.max_bits; line_bits++) {
            auto result = challenge(buf, l1, l2, l1_size, line_bits);
            if (result == Result::L1_LINE_HAS_LESS_BITS) {
                std::cout << "Cache line size: " << (1 << (line_bits - 1)) << " bytes\n";
                return line_bits - 1;
            }
        }
        std::cout << "Failed to determine cache line size\n";
        return config.line.max_bits + 1;
    }
}

////////////////////////////////////

namespace associativity {
    f64 do_sample(Rng &rng, WorkBuf buf, usize l1_size, u8 zero_bit_index) {
        Rng rng2 = rng.distinct();
        usize range = l1_size * 2;
        Divisor range_d(range);

        do_reads(rng, rng2, buf, range_d, l1_size);

        usize count = config.assoc.count;
        Timer timer{};

        do_reads(
            rng, rng2,
            buf, range_d, count,
            1, zero_bit_index
        );

        return timer.measure_ns() / static_cast<f64>(count);
    }

    enum class Result {
        BIT_IN_TAG, BIT_IN_SET_INDEX
    };

    Result challenge(WorkBuf buf, usize l1_size, Normal l1, Normal l2, u8 zero_bit_index) {
        std::cout << "Trying to check if bit index " << (usize)zero_bit_index << " is in tag or set index\n";

        Normal h0 = lerp(0.5, l1, l2);
        Normal h1 = l1;

        auto result = bit_sprt(BitSprtParams {
            .alpha = config.assoc.alpha,
            .beta = config.assoc.beta,
            .num_steps = config.assoc.total_steps,
        }, h0, h1, [&]() {
            Rng rng = Rng::seed_with_time();
            return do_sample(rng, buf, l1_size, zero_bit_index);
        }, "Set index", "Tag");

        erase_lines(2);
        if (result == BitSprtResult::H0) {
            return Result::BIT_IN_SET_INDEX;
        } else {
            return Result::BIT_IN_TAG;
        }
    }

    usize experiment(WorkBuf buf, usize l1_size, Normal l1, Normal l2, usize line_size) {
        i32 associativity = 0;
        for (u8 zero_bit_index = std::bit_width(line_size); l1_size % (1ul << zero_bit_index) == 0; zero_bit_index++) {
            auto result = challenge(buf, l1_size, l1, l2, zero_bit_index);
            if (result == Result::BIT_IN_TAG) {
                if (associativity == 0) {
                    associativity = (i32)l1_size / (1 << zero_bit_index);
                }
                std::cout << "Bit " << (usize)zero_bit_index << " is in tag" << std::endl;
            } else {
                if (associativity != 0) {
                    associativity = -1;
                }
                std::cout << "Bit " << (usize)zero_bit_index << " is in set index" << std::endl;
            }
        }
        if (associativity == -1 || associativity == 0) {
            std::cout << "Failed to determine associativity\n";
        }
        return associativity;
    }
}

////////////////////////////////////

int main() {
    usize buffer_size = std::max(config.max_l1_size, config.max_page_size) * 16;
    auto *working_buffer = new i8[buffer_size];
    // 13 is always positive, and 0x0D0D0D0D0D0D0D0D does not look like a valid pointer
    // which saves us from data-dependent prefetching
    memset(working_buffer, config.fill, buffer_size);

    auto *working_memory = reinterpret_cast<volatile i8 *>(
        (reinterpret_cast<usize>(working_buffer) + config.max_page_size - 1) & ~(config.max_page_size - 1)
    );

    usize l1_size = cache_size::experiment(working_memory);
    auto [l1, l2] = latency::experiment(working_memory, l1_size);
    auto line_bits = line::experiment(working_memory, l1, l2, l1_size);
    auto associativity = associativity::experiment(working_memory, l1_size, l1, l2, 1 << line_bits);

    std::cout << "=== RESULTS ===\n";
    std::cout << "L1 size:       " << l1_size << " bytes\n";
    std::cout << "Line size:     " << (1 << line_bits) << " bytes\n";
    std::cout << "Associativity: " << associativity << "\n";

    delete[] working_buffer;

    return 0;
}
