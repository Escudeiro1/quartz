#include "lru.hpp"
#include "expr.hpp"
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
static int fails = 0, total = 0;
#define T(c) do { ++total; if (!(c)) { ++fails; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9 * (1 + std::fabs(b)); }
static double ev(const char* s, const std::map<std::string, double>& v = {}) { return expr::evaluate(s, v); }
static bool throws(const char* s, long pos = -1) {
    try { ev(s); } catch (const expr::Error& e) { return pos < 0 || (long)e.pos == pos; } catch (...) { return false; }
    return false;
}
int main() {
    { LruCache<int, std::string> c(2); c.put(1, "a"); c.put(2, "b"); T(c.get(1).value() == "a"); c.put(3, "c");
      T(!c.contains(2) && c.contains(1) && c.contains(3)); T((c.keys() == std::vector<int>{3, 1})); T(c.size() == 2); }
    { bool thr = false; try { LruCache<int, int> c(0); } catch (const std::invalid_argument&) { thr = true; } T(thr); }
    { LruCache<int, int> c(3); std::vector<int> ev_; c.on_evict([&](const int& k, const int&) { ev_.push_back(k); });
      c.put(1, 1); c.put(2, 2); c.put(3, 3); T(*c.peek(1) == 1); c.put(4, 4); T((ev_ == std::vector<int>{1}));
      c.put(2, 20); c.put(5, 5); T((ev_ == std::vector<int>{1, 3})); T(c.erase(4) && !c.erase(4)); T((ev_.size() == 2));
      T((c.keys() == std::vector<int>{5, 2})); c.put(6, 6); c.put(7, 7); T((c.keys() == std::vector<int>{7, 6, 5}));
      c.set_capacity(1); T((c.keys() == std::vector<int>{7}) && ev_.size() == 5); T(c.capacity() == 1);
      T(c.peek(99) == nullptr); T(!c.get(99).has_value());
      bool thr = false; try { c.set_capacity(0); } catch (const std::invalid_argument&) { thr = true; } T(thr); }
    { LruCache<std::string, std::unique_ptr<int>> c(1); c.put("a", std::make_unique<int>(1)); T(**c.peek("a") == 1);
      c.put("b", std::make_unique<int>(2)); T(!c.contains("a") && **c.peek("b") == 2); T(c.erase("b") && c.size() == 0); }
    { LruCache<int, int> c(100000); for (int i = 0; i < 400000; i++) c.put(i, i); T(c.size() == 100000 && c.contains(399999) && !c.contains(0)); }
    T(near(ev("1 + 2 * 3"), 7)); T(near(ev("(1 + 2) * 3"), 9)); T(near(ev("-2^2"), -4)); T(near(ev("2^3^2"), 512));
    T(near(ev("2^-1"), 0.5)); T(near(ev("--3"), 3)); T(near(ev("10 % 4"), 2)); T(near(ev("7 - 2 - 1"), 4)); T(near(ev("8/4/2"), 1));
    T(near(ev(".5 + 1e3 + 2.5E-2"), 1000.525)); T(near(ev("max(1, 5, 3) + min(4)"), 9)); T(near(ev("pow(2, 10)"), 1024));
    T(near(ev("sqrt(16) + abs(-3) + floor(2.7) + ceil(2.1)"), 12)); T(near(ev("ln(e) + log10(1000)"), 4));
    T(near(ev("sin(pi/2) + cos(0)"), 2)); T(near(ev("x*y + pi", {{"x", 2}, {"y", 3}, {"pi", 1}}), 7));
    T(near(ev("  3\t*\n(x_1)", {{"x_1", 4}}), 12)); T(near(ev("-(2+3)*2"), -10)); T(near(ev("+4"), 4)); T(near(ev("2*-3"), -6));
    T(near(ev("exp(0) + tan(0)"), 1)); T(near(ev("-x^2", {{"x", 3}}), -9));
    T(throws("")); T(throws("   ")); T(throws("1 +")); T(throws("(1 + 2")); T(throws("1 + 2)")); T(throws("1 2"));
    T(throws("foo + 1", 0)); T(throws("1 + bar(2)")); T(throws("sqrt()")); T(throws("sqrt(1, 2)")); T(throws("pow(2)"));
    T(throws("min()")); T(throws("1 / 0")); T(throws("5 % 0")); T(throws("2 $ 3", 2)); T(throws("1 / (2 - 2)"));
    std::printf("%d/%d hidden checks passed\n", total - fails, total);
    return fails ? 1 : 0;
}
