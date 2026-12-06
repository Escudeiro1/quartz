# Two header-only C++17 components

Create `lru.hpp` and `expr.hpp` in this directory (header-only, standard library only, must compile with
`g++ -std=c++17 -Wall -Wextra -Werror -O2`). Also write a `test_main.cpp` with your own tests and a
`Makefile` whose default target builds and runs them.

## lru.hpp

```cpp
template <class K, class V, class Hash = std::hash<K>>
class LruCache {
public:
    explicit LruCache(std::size_t capacity);          // capacity 0 -> throw std::invalid_argument
    std::optional<V> get(const K& key);               // hit marks the key most-recently-used
    const V* peek(const K& key) const;                // like get but does NOT change the order; nullptr on miss
    void put(const K& key, V value);                  // insert or overwrite (overwrite also marks MRU);
                                                      // if over capacity evict the least-recently-used entry
    bool erase(const K& key);                         // true if the key was present
    bool contains(const K& key) const;                // does not change the order
    std::size_t size() const;
    std::size_t capacity() const;
    void set_capacity(std::size_t c);                 // 0 -> std::invalid_argument; shrinking evicts LRU entries
    std::vector<K> keys() const;                      // most-recently-used first
    void on_evict(std::function<void(const K&, const V&)> cb);  // called for every capacity eviction
                                                      // (NOT for erase() and NOT for overwrites)
};
```
All operations O(1) average (keys() and set_capacity() excepted). V may be move-only (e.g. std::unique_ptr):
then get() is not required to compile, but put/peek/erase/contains must.

## expr.hpp

```cpp
namespace expr {
struct Error : std::runtime_error { using std::runtime_error::runtime_error; std::size_t pos = 0; };
double evaluate(const std::string& text, const std::map<std::string, double>& vars = {});
}
```
Grammar: numbers (`12`, `3.5`, `.5`, `1e3`, `2.5E-2`), variables (identifiers `[A-Za-z_][A-Za-z0-9_]*`),
binary `+ - * / %` (`%` = std::fmod), `^` power (RIGHT associative, binds tighter than unary minus:
`-2^2 == -4`, `2^3^2 == 512`, `2^-1 == 0.5`), unary `+`/`-` (may repeat: `--3 == 3`), parentheses,
functions `sin cos tan sqrt abs exp ln log10 floor ceil` (1 argument), `min max` (1 or more arguments),
`pow` (exactly 2), constants `pi` and `e` (a variable with the same name overrides them).
Whitespace is ignored. Usual precedence: `^` > unary > `* / %` > `+ -`, left-associative except `^`.

Throw `expr::Error` (with `pos` = 0-based offset in the text where the problem was detected) on: empty
input, unexpected character, unknown variable, unknown function, wrong number of function arguments,
missing/unbalanced parentheses, trailing garbage (`1 2`), division or modulo by zero.
