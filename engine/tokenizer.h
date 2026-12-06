// Byte-level BPE tokenizer for Qwen3.8, built from the vocab/merges stored in the GGUF.
//
// encode(text):
//   1. split out special tokens (<|im_start|>, <think>, ...) verbatim, except where U+E000 precedes one
//   2. pre-tokenize the rest with the Qwen regex (hand-written matcher below)
//   3. map each piece's bytes to "printable" unicode chars (GPT-2 byte encoding)
//   4. repeatedly merge the adjacent pair with the lowest merge rank
//   5. look the resulting symbols up in the vocab
//
// Unicode classes (\p{L}, \p{N}, \p{M}, \s) are exact for ASCII. Beyond ASCII, glibc's wide-char
// classification approximates them, plus a few combining-mark ranges for \p{M}.
#pragma once
#include <algorithm>
#include <climits>
#include <clocale>
#include <cwctype>
#include <string>
#include <unordered_map>
#include <vector>
#include "gguf.h"

class Tokenizer {
public:
    std::vector<std::string> vocab;
    int eos = -1, im_start = -1, im_end = -1, think_end = -1;

    explicit Tokenizer(const Gguf &g) {
        setlocale(LC_CTYPE, "C.UTF-8");
        vocab = g.str_array("tokenizer.ggml.tokens");
        const GgufValue &tt = g.kv.at("tokenizer.ggml.token_type");
        std::vector<int32_t> types(tt.arr_n);
        memcpy(types.data(), tt.arr_data, tt.arr_n * 4);
        for (size_t i = 0; i < vocab.size(); i++) {
            token_id_[vocab[i]] = (int)i;
            if (types[i] == 3 || types[i] == 4) specials_.push_back((int)i);  // control / user-defined
        }
        // longest first, so e.g. "</think>" wins over a shorter prefix
        std::sort(specials_.begin(), specials_.end(),
                  [&](int a, int b) { return vocab[a].size() > vocab[b].size(); });
        auto merges = g.str_array("tokenizer.ggml.merges");
        for (size_t i = 0; i < merges.size(); i++) merge_rank_[merges[i]] = (int)i;
        eos = (int)g.num("tokenizer.ggml.eos_token_id");
        im_start = token_id_.at("<|im_start|>");
        im_end = token_id_.at("<|im_end|>");
        think_end = token_id_.at("</think>");
        // GPT-2 byte <-> unicode mapping: printable bytes map to themselves, the rest to U+0100+
        int n = 0;
        for (int b = 0; b < 256; b++) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            const int cp = printable ? b : 256 + n++;
            byte_to_str_[b] = utf8(cp);
            str_to_byte_[byte_to_str_[b]] = (uint8_t)b;
        }
    }

    std::vector<int> encode(const std::string &text) const {
        std::vector<int> out;
        size_t i = 0, plain = 0;
        while (i <= text.size()) {
            int sp = -1;
            // U+E000 (EE 80 80) right before a special token's text: that text is ordinary text, not the
            // control token (the server marks special-token strings inside message content this way)
            if (i + 3 < text.size() && (uint8_t)text[i] == 0xEE && (uint8_t)text[i + 1] == 0x80 &&
                (uint8_t)text[i + 2] == 0x80 && text[i + 3] == '<') {
                int esc = -1;
                for (int id : specials_)
                    if (text.compare(i + 3, vocab[id].size(), vocab[id]) == 0) { esc = id; break; }
                if (esc >= 0) {
                    encode_plain(text.substr(plain, i - plain), out);
                    plain = i + 3;
                    i += 3 + vocab[esc].size();
                    continue;
                }
            }
            if (i < text.size() && text[i] == '<')
                for (int id : specials_)
                    if (text.compare(i, vocab[id].size(), vocab[id]) == 0) { sp = id; break; }
            if (sp >= 0 || i == text.size()) {
                encode_plain(text.substr(plain, i - plain), out);
                if (sp < 0) break;
                out.push_back(sp);
                i += vocab[sp].size();
                plain = i;
            } else {
                i++;
            }
        }
        return out;
    }

    std::vector<std::string> special_strings() const {
        std::vector<std::string> r;
        for (int id : specials_) r.push_back(vocab[id]);
        return r;
    }

    std::string decode(int id) const {
        const std::string &s = vocab[id];
        if (std::find(specials_.begin(), specials_.end(), id) != specials_.end()) return s;
        std::string out;
        for (size_t i = 0; i < s.size();) {
            const size_t n = utf8_len((uint8_t)s[i]);
            auto it = str_to_byte_.find(s.substr(i, n));
            if (it != str_to_byte_.end()) out += (char)it->second;
            i += n;
        }
        return out;
    }

private:
    std::unordered_map<std::string, int> token_id_, merge_rank_;
    std::vector<int> specials_;
    std::string byte_to_str_[256];
    std::unordered_map<std::string, uint8_t> str_to_byte_;

    static std::string utf8(int cp) {
        std::string s;
        if (cp < 0x80) s += (char)cp;
        else if (cp < 0x800) { s += (char)(0xC0 | cp >> 6); s += (char)(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { s += (char)(0xE0 | cp >> 12); s += (char)(0x80 | (cp >> 6 & 63)); s += (char)(0x80 | (cp & 63)); }
        else { s += (char)(0xF0 | cp >> 18); s += (char)(0x80 | (cp >> 12 & 63)); s += (char)(0x80 | (cp >> 6 & 63)); s += (char)(0x80 | (cp & 63)); }
        return s;
    }
    static size_t utf8_len(uint8_t c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }

    // ---- character classes over code points
    static bool is_mark(int c) {
        return (c >= 0x300 && c <= 0x36F) || (c >= 0x483 && c <= 0x489) || (c >= 0x591 && c <= 0x5C7) ||
               (c >= 0x610 && c <= 0x61A) || (c >= 0x64B && c <= 0x65F) || (c >= 0x900 && c <= 0x903) ||
               (c >= 0x93A && c <= 0x94F) || (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
               (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE20 && c <= 0xFE2F);
    }
    static bool is_letter(int c) { return c < 128 ? isalpha(c) : (iswalpha(c) && !is_mark(c)); }
    static bool is_other_number(int c) {  // \p{No}: superscripts, fractions, circled numbers, ...
        return c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE) || (c >= 0x2070 && c <= 0x2089) ||
               (c >= 0x2150 && c <= 0x218B) || (c >= 0x2460 && c <= 0x249B) || (c >= 0x24EA && c <= 0x24FF) ||
               (c >= 0x2776 && c <= 0x2793) || (c >= 0x3248 && c <= 0x324F) || (c >= 0x3251 && c <= 0x325F) ||
               (c >= 0x3280 && c <= 0x3289) || (c >= 0x32B1 && c <= 0x32BF);
    }
    static bool is_number(int c) {
        return c < 128 ? isdigit(c) : (iswdigit(c) || (iswalnum(c) && !iswalpha(c)) || is_other_number(c));
    }
    static bool is_space(int c) { return c < 128 ? isspace(c) : iswspace(c); }
    static bool is_lm(int c) { return is_letter(c) || is_mark(c); }
    static bool is_nl(int c) { return c == '\r' || c == '\n'; }

    // Pre-tokenizer, matching the alternatives of the Qwen regex in order:
    //  (?:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
    //  | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    static std::vector<std::string> pretokenize(const std::string &s) {
        std::vector<int> cp; std::vector<size_t> off;
        for (size_t i = 0; i < s.size();) {
            size_t n = utf8_len((uint8_t)s[i]);
            if (i + n > s.size()) n = 1;
            int c = (uint8_t)s[i];
            if (n > 1) { c &= (0xFF >> (n + 1)); for (size_t k = 1; k < n; k++) c = (c << 6) | ((uint8_t)s[i + k] & 63); }
            cp.push_back(c); off.push_back(i); i += n;
        }
        off.push_back(s.size());
        const int N = (int)cp.size();
        std::vector<std::string> out;
        int i = 0;
        while (i < N) {
            int e = -1;
            const int c = cp[i];
            // 1. contractions
            if (c == '\'' && i + 1 < N) {
                const int a = tolower(cp[i + 1] < 128 ? cp[i + 1] : 0), b = i + 2 < N && cp[i + 2] < 128 ? tolower(cp[i + 2]) : 0;
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
                else if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
            }
            // 2. optional non-letter/number/newline prefix, then letters/marks
            if (e < 0) {
                int j = i;
                if (!is_nl(c) && !is_letter(c) && !is_number(c) && !is_lm(c)) j++;
                int k = j;
                while (k < N && is_lm(cp[k])) k++;
                if (k > j) e = k;
                else if (is_lm(c)) { k = i; while (k < N && is_lm(cp[k])) k++; e = k; }
            }
            // 3. a single digit
            if (e < 0 && is_number(c)) e = i + 1;
            // 4. optional space, then punctuation/symbols, then newlines
            if (e < 0) {
                int j = i + (c == ' ' ? 1 : 0), k = j;
                while (k < N && !is_space(cp[k]) && !is_lm(cp[k]) && !is_number(cp[k])) k++;
                if (k > j) { while (k < N && is_nl(cp[k])) k++; e = k; }
            }
            // 5-7. whitespace runs
            if (e < 0 && is_space(c)) {
                int k = i;
                while (k < N && is_space(cp[k])) k++;
                int last_nl = -1;
                for (int t = i; t < k; t++) if (is_nl(cp[t])) last_nl = t;
                if (last_nl >= 0) e = last_nl + 1;              // \s*[\r\n]+
                else if (k == N || k - i == 1) e = k;           // \s+(?!\S) at end, or lone \s+
                else e = k - 1;                                 // leave one space for the next word
            }
            if (e < 0) e = i + 1;
            out.push_back(s.substr(off[i], off[e] - off[i]));
            i = e;
        }
        return out;
    }

    void encode_plain(const std::string &text, std::vector<int> &out) const {
        for (const std::string &piece : pretokenize(text)) {
            std::vector<std::string> sym;
            for (uint8_t b : piece) sym.push_back(byte_to_str_[b]);
            while (sym.size() > 1) {
                int best = INT_MAX, at = -1;
                for (size_t i = 0; i + 1 < sym.size(); i++) {
                    auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
                    if (it != merge_rank_.end() && it->second < best) { best = it->second; at = (int)i; }
                }
                if (at < 0) break;
                sym[at] += sym[at + 1];
                sym.erase(sym.begin() + at + 1);
            }
            for (auto &s : sym) {
                auto it = token_id_.find(s);
                if (it != token_id_.end()) out.push_back(it->second);
                else for (char ch : s) out.push_back(token_id_.at(byte_to_str_[(uint8_t)ch]));  // unreachable for byte-level BPE
            }
        }
    }
};
