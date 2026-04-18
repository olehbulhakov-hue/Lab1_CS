import sys
import os
import math
import zipfile
import gzip
import bz2
import lzma
import zlib
import shutil
from collections import Counter


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# Частоти символів 
def calc_frequencies(text: str) -> dict[str, float]:

    total = len(text)
    counts = Counter(text)
    return {char: count / total for char, count in counts.items()}



def calc_entropy(freqs: dict[str, float]) -> float:
    return -sum(p * math.log2(p) for p in freqs.values() if p > 0)


def calc_bigram_conditional_entropy(text: str) -> float:

    n = len(text)
    bigram_counts = Counter(text[i:i+2] for i in range(n - 1))
    unigram_counts = Counter(text)
    total_bigrams = n - 1

    H = 0.0
    for bigram, count in bigram_counts.items():
        p_xy = count / total_bigrams          # P(попередній, поточний)
        p_y = unigram_counts[bigram[0]] / n   # P(попередній)
        p_x_given_y = p_xy / p_y             # P(поточний | попередній)
        H -= p_xy * math.log2(p_x_given_y)
    return H


def calc_trigram_conditional_entropy(text: str) -> float:
    n = len(text)
    trigram_counts = Counter(text[i:i+3] for i in range(n - 2))
    bigram_counts  = Counter(text[i:i+2] for i in range(n - 1))
    total_trigrams = n - 2
    total_bigrams  = n - 1

    H = 0.0
    for trigram, count in trigram_counts.items():
        p_xyz  = count / total_trigrams
        p_yz   = bigram_counts[trigram[:2]] / total_bigrams
        p_x_given_yz = p_xyz / p_yz
        H -= p_xyz * math.log2(p_x_given_yz)
    return H


def calc_information_unigram(text: str, freqs: dict[str, float]) -> float:
   
    H = calc_entropy(freqs)
    return H * len(text)


def calc_information_trigram(text: str) -> float:
    
    if len(text) < 3:
        return 0.0

    freqs = calc_frequencies(text)
    H_unigram = calc_entropy(freqs)              # H(X1) — перший символ
    H_bigram  = calc_bigram_conditional_entropy(text)   # H(X2|X1)
    H_trigram = calc_trigram_conditional_entropy(text)  # H(Xi|Xi-2,Xi-1)
    I = H_unigram + H_bigram + H_trigram * (len(text) - 2)
    return I


def compress_zip(input_path: str, output_path: str):
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(input_path, os.path.basename(input_path))


def compress_gzip(input_path: str, output_path: str):
    with open(input_path, "rb") as f_in, gzip.open(output_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def compress_bzip2(input_path: str, output_path: str):
    with open(input_path, "rb") as f_in, bz2.open(output_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def compress_xz(input_path: str, output_path: str):
    with open(input_path, "rb") as f_in, lzma.open(output_path, "wb", format=lzma.FORMAT_XZ) as f_out:
        shutil.copyfileobj(f_in, f_out)


def compress_zlib(input_path: str, output_path: str):
    data = open(input_path, "rb").read()
    with open(output_path, "wb") as f_out:
        f_out.write(zlib.compress(data, level=9))


def compress_all(input_path: str) -> dict[str, int]:
    base = os.path.splitext(input_path)[0]
    results = {}

    algorithms = {
        "zip":   (compress_zip,   f"{base}_compressed.zip"),
        "gzip":  (compress_gzip,  f"{base}_compressed.gz"),
        "bzip2": (compress_bzip2, f"{base}_compressed.bz2"),
        "xz":    (compress_xz,    f"{base}_compressed.xz"),
        "zlib":  (compress_zlib,  f"{base}_compressed.zlib"),
    }

    for name, (func, out_path) in algorithms.items():
        func(input_path, out_path)
        results[name] = os.path.getsize(out_path)
    return results


_B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def encode_base64_manual(data: bytes) -> str:
    
    result = []
    padding = 0

    for i in range(0, len(data), 3):
        chunk = data[i:i+3]

        if len(chunk) < 3:
            padding = 3 - len(chunk)
            chunk = chunk + b'\x00' * padding

        n = (chunk[0] << 16) | (chunk[1] << 8) | chunk[2]

        b0 = (n >> 18) & 0x3F
        b1 = (n >> 12) & 0x3F
        b2 = (n >>  6) & 0x3F
        b3 =  n        & 0x3F

        result.extend([_B64_CHARS[b0], _B64_CHARS[b1],
                        _B64_CHARS[b2], _B64_CHARS[b3]])

    for i in range(padding):
        result[-(i + 1)] = '='

    return ''.join(result)


def verify_base64(data: bytes) -> bool:
    import base64
    our_result = encode_base64_manual(data)
    lib_result = base64.b64encode(data).decode("ascii")
    return our_result == lib_result


def analyze_file(path: str):
    print("=" * 65)
    print(f"ФАЙЛ: {path}")
    print("=" * 65)

    text = read_file(path)
    raw_bytes = read_file_bytes(path)
    file_size_bytes = os.path.getsize(path)

    print(f"\n  Розмір файлу:       {file_size_bytes} байт")
    print(f"  Кількість символів: {len(text)}")
    print(f"  Унікальних символів: {len(set(text))}")

    alphabet = sorted(set(text), key=lambda c: (not c.isalpha(), c.lower()))
    WHITESPACE_NAMES = {' ': '<пробіл>', '\n': '<новий рядок>',
                        '\r': '<CR>', '\t': '<таб>'}
    alphabet_display = [WHITESPACE_NAMES.get(c, c) for c in alphabet]

    print(f"\n Алфавіт ({len(alphabet)} символів) ")
    chunk_size = 20
    for i in range(0, len(alphabet_display), chunk_size):
        print("  " + "  ".join(alphabet_display[i:i + chunk_size]))

    freqs = calc_frequencies(text)
    SKIP_CHARS = {' ', '\n', '\r', '\t'}
    visible_freqs = {c: p for c, p in freqs.items() if c not in SKIP_CHARS}

    print("\n Топ символів за частотою (без пробілів і переносів)")
    print(f"  {'Символ':<10} {'Частота':>10}")
    for char, prob in sorted(visible_freqs.items(), key=lambda x: -x[1]):
        print(f"  {char:<10} {prob:>10.5f}")    

    
    H_unigram = calc_entropy(freqs)
    print(f"\n Ентропія ")
    print(f"  Ентропія алфавіту H (унограми):  {H_unigram:.4f} біт/символ")

    H_bigram  = calc_bigram_conditional_entropy(text)
    H_trigram = calc_trigram_conditional_entropy(text)
    print(f"  Умовна ентропія біграм  H(Xi|Xi-1):       {H_bigram:.4f} біт/символ")
    print(f"  Умовна ентропія триграм H(Xi|Xi-2,Xi-1):  {H_trigram:.4f} біт/символ")

    I_unigram = calc_information_unigram(text, freqs)         
    I_trigram = calc_information_trigram(text)                

    I_unigram_bytes = I_unigram / 8
    I_trigram_bytes = I_trigram / 8

    print(f"\n Кількість інформації ")
    print(f"  На основі унограм:  {I_unigram:.1f} біт  = {I_unigram_bytes:.1f} байт")
    print(f"  На основі триграм:  {I_trigram:.1f} біт  = {I_trigram_bytes:.1f} байт")
    print(f"  Реальний розмір файлу:            {file_size_bytes:.1f} байт")
    print(f"\n  Різниця (уні - реальний):  {I_unigram_bytes - file_size_bytes:+.1f} байт")
    print(f"  Різниця (три - реальний):  {I_trigram_bytes  - file_size_bytes:+.1f} байт")

    print(f"\n Стиснення ")
    compressed = compress_all(path)
    best_algo = min(compressed, key=compressed.get)
    best_size  = compressed[best_algo]

    print(f"  {'Алгоритм':<10} {'Розмір (байт)':>14}  {'% від оригіналу':>16}")
    for algo, size in compressed.items():
        pct = size / file_size_bytes * 100
        print(f"  {algo:<10} {size:>14}   {pct:>14.1f}%")

    print(f"\n  Найкращий алгоритм: {best_algo} ({best_size} байт)")

    print(f"\n Base64 кодування")

    b64_encoded = encode_base64_manual(raw_bytes)
    b64_bytes = b64_encoded.encode("ascii")
    b64_size = len(b64_bytes)

    is_correct = verify_base64(raw_bytes)
    print(f"  Коректність (порівн. з бібліотекою): {'Порядок' if is_correct else 'ПОМИЛКА'}")
    print(f"  Розмір Base64 файлу: {b64_size} байт")
    print(f"  Збільшення:          {b64_size / file_size_bytes:.3f}x  ")

    b64_text = b64_encoded
    b64_freqs = calc_frequencies(b64_text)
    H_b64 = calc_entropy(b64_freqs)
    I_b64_bytes = H_b64 * len(b64_text) / 8
    print(f"  Ентропія Base64 тексту:        {H_b64:.4f} біт/символ")
    print(f"  Кількість інформації (Base64): {I_b64_bytes:.1f} байт")
    print(f"  Кількість інформації (оригін): {I_unigram_bytes:.1f} байт")
    print(f"  Різниця:                       {I_b64_bytes - I_unigram_bytes:+.1f} байт")
    print()

    best_compressed_path = os.path.splitext(path)[0] + f"_compressed.{best_algo.replace('bzip2','bz2').replace('zlib','zlib')}"
    ext_map = {"zip": "zip", "gzip": "gz", "bzip2": "bz2", "xz": "xz", "zlib": "zlib"}
    best_compressed_path = os.path.splitext(path)[0] + f"_compressed.{ext_map[best_algo]}"

    if os.path.exists(best_compressed_path):
        compressed_raw = read_file_bytes(best_compressed_path)
        b64_of_compressed = encode_base64_manual(compressed_raw)
        b64_compressed_size = len(b64_of_compressed.encode("ascii"))

        b64c_freqs = calc_frequencies(b64_of_compressed)
        H_b64c = calc_entropy(b64c_freqs)
        I_b64c_bytes = H_b64c * len(b64_of_compressed) / 8

        print(f" Base64 стисненого файлу ({best_algo}) ")
        print(f"  Розмір стисненого файлу:       {best_size} байт")
        print(f"  Розмір Base64(стиснений):      {b64_compressed_size} байт")
        print(f"  Ентропія:                      {H_b64c:.4f} біт/символ")
        print(f"  Кількість інформації:          {I_b64c_bytes:.1f} байт")
        print(f"\n  Порівняння кількості інформації:")
        print(f"    Оригінал:               {I_unigram_bytes:.1f} байт")
        print(f"    Base64(оригінал):       {I_b64_bytes:.1f} байт")
        print(f"    Base64(стиснений):      {I_b64c_bytes:.1f} байт")
    print()



def main():
    if len(sys.argv) < 2:
        print("Використання: python lab1_information.py starwars4.txt, грібництво.txt, єжилі_ішби.txt")
        sys.exit(1)

    files = sys.argv[1:]
    for path in files:
        if not os.path.exists(path):
            print(f"[!] Файл не знайдено: {path}")
            continue
        analyze_file(path)


if __name__ == "__main__":
    main()