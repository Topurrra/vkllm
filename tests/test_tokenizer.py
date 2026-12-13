"""Compare the C tokenizer with the reference Hugging Face tokenizer on many texts.
usage: python test_tokenizer.py VKLLM_EXE MODEL.vklm tokenizer.json"""
import glob, os, random, subprocess, sys, tempfile
from tokenizers import Tokenizer

exe, model, tok_json = sys.argv[1:4]
ref = Tokenizer.from_file(tok_json)
cases = [
    "Hello, world!", "I'm sure they'll say we'd've DONE it. IT'S OK", "  leading spaces", "trailing spaces   ",
    "tabs\tand\nnewlines\r\n\r\nmore\n\n\n", "numbers 1234567 3.14159 -42 1e10 ١٢٣", "日本語のテキストと中文混合",
    "emoji 👍🏽 👨‍👩‍👧 🇬🇪", "Ελληνικά, русский, ქართული, עברית, العربية", "combining: é ä कि",
    "code: def f(x):\n    return x**2  # comment\n",
    "   \n  \n\t x", "a  b   c    d", "''''  '' 's 'S 'll 'LL 'Re", "!!!??? ... --- ***\n\n", "https://example.com/a?b=c&d=e",
    " nbsp em space　ideographic", "x" * 3000, " " * 50 + "end", "mixed123abc456", "ﬁ ligature ﬀ Ⅻ ⅷ ½",
]
# realistic text: python sources and docs from this machine
files = glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))[:40]
random.seed(0)
for f in files:
    s = open(f, encoding="utf-8", errors="ignore").read()
    for _ in range(3):
        i = random.randrange(max(1, len(s) - 2000)); cases.append(s[i:i + 2000])
# random unicode soup
for _ in range(100):
    cases.append("".join(chr(random.choice([random.randrange(32, 127), random.randrange(0xA0, 0x3000), random.randrange(0x4E00, 0x9FFF),
                                            random.randrange(0x1F300, 0x1FAFF), 10, 32, 32])) for _ in range(random.randrange(1, 300))))
# Control tokens typed as text stay text in vkllm (by design); Hugging Face would turn them into
# control ids. Texts that contain one are left out of the comparison (MiniCPM5 has <arguments>, <param, ...).
import json
ctrl = [a["content"] for a in json.load(open(tok_json, encoding="utf-8")).get("added_tokens", []) if a.get("special")]
cases = [c for c in cases if not any(t in c for t in ctrl)]
qwen = ref.get_vocab_size() > 200000   # the official encoder example below is for the Qwen vocabulary
bad = 0
with tempfile.TemporaryDirectory() as d:
    for i, c in enumerate(cases):
        p = os.path.join(d, "t.txt")
        open(p, "w", encoding="utf-8", newline="").write(c)
        out = subprocess.run([exe, "-m", model, "-t", "1", "-c", "16", "--tokenize-file", p], capture_output=True, text=True).stdout
        got = [int(x) for x in out.split()]
        want = ref.encode(c, add_special_tokens=False).ids
        if got != want:
            bad += 1
            if bad <= 5:
                print("MISMATCH case %d: %r\n  want %s\n  got  %s" % (i, c[:80], want[:30], got[:30]))
    # User text is data: tags like <think> inside it must NOT become control tokens.
    # Expected ids are the official Qwen4 encoder's output (README-tokenizer.md of the model).
    p = os.path.join(d, "t.txt")
    if not qwen:
        print("%d / %d texts tokenized identically" % (len(cases) - bad, len(cases)))
        sys.exit(1 if bad else 0)
    open(p, "w", encoding="utf-8").write("Write a Python function to merge two sorted linked lists. <think>")
    out = subprocess.run([exe, "-m", model, "-t", "1", "-c", "16", "--tokenize-file", p], capture_output=True, text=True).stdout
    want = [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29]
    if [int(x) for x in out.split()] != want:
        bad += 1; print("MISMATCH official Qwen4 encoder example")
    cases.append("official example")
print("%d / %d texts tokenized identically" % (len(cases) - bad, len(cases)))
sys.exit(1 if bad else 0)
