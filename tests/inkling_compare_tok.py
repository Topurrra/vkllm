"""Tokenizer parity: llama.cpp's /tokenize against vkllm --tokenize-file on tricky text (the Inkling-2 pre-tokenizer).

  python tests/inkling_compare_tok.py bin\vkllm.exe inkling-2-mini-q4.vklm [http://127.0.0.1:8671]

Every line of CASES is one text; the ids must be identical. Needs a llama-server running the same model (see README)."""
import json, os, subprocess, sys, tempfile, urllib.request

exe, model = sys.argv[1:3]
srv = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8671"
CASES = [
    "Hello, world! This is a simple test.",
    "The quick brown fox jumps over the lazy dog.",
    "I'm sure we'll see what they've done; it's THEIR problem, isn't it? YOU'RE right.",
    "CamelCaseWord HTTPServer parseHTTPResponse snake_case_name kebab-case-name",
    "ALLCAPS lowercase MiXeD Title Case Ünïcödé ÉCOLE école naïve café",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "Numbers: 1 12 123 1234 12345 123456 3.14159 1,000,000 0x7FFF 2026-12-13",
    "  leading spaces, trailing spaces   \n\n\nmultiple newlines\n \n tabs\tand\tspaces  ",
    "Punctuation!!! ??? ... --- === /// \\\\ \"quotes\" 'single' (parens) [brackets] {braces} <angle> #hash @at $dollar %percent ^caret &amp *star",
    "中文测试：北京是中华人民共和国的首都。日本語のテスト。한국어 테스트. Привет, мир! مرحبا بالعالم",
    "emoji 😀 and symbols ∑ ∫ ≈ ≠ → ← ♥ € £ ¥ © ® ™",
    "url https://example.com/path/to/page?query=1&other=two#fragment and email someone@example.com",
    "a\n\n\n  \n b \r\n c\r\nd",
    "   ",
    "x",
    "don't DON'T Don't 'tis 'twas rock'n'roll o'clock",
]
def post(path, obj):
    req = urllib.request.Request(srv + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))
bad = 0
d = tempfile.mkdtemp()
for i, text in enumerate(CASES):
    ref = post("/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"]
    p = os.path.join(d, "t%d.txt" % i)
    open(p, "wb").write(text.encode("utf-8"))
    r = subprocess.run([exe, "-m", model, "--gpu", "0", "--tokenize-file", p], capture_output=True)
    mine = [int(x) for x in r.stdout.split()]
    ok = ref == mine
    bad += not ok
    print("%-3s case %2d: %3d tokens%s" % ("ok" if ok else "BAD", i, len(ref), "" if ok else "  ref %s\n%s mine %s" % (ref[:30], " " * 12, mine[:30])))
print("FAIL" if bad else "OK: all texts tokenize the same as llama.cpp")
sys.exit(1 if bad else 0)
