"""The first prompt vkllm writes (system + user + start of the answer) against the model's official
chat template, token for token, with thinking on and off.
usage: python test_chat_template.py VKLLM_EXE MODEL.vklm tokenizer.json chat_template.jinja"""
import os, subprocess, sys, tempfile
import jinja2
from tokenizers import Tokenizer

exe, model, tok_json, tpl_path = sys.argv[1:5]
ref = Tokenizer.from_file(tok_json)
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
tpl = env.from_string(open(tpl_path, encoding="utf-8").read())
bad = 0
with tempfile.TemporaryDirectory() as d:
    ini = os.path.join(d, "empty.ini"); open(ini, "w").close()
    out = os.path.join(d, "ids.txt")
    for system in ("", "You are a helpful assistant."):
        for think in (True, False):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "What is 12345 + 678?"}]
            text = tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=think, bos_token="<s>", tools=None)
            want = ref.encode(text, add_special_tokens=False).ids
            subprocess.run([exe, "--config", ini, "-m", model, "-t", "1", "-c", "256", "-s", system, "--effort", "on" if think else "off",
                            "-p", "What is 12345 + 678?", "--prompt-dump", out], capture_output=True)
            got = [int(x) for x in open(out).read().split()] if os.path.exists(out) else []
            same = got == want
            bad += not same
            print("   system %-3s thinking %-3s %s" % ("yes" if system else "no", "on" if think else "off", "same" if same else "DIFFERENT"))
            if not same:
                print("     want", [ref.id_to_token(i) for i in want])
                print("     got ", [ref.id_to_token(i) for i in got])
sys.exit(1 if bad else 0)
