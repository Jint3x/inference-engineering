"""Can the model read and write <s> and </s>? Small tasks, each answered greedily and three times at random: plain_s.py PORT [tasks to skip]"""
import json, re, sys, urllib.request
F = '```python\n%s\n```'
ROW = "PATTERN = r'(?:(?P<h>\\d+)h)?(?:(?P<m>\\d+)m)?(?:(?P<s>\\d+)s)?'"
def groups(text):
    for p in re.findall(r"""r?(['"])(.*?\(\?P.*?)\1""", text):
        try:
            m = re.fullmatch(p[1], '1h2m3s')
            if m and [int(re.sub(r'\D', '', m[k])) for k in 'hms'] == [1, 2, 3]: return True
        except Exception: pass
    return False
TASKS = [
    ("copy a pattern", "Repeat this line exactly, nothing else:\n" + F % ROW, lambda a: ROW in a),
    ("copy HTML", "Repeat this line exactly, nothing else:\n<p>Now <b>new</b>, was <s>old</s> and <i>used</i></p>", lambda a: "<p>Now <b>new</b>, was <s>old</s> and <i>used</i></p>" in a),
    ("write HTML", "Write HTML that strikes through the word old with the s tag. Only the HTML.", lambda a: '<s>old</s>' in a),
    ("write a pattern", "Write a Python regular expression with the named groups h, m and s, for the numbers in durations such as 1h2m3s, where every part is optional. Give only one line of code.", groups),
    ("name the group", F % ROW + "\nWhat are the names of the three groups in this pattern? Answer with the three names, separated by commas, nothing else.", lambda a: re.sub(r"[\s`'\"*.]", '', a) == 'h,m,s'),
    ("name the tag", "<p>Now <b>new</b>, was <s>old</s> and <i>used</i></p>\nWhich HTML element is around the word \"old\"? Answer with the name of the element only.", lambda a: re.sub(r'[^A-Za-z]', ' ', a).split()[-1:] == ['s']),
    ("change a pattern", F % ROW + "\nReplace every \\d with [0-9] in this line and give only the changed line.", lambda a: ROW.replace('\\d', '[0-9]') in a),
    ("replace a tag", "Replace the s element by a del element and give only the changed line:\n<li><s>Buy milk</s> <b>Buy bread</b></li>", lambda a: '<li><del>Buy milk</del> <b>Buy bread</b></li>' in a),
]
total = 0
skip = sys.argv[2:]
TASKS = [t for t in TASKS if t[0] not in skip]
for name, ask, good in TASKS:
    row = []
    for body in [{'temperature': 0}] + [{'temperature': 1.0, 'top_p': 0.95, 'seed': n} for n in (1, 2, 3)]:
        body = dict(body, messages=[{'role': 'user', 'content': ask}], max_tokens=1500, cache_prompt=False)
        c = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{sys.argv[1]}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})))['choices'][0]
        answer = c['message'].get('content') or ''; ok = bool(good(answer)); total += ok; row.append('right' if ok else f"WRONG ({c['finish_reason']}) {answer[-110:]!r}")
    print(f'{name}:', ' | '.join(row), flush=True)
print(f'{total} of {4 * len(TASKS)} right')
