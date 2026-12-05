"""Render the shared research update for the repository and public information page."""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'report/research_updates_2026_11_18'
content = json.loads((DATA / 'content.json').read_text())
catalog = json.loads((DATA / 'catalog.json').read_text())
repo = content['repo_url']
esc = html.escape
md = ['# Research and experiment history', '', content['status'], '', '[Live demo](https://guitar-chord-tab-creator.vercel.app) · [Detailed Google Doc](' + content['doc_url'] + ')', '']
page = [
    '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#141110"><title>Research history · Fret Lab</title><link rel="stylesheet" href="/style.css"><link rel="stylesheet" href="/studio-shell.css"><link rel="stylesheet" href="/studio-research.css"></head><body class="research-page research-archive">',
    '<a class="skip" href="#archive-main">Skip to the main content</a>',
    '<header class="mast"><div class="wrap mast-inner"><a class="wordmark" href="/" aria-label="Fret Lab home"><span class="pick" aria-hidden="true"></span>Fret<span class="lab">Lab</span></a><nav aria-label="Main"><a href="/">Performance</a><a href="/upload.html">Upload</a><a href="/about.html" aria-current="location">Results</a><a href="/challenge.html">Challenge</a></nav></div></header>',
    '<main class="research" id="archive-main" tabindex="-1"><h1>Research &amp; experiment history</h1>',
    '<p>Archive through November 18, 2026. <a href="/research.html#evidence">See the later test results</a>.</p>',
]
for line in content['status'].strip().split('\n')[1:]:
    page.append('<p>' + esc(line) + '</p>')
page.append('<nav aria-label="Research sections"><ul>')
for phase in content['phases']:
    page.append(f'<li><a href="#phase-{phase["index"]}">{esc(phase["title"])}</a></li>')
page.append('<li><a href="#evidence">Complete evidence index</a></li></ul></nav>')
for phase in content['phases']:
    md += ['## ' + phase['title'], '', phase['text'], '']
    page.append(f'<details id="phase-{phase["index"]}" class="research-disclosure"><summary><h2>{esc(phase["title"])}</h2></summary>')
    page.extend('<p>' + esc(p) + '</p>' for p in phase['text'].split('\n'))
    page.append('</details>')
md += ['## Complete evidence index', '', f'{len(catalog)} evidence directories; this is not a model-iteration count. Raw media stay private. Repository links require access to the private GitHub repository.', '']
page.append(f'<section id="evidence"><h2>Complete evidence index</h2><p>{len(catalog)} evidence directories, including rejected experiments and engineering/data investigations. This is not a count of trained models. Evidence links require access to the private GitHub repository; raw media are not hosted here.</p><ol>')
paths = set()
for entry in catalog:
    assert entry['path'] not in paths
    paths.add(entry['path'])
    for evidence in entry['evidence']:
        assert (ROOT / evidence).is_file(), evidence
    target = entry['evidence'][0]
    url = repo + '/blob/main/' + target
    md.append(f'- [{entry["title"]}]({url}) — `{entry["path"]}`')
    page.append(f'<li><a href="{esc(url, quote=True)}">{esc(entry["title"])}</a><small>{esc(entry["path"])}</small></li>')
tracked = __import__('subprocess').check_output(['git', 'ls-files', 'results'], cwd=ROOT, text=True).splitlines()
def in_archive(path):
    date = re.search(r'(\d{4}_\d{2}_\d{2})(?:/|$)', path)
    return date is None or date.group(1) <= '2026_11_18'

required = {str(Path(p).parent) for p in tracked if in_archive(p) and Path(p).name in {'README.md', 'selection.json', 'declaration.json', 'decision.json', 'history.json', 'results.json', 'comparison.json'}}
assert paths == required, 'Refresh the evidence catalog when new investigations are added'
page.append('</ol></section></main><footer><div class="wrap"><a class="wordmark" href="/" aria-label="Fret Lab home">Fret<span class="lab">Lab</span></a><p>Updated November 18, 2026 · Model unchanged</p><a href="/research.html">Back to the research</a></div></footer></body></html>')
(ROOT / 'report/RESEARCH_LOG.md').write_text('\n'.join(md) + '\n')
(ROOT / 'web/research-history.html').write_text('\n'.join(page) + '\n')
print(f'Rendered {len(content["phases"])} update sections and {len(catalog)} evidence entries')
