"""Build PDF with ProgramFlow paper (base64-embedded figures)."""
import re, os, subprocess, base64
BASE = '/Users/minwooryu/geoflow_real'

with open(f'{BASE}/paper.md') as f:
    md = f.read()

fig_map = {
    'Figure 1': 'paper_figures/fig1_controls.png',
    'Figure 2': 'paper_figures/fig_gse213753_cells.png',
    'Figure 3': 'paper_figures/fig_gse200981_branches.png',
    'Figure 4': 'paper_figures/fig_gse147405_inhibitors.png',
    'Figure 5': 'paper_figures/fig_gse114397_comparison.png',
}

# Convert images to base64 data URIs
img_b64 = {}
for key, relpath in fig_map.items():
    fp = f'{BASE}/{relpath}'
    if os.path.exists(fp):
        with open(fp, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
            # All are PNG
            img_b64[key] = f'data:image/png;base64,{b64}'
        print(f"  {key}: {os.path.getsize(fp)//1024} KB -> base64 ({len(b64)//1024} KB)")

# Replace figure captions with wrapped HTML figures using data URIs
lines = md.split('\n')
new_lines = []
for line in lines:
    matched_key = None
    for key in fig_map:
        if key in line and line.strip().startswith('**Figure'):
            matched_key = key
            break
    if matched_key and matched_key in img_b64:
        new_lines.append(f'<figure style="page-break-inside:avoid;break-inside:avoid;margin:0.5cm 0;text-align:center;">')
        new_lines.append(line)
        new_lines.append(f'<img src="{img_b64[matched_key]}" style="max-width:90%;height:auto;display:block;margin:0.3cm auto;">')
        new_lines.append('</figure>')
        new_lines.append('')
    else:
        new_lines.append(line)

md = '\n'.join(new_lines)

result = subprocess.run(['pandoc', '-f', 'markdown+tex_math_dollars+raw_html', '-t', 'html',
    '--mathjax', '--standalone', '--metadata', 'title=ProgramFlow'],
    input=md, capture_output=True, text=True, cwd=BASE)
html = result.stdout

css = """@page{size:A4;margin:2.2cm 1.8cm}
body{font-family:"Times New Roman",Georgia,serif;font-size:11pt;line-height:1.55;color:#1a1a1a;max-width:100%!important}
h1{font-size:17pt;text-align:center;margin-bottom:.4cm}
h2{font-size:13.5pt;margin-top:.8cm;border-bottom:1px solid #333;padding-bottom:2pt;page-break-after:avoid}
h3{font-size:12pt;margin-top:.5cm}
p{text-align:justify;margin:.15cm 0}
figure{page-break-inside:avoid;break-inside:avoid;margin:0.5cm 0;text-align:center}
figure img{max-width:90%;height:auto;display:block;margin:0.3cm auto}
figure figcaption,figure p{font-size:10pt;font-weight:bold;text-align:left;margin:0.1cm 0}
img{max-width:90%;height:auto;display:block;margin:.3cm auto;page-break-inside:avoid}
table{border-collapse:collapse;margin:.3cm auto;font-size:9.5pt;page-break-inside:avoid}
th,td{border:1px solid #888;padding:3pt 7pt}th{background:#eee;font-weight:bold}
pre{background:#f5f5f5;padding:7pt;font-size:8.5pt;overflow-x:auto;border-left:3px solid #aaa}
code{font-size:9pt;background:#f5f5f5;padding:1pt 3pt}
blockquote{border-left:3px solid #ccc;padding-left:10pt;color:#555}"""
html = html.replace('</head>', f'<style>{css}</style></head>')

# Post-process: add inline styles to pandoc-generated figure tags
html = html.replace('<figure>', '<figure style="page-break-inside:avoid;break-inside:avoid;margin:0.5cm 0;text-align:center;">')

with open(f'{BASE}/paper_final.html', 'w') as f:
    f.write(html)

imgs = html.count('<img ')
print(f'HTML: {len(html):,} chars, {imgs} images (base64-embedded)')

subprocess.run(['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '--headless','--disable-gpu','--no-sandbox',
    f'--print-to-pdf={BASE}/ProgramFlow_ODE_paper.pdf',
    '--no-pdf-header-footer','--virtual-time-budget=20000',
    f'file://{BASE}/paper_final.html'], capture_output=True, timeout=60)

with open(f'{BASE}/ProgramFlow_ODE_paper.pdf','rb') as f:
    pages = len(re.findall(b'/Type\\s*/Page[^s]', f.read()))
print(f'PDF: {pages} pages')
