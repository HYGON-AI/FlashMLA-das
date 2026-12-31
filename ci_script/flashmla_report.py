"""Build an offline FlashMLA report from one optest run."""
import csv
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import PackageNotFoundError, version
from platform import python_version
from subprocess import run as execute
from html import escape
from pathlib import Path
from statistics import median


def h(value):
    return escape(str(value))


def table(headers, rows):
    head = ''.join(f'<th>{h(x)}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{h(v)}</td>' for v in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def stats(rows, field, scale=1):
    vals = []
    for row in rows:
        try:
            n = float(row.get(field, '')) * scale
        except (TypeError, ValueError):
            continue
        if math.isfinite(n):
            vals.append(n)
    if not vals:
        return '—'
    return ' / '.join(f'{n:,.2f}' for n in (min(vals), median(vals), max(vals)))


def report(run, dest, rc=None):
    data = json.loads((run / '.optest-results.json').read_text())
    if data['operator'] != 'flashmla':
        raise ValueError('不是 FlashMLA 结果')
    logs = Path('/op_test_log/flashmla') / run.name
    acc = data.get('acc', {}).get('rows', [])
    per = data.get('per', {}).get('tests', [])
    suite = ET.Element("testsuite", name="flashmla")
    passed = {"acc": 0, "per": 0}
    skipped_count = 0
    sections, errors, samples, metrics, skipped, missing = [], [], [], [], [], []
    for mode, items in [('acc', acc), ('per', per)]:
        rows = []
        for item in items:
            name = item['name']
            log = logs / mode / (name + '.log')
            raw = log.read_text(errors='replace') if log.is_file() else ''
            lines = re.sub(r'\x1b\[[0-9;]*m', '', raw).strip().splitlines()
            if not lines:
                missing.append(name)
            skip = sum(map(int, re.findall(r'OK \(skipped=(\d+)\)', raw)))
            ran = re.findall(r'Ran (\d+) tests?', raw)
            note = f'unittest 运行 {ran[-1]} 项' if ran else ''
            if skip:
                skipped.append((name, note, skip))
                note += f'，跳过计数 {skip}'
            if mode == 'acc':
                status = '失败' if item['failed'] else ('跳过' if not item['passed'] else '通过')
                counts = f"{item['passed']} / {item['failed']} / {item['skipped']}"
            else:
                status = item['status']
                counts = '—'
            case = ET.SubElement(suite, "testcase", classname=f"flashmla.{mode}",
                                 name=name, time=str(item.get("duration_s") or 0))
            if status in ("通过", "PASS"):
                passed[mode] += 1
            elif status in ("跳过", "SKIP"):
                skipped_count += 1
                ET.SubElement(case, "skipped")
            else:
                ET.SubElement(case, "failure", message="See HTML report for details")
            tail = ' · '.join(x.strip() for x in lines[-2:] if x.strip())[-180:]
            rows.append([name, status, counts, item.get('duration_s', '—'), note or tail or '无日志'])
            if status in ('通过', 'PASS', '跳过', 'SKIP'):
                continue
            idx = next((i for i in range(len(lines)-1, -1, -1) if 'Traceback (' in lines[i]), len(lines))
            params = next((x for x in reversed(lines[:idx]) if 'TestParam(' in x), '')
            progress = next((x for x in reversed(lines[:idx]) if re.search(r'\[\d+/\d+', x)), '')
            trace = '\n'.join(lines[max(0, min(idx, len(lines)-8)):])[-6000:]
            oom = re.search(r'Tried to allocate ([\d.]+ \wiB).*?of which ([\d.]+ \wiB) is free', trace)
            reason = f'显存不足 · 申请 {oom[1]}，可用 {oom[2]}' if oom else '请核对下方日志'
            if oom and ('generate_one_k_scope' in trace or '_randperm_batch' in trace):
                reason += '。异常发生在生成测试输入时，尚未完成该组数值校验。'
            errors.append(f'<article><h3>{h(name)}</h3><b>{h(reason)}</b><pre>{h(progress)}\n{h(params)}</pre>'
                          f'<details><summary>查看异常堆栈与日志路径</summary><pre>{h(log)}\n{h(trace)}</pre></details></article>')
        if rows:
            sections.append(f'<h2>{"准确性" if mode=="acc" else "性能"} · {len(rows)} 个脚本</h2>'
                            + table(['脚本', '状态', '通过 / 失败 / 跳过', '秒', '日志摘要'], rows))
    for file in sorted(run.glob('*.csv')):
        with file.open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            rows = list(reader)
            fields = reader.fieldnames or []
        timing = stats(rows, 'time_ms', 1000) if 'time_ms' in fields else stats(rows, 'time_us')
        metrics.append([file.name, len(rows), timing, stats(rows, 'tflops'), stats(rows, 'speedup')])
        if rows:
            samples.append(f'<details><summary>{h(file.name)} · {len(rows)} 行</summary>'
                           + table(fields, ([r.get(k) for k in fields] for r in rows)) + '</details>')
    a = data.get('acc', {}).get('summary', {})
    p = data.get('per', {}).get('summary', {})
    problems = []
    if rc:
        problems.append(f"optest exit {rc}")
    for mode, summary in [("acc", a), ("per", p)]:
        if not passed[mode]:
            problems.append(f"{mode}: no passing scripts")
        if summary.get("failed") and not suite.findall(f"./testcase[@classname='flashmla.{mode}']/failure"):
            problems.append(f"{mode}: failures in summary")
    if problems:
        case = ET.SubElement(suite, "testcase", classname="flashmla.ci", name="optest")
        ET.SubElement(case, "error", message=", ".join(problems))
    suite.attrib.update(tests=str(len(suite)), failures=str(len(errors)),
                        skipped=str(skipped_count), errors=str(int(bool(problems))))
    dest.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(dest / "junit.xml", encoding="utf-8", xml_declaration=True)
    bad = errors or problems
    verdict = '未全部通过' if bad else ('已记录阶段通过' if acc or per else '无测试明细')
    count = sum(m[1] for m in metrics)
    empty = len(metrics) - len(samples)
    pct = f"{p['passed']/p['total']:.1%}" if p.get('total') else '—'
    cards = [('准确性 · 通过 / 总数', f"{a.get('passed','—')} / {a.get('total','—')}"),
             ('性能脚本 · 通过 / 总数', f"{p.get('passed','—')} / {p.get('total','—')}"),
             ('性能脚本成功率', pct), ('性能数据行', f'{count:,}')]
    body = ''.join(f'<div><small>{k}</small><strong>{v}</strong></div>' for k,v in cards)
    page = STYLE + f"""<header>FLASHMLA-DAS　 /　 {h(data.get('architecture'))}　 /　 {h(data.get('updated'))}
    <h1>测试报告　{verdict}</h1>{h(', '.join(problems))}<br>{h(data.get('branch'))}　·　{h(data.get('commit'))}</header>
    <main><section>{body}</section>
    <p>准确性框架统计　失败 {a.get('failed','—')}，跳过 {a.get('skipped','—')}。性能脚本失败 {p.get('failed','—')}。
    CSV 共 {len(metrics)} 份，其中 {empty} 份无数据。{'原命令退出码 '+str(rc) if rc is not None else '历史结果回放，未重新执行测试。'}</p>
    <p>准确性按 optest 计数，部分脚本按进程退出状态计为一项。脚本执行完成不代表每个参数都已验证。各阶段单独统计。</p>"""
    env = [['Python', python_version()]]
    for package in ['torch', 'triton', 'flash_mla', 'numpy', 'pandas', 'optest']:
        try:
            env.append([package, version(package)])
        except PackageNotFoundError:
            pass
    try:
        dcc = execute(['hipcc', '--version'], capture_output=True, text=True)
        if dcc.stdout:
            env.append(['hipcc', dcc.stdout.splitlines()[0]])
    except FileNotFoundError:
        pass
    page += '<h2>环境快照</h2><p>以下版本在生成报告时读取。回放历史结果时，以原始构建记录为准。</p>' + table(['组件','版本或名称'], env)
    if missing:
        page += '<p>缺失或空日志：' + h(', '.join(missing)) + '</p>'
    if errors:
        page += '<h2>异常定位</h2>' + ''.join(errors)
        if any('显存不足' in x for x in errors):
            page += '<p>建议在空闲卡上串行复测以上显存不足项，保留 seed 和输入形状，核对退出码、精度检查与 CSV。现有日志无法确定其他进程的占用。</p>'
    if skipped:
        page += f'<h2>底层跳过记录 · {sum(s[2] for s in skipped)}</h2><p>可包含整类跳过，与框架统计粒度不同，不可直接相减。运行 0 项的脚本不能作为功能通过依据。</p>'
        page += table(['脚本','日志记录','跳过计数'], skipped)
    page += '<input type="search" placeholder="筛选下方表格中的脚本、形状或参数" aria-label="筛选表格" oninput="filterRows(this.value)">'
    page += ''.join(sections)
    if metrics:
        page += '<h2>性能分布</h2><p>每格依次为最小值 / 中位数 / 最大值。耗时已统一为微秒。加速比取自 CSV 的 speedup 列。形状和计时范围不同，不作跨文件排名或版本回退判断。</p>'
        page += table(['文件','行数','耗时 μs','TFLOP/s','加速比'], metrics)
        page += '<h2>逐行参数与测量值</h2>' + ''.join(samples)
    page += f'<h2>原始记录</h2><pre>{h(run)}/.optest-results.json\n{h(logs)}/{{acc,per}}/</pre></main>'
    out = dest / (run.name + '.html')
    out.write_text(page + '</html>', encoding='utf-8')
    print('FlashMLA 详细报告', out)
    if bad:
        raise SystemExit(1)


STYLE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FlashMLA-das 测试报告</title><style>
body{margin:0;background:#f4f7fa;color:#19344a;font:15px/1.65 system-ui,sans-serif}
header{background:#123451;color:white;padding:32px 5%;overflow-wrap:anywhere}
h1{margin:8px 0;font-size:30px}main{margin:24px auto;width:90%;max-width:1480px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
section div,article,details{background:white;border:1px solid #dae4ec;border-radius:9px;padding:16px;margin:5px 0}
strong{display:block;color:#006e69;font-size:28px}article{border-left:5px solid #cc5427}h3{margin:0;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 monospace}h2{margin-top:32px;font-size:21px}
summary{cursor:pointer;color:#006e69;overflow-wrap:anywhere}.scroll{overflow:auto;max-height:65vh}
table{border-collapse:collapse;width:100%;background:white;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px;border-bottom:1px solid #dee8ef;white-space:nowrap}
th{position:sticky;top:0;background:#244a66;color:white}tr:nth-child(even){background:#eaf1f6}
tr:hover{background:#d6f2ed}input{width:100%;padding:12px;border:1px solid #aec5d5;border-radius:6px}
@media print{.scroll{max-height:none;overflow:visible}td,th{white-space:normal;overflow-wrap:anywhere}input{display:none}}
</style><script>function filterRows(v){for(const row of document.querySelectorAll('tbody tr'))row.hidden=!row.textContent.toLowerCase().includes(v.toLowerCase())}</script>"""


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else None)
