from pathlib import Path
from decimal import Decimal
from itertools import product
from collections import Counter, defaultdict
from statistics import median
import json
import math
import xml.etree.ElementTree as ET

ROOT = Path(r'C:\Users\pc\Desktop\NewFTMOProp\Gold\D_Sets\Breakout\Phase 2 SL Management')
OUT = Path(__file__).parent
NS = {'s': 'urn:schemas-microsoft-com:office:spreadsheet'}
manifest = json.loads((ROOT / 'Phase_2_Manifest.json').read_text(encoding='utf-8-sig'))
groups = ['OffsetControl', 'TrailSL', 'TrailTP', 'Breakeven']
labels = {'OffsetControl': 'Control', 'TrailSL': 'Trailing SL', 'TrailTP': 'Trailing TP', 'Breakeven': 'Breakeven'}
metrics = ['Profit', 'Equity DD %', 'Profit Factor', 'Recovery Factor', 'Trades', 'Expected Payoff', 'Sharpe Ratio']


def inputs(path):
    raw = path.read_bytes()
    text = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')
    return {line.split('=', 1)[0]: line.split('=', 1)[1] for line in text.splitlines()
            if '=' in line and not line.startswith(';')}


def xml_rows(path):
    root = ET.parse(path).getroot()
    meta = {e.tag.rsplit('}', 1)[-1]: e.text for e in root[0]}
    table = []
    for row in root.findall('.//s:Table/s:Row', NS):
        values = []
        for cell in row.findall('s:Cell', NS):
            index = int(cell.get('{'+NS['s']+'}Index', len(values)+1))
            values.extend([''] * (index - len(values) - 1))
            data = cell.find('s:Data', NS)
            values.append(data.text if data is not None else '')
        table.append(values)
    headers = table[0]
    records = []
    for row in table[1:]:
        assert len(row) == len(headers), (path, row)
        record = dict(zip(headers, map(float, row)))
        assert all(math.isfinite(x) for x in record.values()), path
        records.append(record)
    return meta, records


all_rows, audit, meta_values = [], [], defaultdict(set)
by_zone = {}
for zone in manifest['zones']:
    runs = {}
    base_inputs = None
    for group in groups:
        source = ROOT / zone['files'][group]
        reports = list((source.parent / 'OptimisationReport').glob(source.stem + '_*.xml'))
        assert len(reports) == 1, (source, reports)
        meta, records = xml_rows(reports[0])
        for key in ('Title', 'Server', 'Deposit', 'Leverage', 'Condition'):
            meta_values[key].add(meta[key])
        params = inputs(source)
        active = {k: v for k, v in params.items() if v.split('||')[-1].upper() == 'Y'}
        axes = []
        for key, value in active.items():
            parts = value.split('||')
            lo, step, hi = map(Decimal, parts[1:4])
            assert step > 0
            axes.append([float(lo + step*i) for i in range(int((hi-lo)/step)+1)])
        expected = set(product(*axes))
        actual = [tuple(r[k] for k in active) for r in records]
        assert len(records) == len(expected) == len(set(actual)), (source, len(records), len(expected))
        assert set(actual) == expected, source
        current = {k: v.split('||')[0] for k, v in params.items()}
        if base_inputs is None:
            base_inputs = current
        diffs = {k: [base_inputs.get(k), v] for k, v in current.items()
                 if base_inputs.get(k) != v and k != 'EA_Comment'}
        unexpected = {k: v for k, v in diffs.items() if k not in active}
        assert not unexpected, (source, unexpected)
        audit.append({'zone': zone['id'], 'group': group, 'rows': len(records),
                      'optimized_inputs': list(active), 'report': str(reports[0]),
                      'fixed_input_differences': unexpected})
        for record in records:
            diff = record[zone['diff_input']]
            effective = dict(current)
            effective.update({k: str(record[k]) for k in active})
            # Deduplicate equivalent zero-offset sweeps for the same anchor.
            def number(v):
                try: return str(Decimal(v).normalize())
                except Exception: return v
            signature = tuple(sorted((k, number(v)) for k, v in effective.items()
                                     if k != 'EA_Comment'))
            record.update(zone=zone['id'], lane=zone['lane'], anchor=zone['anchor'],
                          group=group, diff=diff, side=zone['side'],
                          parameters={k: record[k] for k in active if k != zone['diff_input']},
                          signature=signature, report=str(reports[0]), set_file=str(source))
        runs[group] = records
    controls = {r['diff']: r for r in runs['OffsetControl']}
    for group in groups[1:]:
        for r in runs[group]:
            c = controls[r['diff']]
            r['control'] = {k: c[k] for k in metrics}
            r['control_pass'] = c['Pass']
            r['profit_delta'] = r['Profit'] - c['Profit']
            r['profit_delta_pct'] = 100*r['profit_delta']/abs(c['Profit']) if c['Profit'] else None
            r['dd_delta_pp'] = r['Equity DD %'] - c['Equity DD %']
            r['dd_change_pct'] = 100*r['dd_delta_pp']/c['Equity DD %'] if c['Equity DD %'] else None
            r['profit_up'] = r['profit_delta'] > 0.01
            r['dd_down'] = r['dd_delta_pp'] < -0.00005
            r['dominates'] = r['profit_up'] and r['Equity DD %'] <= c['Equity DD %'] + 0.00005
            r['trade_delta'] = r['Trades'] - c['Trades']
    by_zone[zone['id']] = runs
    all_rows.extend(r for records in runs.values() for r in records)

unique = {}
duplicate_differences = []
for row in all_rows:
    key = (row['group'], row['signature'])
    if key in unique:
        original = unique[key]
        if any(abs(original[k] - row[k]) > 0.0001 for k in metrics):
            duplicate_differences.append([original['zone'], row['zone'], row['group'],
                                          {k: [original[k], row[k]] for k in metrics if abs(original[k]-row[k]) > 0.0001}])
    else:
        unique[key] = row

summary = {}
for group in groups[1:]:
    rows = [r for r in unique.values() if r['group'] == group]
    summary[group] = {
        'unique_rows': len(rows), 'profit_up': sum(r['profit_up'] for r in rows),
        'dd_down': sum(r['dd_down'] for r in rows), 'dominates': sum(r['dominates'] for r in rows),
        'median_profit_delta_pct': median(r['profit_delta_pct'] for r in rows if r['profit_delta_pct'] is not None),
        'median_dd_change_pct': median(r['dd_change_pct'] for r in rows if r['dd_change_pct'] is not None),
        'zones_with_dominant_variant': sum(any(r['dominates'] for r in runs[group]) for runs in by_zone.values()),
        'max_abs_trade_delta': max(abs(r['trade_delta']) for r in rows),
    }

def concise(r):
    return {k: v for k, v in r.items() if k != 'signature'}

leaders = {}
for group in groups[1:]:
    rows = [r for r in unique.values() if r['group'] == group]
    leaders[group] = {
        'largest_profit_gains': [concise(r) for r in sorted(rows, key=lambda r:r['profit_delta'], reverse=True)[:8]],
        'largest_profit_losses': [concise(r) for r in sorted(rows, key=lambda r:r['profit_delta'])[:5]],
        'dominant_best': [concise(r) for r in sorted([r for r in rows if r['dominates']], key=lambda r:r['profit_delta'], reverse=True)[:8]],
    }

result = {'source': str(ROOT), 'raw_rows': len(all_rows), 'unique_rows': len(unique),
          'reports': len(audit), 'metadata': {k: sorted(v) for k,v in meta_values.items()},
          'duplicate_differences': duplicate_differences, 'summary': summary,
          'leaders': leaders, 'audit': audit, 'rows': [concise(r) for r in all_rows]}
(OUT/'analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps({k: result[k] for k in ('raw_rows','unique_rows','reports','metadata','duplicate_differences','summary')}, indent=2))
print('LEADERS')
for group, selections in leaders.items():
    print(group)
    for r in selections['largest_profit_gains'][:3] + selections['dominant_best'][:3]:
        print(r['zone'], r['diff'], r['parameters'], 'pass', r['Pass'],
              'profit',r['control']['Profit'],r['Profit'],'DD',r['control']['Equity DD %'],r['Equity DD %'],
              'PF', r['control']['Profit Factor'],r['Profit Factor'],'trades',r['control']['Trades'],r['Trades'])
