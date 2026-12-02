import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Variant:
    name: str
    fnet: bool
    freq: bool
    uq: bool
    label: str


COMPACT_VARIANTS = [
    Variant('cvgdiff_unified', False, False, False, 'Unified w/o modules'),
    Variant('fnet', True, False, False, '+FNet'),
    Variant('freq', False, True, False, '+Freq'),
    Variant('fnet_freq', True, True, False, '+FNet+Freq'),
    Variant('full', True, True, True, 'Full'),
]

FULL_VARIANTS = [
    Variant('cvgdiff_unified', False, False, False, 'Unified w/o modules'),
    Variant('fnet', True, False, False, '+FNet'),
    Variant('freq', False, True, False, '+Freq'),
    Variant('uq', False, False, True, '+UQ'),
    Variant('fnet_freq', True, True, False, '+FNet+Freq'),
    Variant('fnet_uq', True, False, True, '+FNet+UQ'),
    Variant('freq_uq', False, True, True, '+Freq+UQ'),
    Variant('full', True, True, True, 'Full'),
]

MECHANISM_VARIANTS = [
    Variant('full_wo_uq_sampling', True, True, True, 'Full w/o UQ sampling'),
    Variant('freq_img_only', False, True, False, '+Freq image only'),
]

VARIANT_MATRICES = {
    'compact': COMPACT_VARIANTS,
    'full': FULL_VARIANTS,
    'mechanism': MECHANISM_VARIANTS,
    'all': FULL_VARIANTS + MECHANISM_VARIANTS,
}


def get_variants(matrix, selected_names=None):
    variants = VARIANT_MATRICES[matrix]
    if not selected_names:
        return variants

    by_name = {variant.name: variant for variant in variants}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise ValueError(
            f'Unknown variant(s): {", ".join(missing)}. '
            f'Available for {matrix}: {", ".join(by_name)}'
        )
    return [by_name[name] for name in selected_names]


def default_result_root(res_dir):
    return Path(res_dir) / 'cvgdiff' / 'ablation_results'


def default_output_dir(res_dir):
    return Path(res_dir) / 'cvgdiff' / 'ablation_results'


def stat_csv_path(result_root, variant_name, view, network):
    return Path(result_root) / variant_name / f'test_{view}v' / f'{network}{view}_stat.csv'


def get_stat_value(df, metric, window):
    if metric not in df.index or window not in df.columns:
        return None
    value = df.loc[metric, window]
    if pd.isna(value):
        return None
    return float(value)


def read_one_stat(path, variant, view, network, window):
    df = pd.read_csv(path, index_col=0)
    row = {
        'variant': variant.name,
        'method': variant.label,
        'fnet': int(variant.fnet),
        'freq': int(variant.freq),
        'uq': int(variant.uq),
        'view': int(view),
        'window': window,
        'stat_path': str(path),
    }

    for metric in ['psnr', 'ssim', 'rmse', 'psnr_direct', 'ssim_direct', 'rmse_direct', 'times']:
        for prefix in ['avg', 'std', 'min', 'max']:
            key = f'{prefix}_{metric}'
            row[key] = get_stat_value(df, key, window)

    for metric in ['uncertainty_error_pearson', 'uncertainty_error_spearman']:
        column = 'uncertainty'
        for prefix in ['avg', 'std', 'min', 'max']:
            key = f'{prefix}_{metric}'
            row[key] = get_stat_value(df, key, column) if column in df.columns else None

    return row


def fmt_value(value, digits):
    if value is None or pd.isna(value):
        return ''
    return f'{float(value):.{digits}f}'


def markdown_table(rows, variants, views):
    by_key = {(row['variant'], row['view']): row for row in rows}
    header = ['Method', 'FNet', 'Freq', 'UQ']
    for view in views:
        header.extend([f'{view}-view PSNR', f'{view}-view SSIM', f'{view}-view RMSE'])

    lines = [
        '| ' + ' | '.join(header) + ' |',
        '| ' + ' | '.join(['---'] * len(header)) + ' |',
    ]

    for variant in variants:
        fields = [
            variant.label,
            'Y' if variant.fnet else 'N',
            'Y' if variant.freq else 'N',
            'Y' if variant.uq else 'N',
        ]
        for view in views:
            row = by_key.get((variant.name, view), {})
            fields.extend([
                fmt_value(row.get('avg_psnr'), 3),
                fmt_value(row.get('avg_ssim'), 4),
                fmt_value(row.get('avg_rmse'), 4),
            ])
        lines.append('| ' + ' | '.join(fields) + ' |')

    return '\n'.join(lines) + '\n'


def collect_results(res_dir, matrix='compact', views=None, variants=None, network='CvG-Diff',
                    window='(3000,500)', result_root_arg='', output_dir_arg=''):
    views = [18, 36, 72] if views is None else views
    selected_variants = get_variants(matrix, variants)
    result_root = Path(result_root_arg) if result_root_arg else default_result_root(res_dir)
    output_dir = Path(output_dir_arg) if output_dir_arg else default_output_dir(res_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for variant in selected_variants:
        for view in views:
            path = stat_csv_path(result_root, variant.name, view, network)
            if not path.exists():
                missing.append(str(path))
                continue
            rows.append(read_one_stat(path, variant, view, network, window))

    summary_csv = output_dir / 'ablation_summary.csv'
    markdown_path = output_dir / 'ablation_summary.md'

    pd.DataFrame(rows).to_csv(summary_csv, index=False)
    markdown_path.write_text(markdown_table(rows, selected_variants, views), encoding='utf-8')

    print(f'Wrote: {summary_csv}')
    print(f'Wrote: {markdown_path}')
    if missing:
        print('Missing stat files:')
        for path in missing:
            print(f'  {path}')

    return rows


def build_parser():
    parser = argparse.ArgumentParser(description='Collect ablation result CSV files into one table.')
    parser.add_argument('--res_dir', required=True)
    parser.add_argument('--matrix', choices=['compact', 'full', 'mechanism', 'all'], default='compact')
    parser.add_argument('--variants', nargs='*', default=None)
    parser.add_argument('--views', nargs='+', type=int, default=[18, 36, 72])
    parser.add_argument('--network', default='CvG-Diff')
    parser.add_argument('--window', default='(3000,500)')
    parser.add_argument('--result_root', default='')
    parser.add_argument('--output_dir', default='')
    return parser


def main():
    args = build_parser().parse_args()
    collect_results(
        res_dir=args.res_dir,
        matrix=args.matrix,
        views=args.views,
        variants=args.variants,
        network=args.network,
        window=args.window,
        result_root_arg=args.result_root,
        output_dir_arg=args.output_dir,
    )


if __name__ == '__main__':
    main()
