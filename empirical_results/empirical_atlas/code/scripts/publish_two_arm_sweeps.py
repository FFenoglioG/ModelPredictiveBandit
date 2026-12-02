"""Publish the completed controlled sweeps to the existing empirical atlas."""
from html.parser import HTMLParser
from pathlib import Path
import shutil
import sys
from urllib.parse import unquote, urlparse

from run_two_arm_sweeps import ROOT, atomic_json, digest, read, study_path

sys.path.insert(0, str(ROOT/'empirical_study'))
import build_atlas as atlas

DESCRIPTIONS = {
    'BB': 'The main experiment varies the gap around midpoint 0.5 and then shifts the midpoint at gap 0.05. It uses 21 distinct environments with 2,048 fresh paired replications and 20,000 decisions per environment.',
    'NIG': 'The main experiment varies the gap equally across variance ratios 1/3, 1 and 3 and then varies the ratio at gap 0.05. It uses 41 distinct environments with 2,048 fresh paired replications and 20,000 decisions per environment.',
}
DISTRIBUTIONS = {
    'BB': [('center_0p5', 'Final regret at means (0.525, 0.475)')],
    'NIG': [('rho_1over9', 'Final regret at gap 0.05 and variance ratio 1/9'),
            ('rho_9', 'Final regret at gap 0.05 and variance ratio 9')],
}


def entry(filename, label):
    return ['sweep_'+filename, 'controlled_sweeps', 'analysis/'+filename, label]


def update(study, family, directory):
    old_figures = [x for x in study['figures'] if x[1] != 'controlled_sweeps']
    sections = study.setdefault('figure_sections', [])
    if old_figures:
        sections.insert(0, dict(id='historical-grid', title='Historical grid figures',
                                description='These figures document the earlier 81-environment evaluation.',
                                figures=old_figures))
    if 'historical_findings' not in study:
        study['historical_findings'] = study['findings']
    study['description'] = DESCRIPTIONS[family]
    study['update'] = '26 November 2026 · Controlled sweeps'
    study['runs']['controlled_sweeps'] = str(directory.relative_to(ROOT))
    for name in ('run', 'report', 'publish'):
        script = f'scripts/{name}_two_arm_sweeps.py'
        if script not in study['scripts']:
            study['scripts'].append(script)
    study['reports'] = {
        'Controlled sweeps report': ['controlled_sweeps', 'analysis/report.html'],
        'Controlled sweeps notebook': ['controlled_sweeps', 'analysis/report.ipynb'],
        **study['reports'],
    }
    study['figures'] = [entry('mean_median_regret.png', 'Mean and median regret across both sweeps')]
    study['figures'] += [entry(f'distribution_{key}.png', label) for key, label in DISTRIBUTIONS[family]]
    data = [('axis_profiles.csv', 'Controlled sweeps effects and intervals'),
            ('policy_summary.csv', 'Controlled sweeps policy statistics'),
            ('paired_effects.csv', 'Controlled sweeps paired comparisons'),
            ('mean_median_regret.svg', 'Controlled sweeps vector figure')]
    study['data'] = [entry(name, label) for name, label in data] + [
        item for item in study['data'] if item[1] != 'controlled_sweeps']
    rows = atlas.read_csv(directory/'analysis/axis_profiles.csv')
    study['findings'] = []
    for axis, label in [('gap', 'gap'), ('midpoint' if family == 'BB' else 'rho',
                                     'midpoint' if family == 'BB' else 'variance-ratio')]:
        points = [row for row in rows if row['axis'] == axis]
        means = sum(float(row['mean_difference']) < 0 for row in points)
        medians = sum(float(row['median_difference']) < 0 for row in points)
        study['findings'].append(f'In the {label} sweep, MPB had lower mean regret than Thompson Sampling '
                                 f'at {means} of {len(points)} points and lower median regret at {medians}.')


class LocalLinks(HTMLParser):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            url = urlparse(value) if value and key in ('href', 'src') else None
            if url and not url.scheme and url.path:
                assert (self.directory / unquote(url.path)).exists(), value


def publish():
    catalog = ROOT/'empirical_study/studies.json'
    studies = read(catalog)
    manifest_path = atlas.ATLAS/'build_manifest.json'
    manifest = read(manifest_path)
    for family in DESCRIPTIONS:
        directory = study_path(family)
        analysis = directory/'analysis'
        completion = read(analysis/'completion.json')
        assert completion['verified_raw_hashes'] and completion['verified_replication_ids']
        assert all(digest(analysis/name) == sha for name, sha in completion['outputs'].items())
    for family in DESCRIPTIONS:
        key = f'{family}_2_arm'
        study = studies[key]
        if 'main_sweep_figures' in study['runs']:
            continue
        update(study, family, study_path(family))
        assets = atlas.ATLAS/'assets'/key
        for name, run, path, _ in atlas.exports(study):
            if run == 'controlled_sweeps':
                source = ROOT / atlas.source(study, run, path)
                shutil.copyfile(source, assets/name)
                manifest['exports'][f'assets/{key}/{name}'] = {
                    'source': str(source.relative_to(ROOT)), 'sha256': digest(source)}
        atlas.organize(key, study)
        page = atlas.study_page(key, study, assets)
        LocalLinks(atlas.ATLAS).feed(page)
        (atlas.ATLAS/f'{key}.html').write_text(page)
    home = atlas.home_page(studies)
    LocalLinks(atlas.ATLAS).feed(home)
    (atlas.ATLAS/'index.html').write_text(home)
    atomic_json(catalog, studies)
    for path in [catalog, Path(__file__), ROOT/'empirical_study/build_atlas.py']:
        manifest['inputs'][str(path.resolve().relative_to(ROOT))] = digest(path)
    atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    publish()
