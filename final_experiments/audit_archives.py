"""Audit matched archives locally without loading executable models. Run with Python 3.11+."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import json, sys
import pandas as pd
import numpy as np
from PIL import Image
from sklearn import metrics as mt
from sklearn.model_selection import StratifiedGroupKFold
if not __debug__:
    raise RuntimeError('Run without -O so all assertions are enabled')
root = Path(sys.argv[1] if len(sys.argv) > 1 else 'inputs')
out = Path(sys.argv[2] if len(sys.argv) > 2 else 'results')
if out.exists() and any(out.iterdir()):
    raise FileExistsError('Use an empty output directory')
out.mkdir(exist_ok=True, parents=True)

def archive(n):
    p = root / f'Matched_{n}.zip'
    if not p.exists():
        p = root / f'Matched_{n}(1).zip'
    return ZipFile(p)

def digest(b):
    return sha256(b).hexdigest()

def csv(z, n, **kwargs):
    return pd.read_csv(BytesIO(z.read(n)), **kwargs)

def js(z, n):
    return json.loads(z.read(n))

def close(a, b, eps=1e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=eps)
fi, ft, b, g, u = [archive(x) for x in ('Final_Test_Input', 'Final_Test_Results', 'Baseline_Results', 'GAN_Subset_Results', 'GAN_Subset_Input')]

# Validate membership and independently reconstruct the two grouped folds.
manifest = 'isic2019_binary_split.csv'
assert fi.read(manifest) == u.read(manifest)
assert digest(fi.read(manifest)) == 'f6259aeb0a604f6927cdf5d2307ab195367b975f9c1dc9ecea4cb8ac36a86f3b'
m = csv(fi, manifest).sort_values('image_id').reset_index(drop=True)
assert m.image_id.is_unique and (not m.group.isna().any())
assert all((m.groupby(k).split.nunique().max() == 1 for k in ['group', 'lesion_id']))
assert (m.target == m.original_label.isin(['AK', 'SCC', 'MEL', 'BCC']).astype(int)).all()
assert (m.label == m.target.map({0: 'benign', 1: 'malignant'})).all()
proto = js(ft, 'protocol.json')
assert proto['threshold'] == 0.5 and proto['test_size'] == 352
fp = proto['split_fingerprint']

def fingerprint(end):
    return digest(m[['image_id', 'label', 'group', 'split']].to_csv(index=False, lineterminator=end).encode())
assert fingerprint('\n') == fp and fingerprint('\r\n') == '0339f080771817630bd0420c8dbef55b650000ecb9001718d1ec84e296487af2'
print('Missing lesion IDs:', m.lesion_id.isna().sum(), 'Group counts:', m.groupby('split').group.nunique().to_dict())
print(pd.crosstab(m.split, m.target))
for seed in [42, 50]:

    def split(x, k):
        return next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(x, x.original_label, x.group))
    a, t = split(m, 5)
    tr, v = split(m.iloc[a], 4)
    candidate = m.copy()
    candidate['split'] = 'train'
    candidate.loc[t, 'split'] = 'test'
    candidate.loc[a[v], 'split'] = 'val'
    print('Reconstruction using scikit-learn, seed', seed, 'assignment differences:', (candidate.split != m.split).sum())
    if seed == 42 and (not candidate.split.equals(m.split)):
        raise ValueError('Split reconstruction failed. Check scikit-learn version.')

# Verify the exact 1,031 available files and the 25 pre-recorded exclusions.
pool = csv(u, 'synthetic_pool/pool_manifest.csv')
prov = js(u, 'synthetic_pool/pool_provenance.json')
record = json.loads(Path(__file__).with_name('generator_record.json').read_text())
assert record['split_fingerprint'] == fp and record['checkpoint_sha256'] == prov['generator_checkpoint_sha256']
assert prov['split_fingerprint'] == fp and prov['validation_test_images_used'] == False
assert digest(u.read('synthetic_pool/pool_manifest.csv')) == prov['pool_manifest_sha256']
assert pool.pixel_sha256.is_unique and pool.sample_id.is_unique and (len(pool) == 1056)
missing = pool[~('synthetic_pool/' + pool.path).isin(u.namelist())]
assert len(missing) == 25 and set(missing.target) == {0} and (set(missing.seed) == set(range(16, 42)) - {27})
pool = pool.drop(missing.index).sort_values('sample_id')
for row in pool.itertuples():
    im = Image.open(BytesIO(u.read('synthetic_pool/' + row.path)))
    assert im.mode == 'RGB' and im.size == (128, 128) and (digest(im.tobytes()) == row.pixel_sha256)
ph = digest(pool[['sample_id', 'target', 'seed', 'pixel_sha256']].to_csv(index=False, lineterminator='\n').encode())
assert record['available_pool_sha256'] == ph
real = m.query('split=="train"').set_index('image_id').target
syn = pool.set_index('sample_id').target
assert not set(syn.index) & set(m.image_id)
print('Verified synthetic images:', len(syn), syn.value_counts().to_dict())
ref = csv(fi, 'validation_reference.csv').set_index(['condition', 'seed'], verify_integrity=True)
test = csv(ft, 'test_results_per_seed.csv').set_index(['condition', 'seed'], verify_integrity=True)
assert len(test) == len(ref) == 9
assert (ref.groupby(level=1).initial_weights_sha256.nunique() == 1).all()
metrics = ['accuracy', 'macro_f1', 'balanced_accuracy', 'malignant_sensitivity', 'specificity', 'roc_auc', 'average_precision', 'test_log_loss']
schedule_hashes = {}
rows = []
roc = {}
n = 0

# Compare the nine fitted models, schedules, histories and archived scores.
arms = ['real_only', 'real_gan', 'real_gan_conventional']
for i, c in enumerate(arms):
    z = g if i else b
    cfg = js(z, c + '/config.json')
    assert cfg == json.loads((Path(__file__).parent / 'configs' / (c + '_config.json')).read_text())
    assert cfg['split_fingerprint'] == fp and cfg['real_inputs_sha256'] == proto['training_validation_inputs_sha256']
    assert (cfg['seeds'], cfg['learning_rate'], cfg['batch'], cfg['steps_per_epoch'], cfg['max_epochs'], cfg['patience'], cfg['threshold'], cfg['tensorflow'], cfg['status']) == ([42, 43, 44], 0.0001, 32, 33, 25, 5, 0.5, '2.20.0', 'complete')
    assert cfg['augmentation']['enabled'] == (i == 2)
    close([cfg['class_weights'][str(j)] for j in [0, 1]], [528 / 538, 528 / 518])
    if i:
        assert cfg['available_pool_sha256'] == ph and cfg['generator_checkpoint_sha256'] == prov['generator_checkpoint_sha256']
        assert cfg['pool_provenance_sha256'] == digest(u.read('synthetic_pool/pool_provenance.json'))
    for seed in [42, 43, 44]:
        name = f'{c}_seed{seed}'
        rv = ref.loc[c, seed]
        rt = test.loc[c, seed]
        assert rv.split_fingerprint == rt.split_fingerprint == fp and rt.test_inputs_sha256 == proto['test_inputs_sha256']
        assert rv.selected_epoch == rt.selected_epoch and rv.threshold == rt.threshold == 0.5
        w = fi.read('models/' + name + '.keras')
        assert z.read(c + '/' + name + '.keras') == w and digest(w) == rt.model_sha256
        conf = js(ZipFile(BytesIO(w)), 'config.json')
        opt = conf['compile_config']['optimizer']
        assert opt['class_name'] == 'Adam' and abs(opt['config']['learning_rate'] - 0.0001) < 1e-10
        assert conf['compile_config']['loss'] == 'binary_crossentropy'
        layers = conf['config']['layers']
        assert [x['class_name'] for x in layers] == ['InputLayer'] + ['Conv2D', 'MaxPooling2D'] * 3 + ['Conv2D', 'GlobalAveragePooling2D', 'Dense', 'Dropout', 'Dense']
        assert [x['config']['filters'] for x in layers if x['class_name'] == 'Conv2D'] == [32, 64, 128, 256]
        assert all((x['config']['kernel_size'] == [5, 5] and x['config']['activation'] == 'relu' for x in layers if x['class_name'] == 'Conv2D'))
        assert layers[-3]['config']['units'] == 128 and layers[-2]['config']['rate'] == 0.45 and (layers[-1]['config']['activation'] == 'sigmoid')
        with np.load(BytesIO(z.read(f'{c}/initial_weights_seed{seed}.npz')), allow_pickle=False) as arrays:
            assert digest(b''.join((arrays[f'arr_{k}'].tobytes() for k in range(len(arrays.files))))) == rv.initial_weights_sha256
        h = csv(z, f'{c}/history_seed{seed}.csv')
        assert h.val_loss.idxmin() + 1 == rv.selected_epoch and len(h) == rv.epochs_trained == min(25, rv.selected_epoch + 5)
        assert (h.optimizer_updates == 33 * h.epoch).all()
        for ep in range(1, len(h) + 1):
            n += 1
            file = f'{c}/schedule_seed{seed}_epoch{ep:02d}.csv'
            q = csv(z, file)
            assert q.image_id.is_unique and len(q) == 1056
            if i:
                assert schedule_hashes.setdefault((seed, ep), digest(z.read(file))) == digest(z.read(file))
            for src, targets in [('real', real), ('synthetic', syn)]:
                sub = q[q.source == src]
                expected = {0: 269, 1: 259} if i else {0: 538, 1: 518} if src == 'real' else {}
                assert sub.target.value_counts().to_dict() == expected
                assert (sub.image_id.map(targets) == sub.target).all()
        for stage in ['test', 'val']:
            is_test = stage == 'test'
            src = ft if is_test else z
            row = rt if is_test else rv
            part = m[m.split == stage].reset_index(drop=True)
            p = csv(src, name + '_predictions.csv' if is_test else f'{c}/validation_predictions_seed{seed}.csv').sort_values('image_id').reset_index(drop=True)
            for field in part.columns.intersection(p.columns):
                assert p[field].equals(part[field])
            y = part.target.to_numpy()
            s = p.malignant_probability.to_numpy(dtype=np.float32)
            pred = (s >= 0.5).astype(int)
            assert np.array_equal(pred, p.prediction) and np.all((s >= 0) & (s <= 1))
            tn, fp0, fn, tp = mt.confusion_matrix(y, pred, labels=[0, 1]).ravel()
            cm = csv(src, name + '_confusion_matrix.csv' if is_test else f'{c}/confusion_matrix_seed{seed}.csv', index_col=0)
            close([tn, fp0, fn, tp], cm.to_numpy().ravel())
            if is_test:
                close([tn, fp0, fn, tp], [rt.tn, rt.fp, rt.fn, rt.tp])
            report = js(ft, name + '_classification_report.json') if is_test else js(z, f'{c}/metrics_seed{seed}.json')['classification_report']
            calc = mt.classification_report(y, pred, target_names=['benign', 'malignant'], output_dict=True, zero_division=0)
            for k in calc:
                if isinstance(calc[k], dict):
                    for key in calc[k]:
                        close(calc[k][key], report[k][key])
                else:
                    close(calc[k], report[k])
            fpr, tpr, _ = mt.roc_curve(y, s, drop_intermediate=False)
            auc = mt.auc(fpr, tpr)
            close(auc, mt.roc_auc_score(y, s))
            assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
            roc[stage, c, seed] = (fpr, tpr, auc)
            vals = [mt.accuracy_score(y, pred), mt.f1_score(y, pred, average='macro'), mt.balanced_accuracy_score(y, pred), tp / (tp + fn), tn / (tn + fp0), auc, mt.average_precision_score(y, s)]
            close(vals, [row[k] for k in metrics[:-1]])
            loss = mt.log_loss(y, s)
            close(loss, rt.test_log_loss if is_test else rv.validation_loss, 2e-06)
            rows.append(dict(split=stage, condition=c, seed=seed, trained_epochs=len(h), selected_epoch=int(rv.selected_epoch), threshold=0.5, tn=tn, fp=fp0, fn=fn, tp=tp, **dict(zip(metrics[:-1], vals)), log_loss=loss))
assert n == 190 and len(schedule_hashes) == 65
for filename in ('test_results_per_seed.csv', 'test_summary_mean_sd.csv'):
    assert (Path(__file__).parent / filename).read_bytes().replace(b'\r\n', b'\n') == ft.read(filename).replace(b'\r\n', b'\n')
print('Checked all schedules:', n, 'and shared GAN schedules:', len(schedule_hashes))

# Summarise seed-level metrics. Only aggregate outputs are written.
df = pd.DataFrame(rows)
dt = df[df.split == 'test']
sm = csv(ft, 'test_summary_mean_sd.csv', header=[0, 1], index_col=0)
close(test.groupby(level=0)[metrics].agg(['mean', 'std']).values, sm.values)
print(dt[['condition', 'seed', 'tn', 'fp', 'fn', 'tp', 'macro_f1', 'balanced_accuracy', 'roc_auc']].to_string(index=False))
print(dt.groupby('condition')[metrics[1:6]].agg(['mean', 'sem']).round(4).to_string())
df.to_csv(out / 'verified_metrics.csv', index=False)
a = dt.groupby('condition')[metrics[:-1] + ['log_loss']].agg(['mean', 'std', 'sem'])
a.columns = ['_'.join(k) for k in a.columns]
a.loc[arms].to_csv(out / 'test_statistics.csv')

# Keep held-out and validation plots separate.
from matplotlib import pyplot as plt
plt.switch_backend('Agg')
plt.rcParams.update({'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.labelcolor': '#324357', 'axes.edgecolor': '#91a1ac', 'text.color': '#122f45', 'xtick.color': '#42556a', 'ytick.color': '#42556a', 'svg.fonttype': 'none'})
titles = ['Real only', 'Real + GAN', 'Real + GAN + conventional']
colors = ['#22537b', '#008273', '#b3511a']
for stage, title in [('test', 'Held-out test'), ('val', 'Validation')]:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.25))
    fig.subplots_adjust(left=0.062, right=0.982, bottom=0.18, top=0.76, wspace=0.24)
    fig.text(0.045, 0.91, title + ' ROC curves', weight='bold', size=19)
    fig.text(0.045, 0.84, ('352 real images  •  177 negative, 175 positive' if stage == 'test' else '353 real images  •  179 negative, 174 positive') + '     |     Dots show predicted-positive cutoff ≥ 0.50. Mean AUC averages the three seed AUCs.', size=10.4)
    for i, c in enumerate(arms):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], color='#9aabb7', lw=1, ls=':')
        for seed, color in zip((42, 43, 44), colors):
            x, y, aroc = roc[stage, c, seed]
            r = df[(df.split == stage) & (df.condition == c) & (df.seed == seed)].iloc[0]
            ax.plot(x, y, label=f'Seed {seed}     {aroc:.4f}', color=color, lw=1.6)
            ax.scatter(1 - r.specificity, r.malignant_sensitivity, c=color, s=44, edgecolors='white', linewidths=0.9, zorder=4)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='False-positive rate')
        if i == 0:
            ax.set_ylabel('True-positive rate')
        ax.set_title(titles[i], weight='bold', loc='left', size=12, pad=9)
        ax.set_axisbelow(True)
        ax.grid(color='#e5ebee', lw=0.6)
        ax.legend(loc='lower right', fontsize=9, frameon=False, title='ROC-AUC', title_fontsize=9)
        ax.text(0, -0.27, 'Mean AUC     %.4f' % df[(df.split == stage) & (df.condition == c)].roc_auc.mean(), transform=ax.transAxes, weight='bold')
    fig.savefig(out / (stage + '_roc.png'), dpi=200)
    plt.close(fig)
fig, axes = plt.subplots(3, 3, figsize=(10, 9.8))
fig.subplots_adjust(left=0.226, right=0.965, top=0.82, bottom=0.082, hspace=0.22, wspace=0.17)
fig.text(0.04, 0.944, 'Held-out test confusion matrices', weight='bold', size=19)
fig.text(0.04, 0.9, 'Each panel uses the same 352 real images at a cutoff of 0.50. Rows show actual classes and columns show predictions.', size=10)
for i, c in enumerate(arms):
    for j, seed in enumerate((42, 43, 44)):
        ax = axes[i, j]
        r = dt[(dt.condition == c) & (dt.seed == seed)].iloc[0]
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        ax.imshow(mat, vmin=0, vmax=177, cmap='Blues', aspect='auto')
        for y, x in np.ndindex(2, 2):
            col = 'white' if mat[y, x] > 97 else '#11304b'
            ax.text(x, y - 0.07, str(mat[y, x]), ha='center', va='center', fontsize=19, weight='bold', color=col)
            ax.text(x, y + 0.21, [['TN', 'FP'], ['FN', 'TP']][y][x], ha='center', va='center', fontsize=9, color=col)
        ax.set(xticks=[0, 1] if i == 2 else [], yticks=[0, 1] if j == 0 else [])
        if j == 0:
            ax.set_yticklabels(['Negative', 'Positive'])
            ax.set_ylabel(['Real only', 'Real + GAN', 'Real + GAN +\nconventional'][i], weight='bold', labelpad=15, size=12)
        if i == 2:
            ax.set_xticklabels(['Negative', 'Positive'])
        if i == 0:
            ax.set_title(f'Seed {seed}', weight='bold', pad=10)
        ax.tick_params(length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
fig.text(0.595, 0.025, 'Predicted class', ha='center', weight='bold')
fig.savefig(out / 'test_confusion_matrices.png', dpi=180)
plt.close(fig)
