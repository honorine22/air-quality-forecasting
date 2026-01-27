import os
import shutil
from datetime import datetime

import utils.transport
import utils.session
def gather_outputs(repo_root='.', out_root='outputs'):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    dest = os.path.join(repo_root, out_root, ts)
    os.makedirs(dest, exist_ok=True)

    candidates = [
        os.path.join(repo_root, 'data', 'submission_final.csv'),
        os.path.join(repo_root, 'models', 'best_model.h5'),
        os.path.join(repo_root, 'data', 'preds.npy'),
        os.path.join(repo_root, 'data', 'val_preds_log.npy'),
        os.path.join(repo_root, 'notebooks', 'air_quality_forecasting_starter_code_out.ipynb'),
        os.path.join(repo_root, 'notebooks', 'air_quality_forecasting_starter_code.ipynb'),
    ]

    copied = []
    for p in candidates:
        if os.path.exists(p):
            try:
                shutil.copy2(p, dest)
                copied.append(os.path.basename(p))
            except Exception as e:
                print(f'Failed to copy {p}: {e}')

    # Also save a small manifest
    manifest_path = os.path.join(dest, 'manifest.txt')
    with open(manifest_path, 'w') as f:
        f.write(f'Timestamp: {ts}\n')
        f.write('Copied files:\n')
        for c in copied:
            f.write(f' - {c}\n')

    print(f'Outputs gathered to: {dest}')
    return dest

if __name__ == '__main__':
    gather_outputs(repo_root=os.path.dirname(os.path.dirname(__file__)))
