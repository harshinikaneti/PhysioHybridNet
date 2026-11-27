"""
download_data.py -- download the three PhysioNet databases used in the paper into ./data

  ./data/mitdb   MIT-BIH Arrhythmia Database                   (training and internal test)
  ./data/svdb    MIT-BIH Supraventricular Arrhythmia Database  (external test)
  ./data/nstdb   MIT-BIH Noise Stress Test Database            (recorded noise: bw, em, ma)

The databases are open access under the Open Data Commons Attribution License v1.0.
Please cite them as listed in README.md.

Usage:  python download_data.py [--data ./data] [--only mitdb,svdb,nstdb]
"""
import argparse, os
import wfdb

DBS = ['mitdb', 'svdb', 'nstdb']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='./data')
    ap.add_argument('--only', default=','.join(DBS), help='comma separated subset of ' + ','.join(DBS))
    a = ap.parse_args()
    for db in a.only.split(','):
        out = os.path.join(a.data, db)
        if os.path.isdir(out) and any(f.endswith('.hea') for f in os.listdir(out)):
            print(f'{db}: already present in {out}, skipped')
            continue
        print(f'{db}: downloading to {out} ...', flush=True)
        wfdb.dl_database(db, out)
    print('done')
