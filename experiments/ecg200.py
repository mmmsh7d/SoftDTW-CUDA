"""Multi-seed study on UCR ECG200, original length, no test-set tuning."""
from train_timeseries import load_ucr_dataset,train_and_eval
from torch.utils.data import DataLoader,TensorDataset
from pathlib import Path
import torch, csv, random
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1]
x,y,u,v,k=load_ucr_dataset('ECG200',root/'data',None)
print(x.shape,y.bincount(),u.shape,v.bincount(),k)
assert x.shape==u.shape==(100,96,1) and k==2
out=root/'results'/'ablation'
out.mkdir(parents=True,exist_ok=True)
with (out/'ecg200.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','method','test_acc_pct','train_time_s','peak_MiB'])
    for seed in range(5):
        methods=['euclidean','global','shared','tiled','flash']
        random.Random(2026+seed).shuffle(methods)
        for method in methods:
            train=DataLoader(TensorDataset(x,y),batch_size=20,shuffle=True)
            test=DataLoader(TensorDataset(u,v),batch_size=20,shuffle=False)
            result=train_and_eval(method,train,test,96,2,16,12,torch.device('cuda'),seed=seed)
            row=[seed,method,result['val_acc'],result['train_time_s'],result['peak_mem_mb']]
            w.writerow(row)
            f.flush()
            print(*row)
print('ECG200 COMPLETE')
