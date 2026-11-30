import os,pathlib,sys,traceback
W=pathlib.Path(__file__).resolve().parent;S=W/'software_round026_snapshot'
sys.path[:0]=[str(S/'src'),str(S/'vendor/lerobot-nexarm/src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_DATASETS_CACHE='work/c26r',PYTHONDONTWRITEBYTECODE='1')
from lerobot.datasets.lerobot_dataset import LeRobotDataset
print('source',sys.modules['lerobot'].__file__)
try:
 ds=LeRobotDataset('local/nexarm_synthetic_rehearsal',root=S/'outputs/m3/rehearsal_round26',download_videos=False,delta_timestamps={'action':[i/20 for i in range(10)]})
 print('loaded',len(ds))
except Exception:
 traceback.print_exc()
