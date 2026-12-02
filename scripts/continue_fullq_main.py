"""Child entry for full-q recovery; works with or without the memory patch."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from colddiff_main import get_parser
from networks.colddiff import ColdDiffusion
from trainers.fullq_resume_trainer import FullQResumeTrainer
from utilities.fullq_resume import seed_legacy_resume


if __name__ == '__main__':
    parser = get_parser()
    parser.add_argument('--fullq_resume_bundle', default='')
    parser.add_argument('--fullq_resume_ema', default='')
    parser.add_argument('--fullq_resume_best', default='')
    parser.add_argument('--fullq_resume_origin_record', required=True)
    opt = parser.parse_args()
    seed_legacy_resume(3407)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        print('[Resume GPU] logical cuda:0 = ' + torch.cuda.get_device_name(0), flush=True)
    record = json.loads(Path(opt.fullq_resume_origin_record).read_text(encoding='utf-8'))
    net = ColdDiffusion(opt, num_full_views=opt.num_full_views, img_size=opt.dataset_shape)
    FullQResumeTrainer(opt, net, record, loss_type=opt.loss).fit()
