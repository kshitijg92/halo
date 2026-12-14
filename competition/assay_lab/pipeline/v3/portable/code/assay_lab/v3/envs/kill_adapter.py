"""V3 kill adapter (W8). Thin wrapper over envs/_engine.py (see its docstring for the eval chat, SFT row format and scorer):
frozen assay_lab/v2/kill/code/kengine.py (KEnv, kscore) on the frozen engine.py."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _engine  # noqa: E402

FAMILY = "kill"
TEMPLATE = _engine.TEMPLATE
ROW_FORMAT = "multiturn (one row per episode; make_v2sft.py shape; chat.jinja context == eval_v2sft.run_split)"
_F = _engine.Fam(FAMILY)
target_text = _F.target_text
decision_states = _F.decision_states
sft_rows = _F.sft_rows
rollout = _F.rollout
score_replies = _F.score_replies
new_env = _F.new_env
table = _F.table
cluster = _F.cluster
parse_action = _F.parse_action
Env = _F.Env
score_fn = _F.score_fn
