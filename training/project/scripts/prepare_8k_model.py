"""Create an explicit 8k SDK bundle without modifying pinned source weights/config."""
import _bootstrap
import hashlib
import json
from pathlib import Path
from laya_usersim.context import DEFAULT_MODEL,CONTEXT_LENGTH,HEAD_LENGTH

source=Path('models/laya-multilingual');out=Path(DEFAULT_MODEL);out.mkdir(exist_ok=True)
encoder=json.loads((source/'encoder/config.json').read_text())
assert encoder['max_position_embeddings']>=CONTEXT_LENGTH
for name in ['model.safetensors','encoder','tokenizer']:
    target=out/name
    if not target.exists():target.symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
cfg=json.loads((source/'rl_agent_config.json').read_text());cfg.update(max_len=CONTEXT_LENGTH,head_max_len=HEAD_LENGTH,attn_implementation='sdpa')
(out/'rl_agent_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
(out/'runtime_provenance.json').write_text(json.dumps({'source_model':str(source),'source_agent_config_sha256':hashlib.sha256((source/'rl_agent_config.json').read_bytes()).hexdigest(),'max_len_override':CONTEXT_LENGTH,'weights':'unchanged symlink to pinned released weights','not_a_finetuned_checkpoint':True},indent=2)+'\n')
print(f'Prepared {out}: max_len={CONTEXT_LENGTH}')
