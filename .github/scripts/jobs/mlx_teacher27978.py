# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

assert platform.system() == "Darwin" and platform.machine() == "arm64"
source = Path("unsloth/__init__.py").read_bytes()
old = b'("reward_funcs", "reward_processing_classes")'
new = old[:-1] + b', "teacher_model")'
assert source.count(new) == 1
base = source.replace(new, old)
assert (
    hashlib.sha256(base).hexdigest()
    == "aa80d30be49a4116c6e2a7cc9e66bfa320fa93f3e8628cf6c971a319de411a6d"
)
probe = """
from pathlib import Path
import sys
import unsloth, trl
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
assert Path(unsloth.__file__).resolve() == Path('unsloth/__init__.py').resolve()
assert unsloth.DEVICE_TYPE == 'mlx'
arm = sys.argv[1]
print(arm, unsloth.__file__, mx.default_device(), trl.__version__, flush=True)
mx.random.seed(27978)
student, teacher = nn.Embedding(16, 16), nn.Embedding(16, 16)
def reward(completions, **kw):
    return [0.0] * len(completions)
def train(coef, rewards, **kw):
    cfg = trl.GRPOConfig(num_generations=2, per_device_train_batch_size=2, max_completion_length=6,
                        unsloth_distillation_coef=coef, rollout_logprobs_as_old=True)
    return trl.GRPOTrainer(student, rewards, cfg, [], None, object(), **kw)
assert train(0, [reward]).reward_funcs == [reward]
assert train(1, [])._grpo_teacher_model is None
assert train(1, [], teacher_model=None)._grpo_teacher_model is None
def rejects(kind, needle, f):
    try:
        f()
    except kind as e:
        print(arm, str(e), flush=True)
        assert needle in str(e)
        return
    raise AssertionError(needle)
rejects(NotImplementedError, 'typo_teacher', lambda: train(1, [], typo_teacher=teacher))
rejects(NotImplementedError, 'teacher_model', lambda: trl.DPOTrainer(model=student, train_dataset=[], teacher_model=teacher))
if arm == 'base':
    rejects(NotImplementedError, 'unsupported GRPOTrainer kwargs cannot be ignored safely: teacher_model',
            lambda: train(1, [], teacher_model=teacher))
else:
    rejects(ValueError, 'unsloth_distillation_coef is 0', lambda: train(0, [reward], teacher_model=teacher))
    rejects(ValueError, 'model being trained', lambda: train(1, [], teacher_model=student))
    rejects(ValueError, 'logit widths differ', lambda: train(1, [], teacher_model=nn.Embedding(16, 17)))
    assert train(1, [], teacher_model='base')._grpo_teacher_model is None
    t = train(1, [], teacher_model=teacher)
    assert t._grpo_teacher_model is teacher and not teacher.training
    assert not tree_flatten(teacher.trainable_parameters()) and tree_flatten(student.trainable_parameters())
    data = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    def logps(model):
        p = mx.log(mx.softmax(model(data[:, :-1]), axis=-1))
        return mx.take_along_axis(p, data[:, 1:, None], axis=-1).squeeze(-1)
    scores = t._grpo_teacher_scorer(student)(student, data)
    error = mx.max(mx.abs(scores - logps(teacher))).item()
    gap = mx.max(mx.abs(scores - logps(student))).item()
    print('teacher retained, frozen; max abs error', error, 'student gap', gap, flush=True)
    assert error < 1e-5 and gap > 1e-4
    rejects(NotImplementedError, 'GRPOConfig', lambda: train(1, [reward], seed=42, teacher_model=teacher))
    assert train(1, [reward], teacher_model=teacher)._grpo_teacher_model is teacher
    from mlx_lm.models import llama
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from types import SimpleNamespace
    import math
    spec = llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                           num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64)
    learner, mentor = llama.Model(spec), llama.Model(spec)
    learner.freeze()
    linear_to_lora_layers(learner, 2, {"rank":4, "scale":2.0, "dropout":0.0, "keys":["self_attn.q_proj"]})
    tok = SimpleNamespace(eos_token_id=2, pad_token_id=0, encode=lambda text, **_: [3+ord(c)%61 for c in text],
                          decode=lambda ids, **_: ''.join(chr(97+int(i)%26) for i in ids), save_pretrained=lambda *_: None)
    cfg = trl.GRPOConfig(output_dir='out', max_steps=2, logging_steps=1, save_strategy='no',
                         num_generations=2, per_device_train_batch_size=2, gradient_accumulation_steps=1,
                         max_completion_length=6, max_seq_length=32, learning_rate=0.01, weight_decay=0.0,
                         unsloth_distillation_coef=1.0, rollout_logprobs_as_old=True)
    tr = trl.GRPOTrainer(model=learner, teacher_model=mentor, processing_class=tok, reward_funcs=[],
                         args=cfg, train_dataset=[{'prompt':'abc'}, {'prompt':'hello'}])
    assert tr._grpo_teacher_model is mentor
    before = {k:mx.array(v) for k,v in tree_flatten(learner.trainable_parameters())}
    tr.train()
    kl = [row['distillation/teacher_kl'] for row in tr.state.log_history if 'distillation/teacher_kl' in row]
    moved = sum(not mx.array_equal(before[k],v).item() for k,v in tree_flatten(learner.trainable_parameters()))
    print('tiny LoRA: teacher KL', kl, 'changed tensors', moved, 'of', len(before), flush=True)
    assert len(kl) >= 2 and all(map(math.isfinite, kl)) and moved > 0
"""
test = "tests/test_mlx_trl_lazy_all.py"
target = test + "::test_trl_trainers_zoo_implements_are_mapped"
for arm, content in (("base", base), ("head", source)):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        shutil.copytree("unsloth", root / "unsloth", ignore = shutil.ignore_patterns("__pycache__"))
        (root / "unsloth/__init__.py").write_bytes(content)
        (root / "tests").mkdir()
        shutil.copyfile(test, root / test)
        env = dict(os.environ, PYTHONPATH = temp, PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1")
        subprocess.run([sys.executable, "-c", probe, arm], cwd = root, env = env, check = True)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-rs", target if arm == "base" else test],
            cwd = root,
            env = env,
            text = True,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
        )
        print(arm, result.stdout[-6000:], flush = True)
        if arm == "base":
            assert (
                result.returncode == 1
                and "unsupported GRPOTrainer kwargs cannot be ignored safely: teacher_model"
                in result.stdout
            )
        else:
            assert result.returncode == 0 and "20 passed" in result.stdout
Path(sys.argv[sys.argv.index("--out") + 1]).write_text(
    json.dumps({"finished": True, "verdict": "FIX_CONFIRMED"})
)
