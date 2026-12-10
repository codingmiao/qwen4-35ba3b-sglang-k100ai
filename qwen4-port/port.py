#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qwen4-port：让海光版 SGLang 0.5.18 镜像认得 Qwen4-35B-A3B（并修掉 gfx928 上 QSA 内核的崩溃）。

做法：包里带着在这个镜像上手移好的 40 个完整文件（files/）和其中 33 个的镜像原版（base/）。
apply 之前逐个核对容器里已安装文件的 sha256：
  - 等于 base/ 的 → 是这个镜像的原文件，备份后整体替换；
  - 等于 files/ 的 → 已经打过，跳过；
  - 都不是 / 原文件不存在 / 新增文件的位置上已经有别的东西 → 阻塞，一个文件都不写。
所以它只认一个镜像；镜像换了就对不上，需要重新移植，不会把别人的改动盖掉。

用法（容器内执行；只用标准库；不要加 -I）：
    python3 port.py preflight   [--quick] [--static-only]   只读体检
    python3 port.py apply       [--force]                   备份 + 替换（幂等）
    python3 port.py status                                 每个文件现在什么状态
    python3 port.py revert      [--force]                   还原成打补丁之前的样子
    python3 port.py overlay     [--overlay-dir DIR]         不改安装目录，生成一份"覆盖层"供试运行
退出码：0 = 完成；1 = 有没做成的 / 有阻塞项；2 = 用法或环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES_DIR = os.path.join(HERE, "files")
BASE_DIR = os.path.join(HERE, "base")
TESTS_DIR = os.path.join(HERE, "tests")
# 备份放哪。默认是包里的 state/；selftest 用环境变量指到临时目录，免得把真备份冲掉
STATE_DIR = os.environ.get("QWEN4PORT_STATE_DIR") or os.path.join(HERE, "state")

IMAGE = ("harbor.sourcefind.cn:5443/hcu/admin/base/custom:"
         "sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext")
SGLANG_VERSION = "0.5.18"
DEFAULT_OVERLAY = "/tmp/qwen4-overlay"

# 体检时逐个导入的模块（相对 files/ 的路径去掉 .py）和必须存在的接口
PROBES = [
    ("sglang.kernels.ops.quantization.fp4_fake_quant", ["fake_quant_compressed_kv", "fake_quant_fp4"]),
    ("sglang.srt.configs.qwen4_exp", ["Qwen4ExpConfig", "Qwen4MoeConfig", "Qwen4Config", "QWEN4_MODEL_TYPES"]),
    ("sglang.srt.entrypoints.openai.protocol", []),
    ("sglang.srt.entrypoints.openai.serving_chat", []),
    ("sglang.srt.entrypoints.openai.serving_responses", []),
    ("sglang.srt.function_call.core_types", []),
    ("sglang.srt.function_call.function_call_parser", []),
    ("sglang.srt.function_call.qwen4_detector", ["Qwen4Detector"]),
    ("sglang.srt.utils.hf_transformers.common", []),
    ("sglang.srt.utils.hf_transformers.config", []),
    ("sglang.srt.parser.reasoning_parser", []),
    ("sglang.srt.parser.template_detection", []),
    ("sglang.srt.parser.template_manager", []),
    ("sglang.srt.layers.attention.qsa.sparse_attn", ["_GFX928_CONFIGS"]),
    ("sglang.srt.layers.attention.qsa.mqa", ["triton_qsa_mqa_prefill", "_use_triton_qsa_mqa_prefill"]),
    ("sglang.srt.layers.hc_mix_triton", ["fused_hc_mix", "fused_hc_mix_supported", "hc_norm_gate_supported"]),
    ("sglang.srt.layers.hc_ple_conv", ["hc_ple_short_conv", "can_fuse_ple_short_conv"]),
    ("sglang.srt.layers.hc_sparse_prefill", ["hc_sparse_prefill", "hc_sparse_prefill_warmup", "HC_SPARSE_PREFILL_ENABLED"]),
    ("sglang.srt.layers.hcu_small_moe", ["small_moe_block", "small_moe_enabled"]),
    ("sglang.srt.layers.hyperconnection", ["GatedResidual", "_mix_compute_fast"]),
    ("sglang.srt.layers.logits_processor", ["lm_head_vec_supported", "lm_head_vec"]),
    ("sglang.srt.layers.quantization.unquant", ["hc_linear_vec_supported", "hc_linear_vec"]),
    ("sglang.srt.layers.hc_topk_sample", ["hc_sample_supported", "hc_sample"]),
    ("sglang.srt.layers.sampler", ["Sampler"]),
    ("sglang.srt.sampling.sampling_batch_info", ["SamplingBatchInfo"]),
    ("sglang.srt.models.qwen4_exp", []),
    ("sglang.srt.model_executor.runner.decode_cuda_graph_runner",
     ["HC_GRAPH_ROUTING", "_hc_time_decode_graphs", "_hc_slow_graph_sizes", "_hc_graph_routing", "_hc_decide_graph_routing"]),
]
PROBE_SCRIPT = r"""
import sys
import sglang.srt.configs.qwen4_exp as c
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.reasoning_parser import ReasoningParser
assert "qwen4" in c.QWEN4_MODEL_TYPES, c.QWEN4_MODEL_TYPES
assert FunctionCallParser.ToolCallParserEnum.get("qwen4") is not None, "tool-call 解析器里没有 qwen4"
assert ReasoningParser.DetectorMap.get("qwen4") is not None, "reasoning 解析器里没有 qwen4"
print("probe-ok")
"""

# [3/5] 用：一个进程里按顺序导入全部模块（torch 和 sglang 只导一遍）。单独起进程逐个导入也测过，
# 每个进程光 import 就要二十几秒，27 个模块要 13 分钟；合在一起半分钟左右。
PROBE_ALL = r"""
import importlib, sys, time, traceback
bad = []
for mod, names in PROBES_HERE:
    t = time.time()
    try:
        m = importlib.import_module(mod)
        for n in names:
            getattr(m, n)
    except Exception:
        bad.append(mod)
        print("FAIL  %s" % mod)
        traceback.print_exc(file=sys.stdout)
    else:
        print("ok    %s  (%.1fs)" % (mod, time.time() - t))
print("probes-done %d/%d" % (len(PROBES_HERE) - len(bad), len(PROBES_HERE)))
sys.exit(1 if bad else 0)
"""

# 状态
PRISTINE, NEW_ABSENT, PATCHED = "PRISTINE", "NEW_ABSENT", "PATCHED"
MISSING, FOREIGN_NEW, MODIFIED = "MISSING", "FOREIGN_NEW", "MODIFIED"
BLOCKING = (MISSING, FOREIGN_NEW, MODIFIED)
STATE_NOTE = {
    PRISTINE: "镜像原文件，可以替换",
    NEW_ABSENT: "新增文件，位置是空的",
    PATCHED: "已打补丁",
    MISSING: "镜像里没有这个文件（镜像和移植包对不上）",
    FOREIGN_NEW: "镜像里已经有同名文件且内容不同（镜像和移植包对不上）",
    MODIFIED: "既不是镜像原文件也不是补丁版（有人改过）",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kit_files():
    out = []
    for root, _, names in os.walk(FILES_DIR):
        for name in names:
            if name.endswith(".py"):
                out.append(os.path.relpath(os.path.join(root, name), FILES_DIR))
    return sorted(out)


class Kit:
    def __init__(self, sglang_root):
        self.root = os.path.abspath(sglang_root)
        self.files = kit_files()

    def installed(self, rel):
        return os.path.join(self.root, rel)

    def backup(self, rel):
        return os.path.join(STATE_DIR, "backup", rel)

    def state(self, rel):
        dst = self.installed(rel)
        base = os.path.join(BASE_DIR, rel)
        new = os.path.join(FILES_DIR, rel)
        if not os.path.exists(base):  # 包里新增的文件
            if not os.path.lexists(dst):
                return NEW_ABSENT
            return PATCHED if sha256_file(dst) == sha256_file(new) else FOREIGN_NEW
        if not os.path.isfile(dst):
            return MISSING
        s = sha256_file(dst)
        if s == sha256_file(new):
            return PATCHED
        return PRISTINE if s == sha256_file(base) else MODIFIED


# ---------- 定位 sglang ----------
def find_sglang_root(explicit):
    if explicit:
        if not os.path.isfile(os.path.join(explicit, "__init__.py")) or not os.path.isdir(os.path.join(explicit, "srt")):
            raise EnvError(f"--sglang-root 不像 sglang 包目录（要有 __init__.py 和 srt/）：{explicit}")
        return os.path.abspath(explicit)
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.origin:
        raise EnvError("找不到 sglang 包。在装了 sglang 的容器里跑，或用 --sglang-root 指定包目录")
    root = os.path.dirname(spec.origin)
    if not os.path.isdir(os.path.join(root, "srt")):
        raise EnvError(f"找到的 sglang 不像完整的包：{spec.origin}")
    return root


def sglang_version(root):
    try:
        ns = {}
        with open(os.path.join(root, "version.py"), encoding="utf-8") as f:
            exec(compile(f.read(), "version.py", "exec"), ns)
        return str(ns.get("__version__", ""))
    except OSError:
        return ""


class EnvError(Exception):
    pass


# ---------- 覆盖层：不改安装目录，把 files/ "盖"在 sglang 上 ----------
def build_overlay(root, out_dir):
    """out_dir/sglang 是一棵符号链接农场，只有被替换的文件是真文件。用 PYTHONPATH=out_dir 即可生效。"""
    pkg = os.path.basename(root)
    target = os.path.join(out_dir, pkg)
    if os.path.lexists(target):
        shutil.rmtree(target)
    os.makedirs(target)
    files = Kit(root).files
    # 被替换的文件和它们的所有上级目录都必须是"真"的：文件是真文件（否则下面往里拷内容时会顺着
    # 符号链接写进安装目录！），上级目录是真目录（不能是指向原目录的链接）
    real = set(files)
    for rel in files:
        d = os.path.dirname(rel)
        while d:
            real.add(d)
            d = os.path.dirname(d)

    def populate(src, dst, prefix):
        for name in os.listdir(src):
            s_path, d_path = os.path.join(src, name), os.path.join(dst, name)
            rel = f"{prefix}/{name}" if prefix else name
            if rel in real and os.path.isdir(s_path):
                os.mkdir(d_path)
                populate(s_path, d_path, rel)
            elif rel not in real:
                os.symlink(s_path, d_path)

    populate(root, target, "")
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(target, rel)), exist_ok=True)  # 新增文件的目录镜像里可能没有
        shutil.copyfile(os.path.join(FILES_DIR, rel), os.path.join(target, rel))
    return out_dir


# ---------- 输出 ----------
def report_states(kit, states):
    width = max(len(r) for r in kit.files)
    for rel in kit.files:
        print(f"  {states[rel]:<11} {rel.ljust(width)}  {STATE_NOTE[states[rel]]}")


def blockers(states):
    return [r for r, s in states.items() if s in BLOCKING]


def write_file(dst, content_path):
    """原子替换；保留原文件的权限位。"""
    mode = None
    if os.path.exists(dst):
        mode = os.stat(dst).st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=".qwen4port-", dir=os.path.dirname(dst) or ".")
    try:
        with open(fd, "wb") as out, open(content_path, "rb") as src:
            shutil.copyfileobj(src, out)
            out.flush()
            os.fsync(out.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    drop_pyc(dst)


def drop_pyc(py_path):
    cache = os.path.join(os.path.dirname(py_path), "__pycache__")
    stem = os.path.basename(py_path)[:-3] + "."
    if not os.path.isdir(cache):
        return
    for name in os.listdir(cache):
        if name.startswith(stem) and name.endswith(".pyc") and ".cpython-" in name:
            try:
                os.unlink(os.path.join(cache, name))
            except OSError:
                pass


def make_backup(src, bk):
    """把即将被覆盖的文件存进 state/backup/。只留第一次打补丁前的样子，已有的备份不覆盖。"""
    if os.path.exists(bk):
        return
    os.makedirs(os.path.dirname(bk), exist_ok=True)
    shutil.copy2(src, bk)


# ---------- 命令 ----------
def cmd_apply(kit, args):
    states = {rel: kit.state(rel) for rel in kit.files}
    bad = blockers(states)
    if bad and not args.force:
        print(f"有 {len(bad)} 个文件和这个移植包对不上，apply 一个文件都没写（全有或全无）：")
        report_states(kit, states)
        print("确认要盖掉它们：python3 port.py apply --force（被盖的文件先备份到 state/backup/）")
        return 1
    if all(s == PATCHED for s in states.values()):
        print(f"已经是打过补丁的状态（{len(kit.files)} 个文件），没有要写的。")
        return 0
    written = 0
    for rel in kit.files:
        dst = kit.installed(rel)
        if states[rel] == PATCHED:
            continue
        if os.path.isfile(dst):
            make_backup(dst, kit.backup(rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        write_file(dst, os.path.join(FILES_DIR, rel))
        written += 1
    after = {rel: kit.state(rel) for rel in kit.files}
    report_states(kit, after)
    if any(s != PATCHED for s in after.values()):
        print("有文件写完以后校验不过，见上表。还原：python3 port.py revert")
        return 1
    print(f"apply 完成：写入 {written} 个，共 {len(kit.files)} 个文件。还原：python3 port.py revert")
    return 0


def cmd_revert(kit, args):
    """只还原"确实是移植包写下去的内容"。打完补丁以后又被人改过的文件，默认不动；--force 也只还原
    state/backup/ 里有备份的（备份 = 我们动手之前的样子）。从来没被这个包备份过的文件任何情况下都不删：
    那不是这个包写的。"""
    states = {rel: kit.state(rel) for rel in kit.files}
    touched, skipped = [], []
    for rel in kit.files:
        st = states[rel]
        if st in (PRISTINE, NEW_ABSENT):
            continue
        if st == PATCHED or (args.force and os.path.isfile(kit.backup(rel))):
            touched.append(rel)
        else:
            skipped.append(rel)  # MODIFIED 且没有备份；或 FOREIGN_NEW（不是这个包写的）
    if skipped:
        print("这些文件不是补丁版，revert 没碰它们：")
        for rel in skipped:
            print(f"  {states[rel]:<11} {rel}  {STATE_NOTE[states[rel]]}")
        print("打完补丁以后又被改过的：确认要丢弃就 python3 port.py revert --force（还原成备份）")
        return 1
    restored, failed = 0, []
    for rel in touched:
        dst, bk = kit.installed(rel), kit.backup(rel)
        base = os.path.join(BASE_DIR, rel)
        try:
            if os.path.isfile(bk):
                write_file(dst, bk)
                os.unlink(bk)
            elif os.path.exists(base):
                write_file(dst, base)
            elif os.path.lexists(dst) and states[rel] == PATCHED:
                os.unlink(dst)  # 包里新增的文件，内容还是补丁版，没备份可还原 => 删掉
                drop_pyc(dst)
            restored += 1
        except OSError as e:
            failed.append((rel, str(e)))
    after = {rel: kit.state(rel) for rel in kit.files}
    report_states(kit, after)
    for rel, msg in failed:
        print(f"  还原失败：{rel}：{msg}")
    if failed:
        return 1
    print(f"revert 完成：处理 {restored} 个文件，已安装的 sglang 回到打补丁之前"
          + ("（state/backup/ 没了，用的是包里的镜像原文件）" if not os.path.isdir(os.path.join(STATE_DIR, "backup")) else "") + "。")
    return 0


def cmd_status(kit, args):
    states = {rel: kit.state(rel) for rel in kit.files}
    report_states(kit, states)
    n = sum(1 for s in states.values() if s == PATCHED)
    print(f"{n}/{len(kit.files)} 已打补丁；sglang：{kit.root}（version {sglang_version(kit.root) or '?'}）")
    return 0 if n == len(kit.files) else 1


def cmd_overlay(kit, args):
    out_dir = os.path.abspath(args.overlay_dir or DEFAULT_OVERLAY)
    build_overlay(kit.root, out_dir)
    print(f"覆盖层已生成：{out_dir}（安装目录没动）")
    print("用法：PYTHONPATH=" + out_dir + " python3 -m sglang.launch_server ...")
    print("删掉这个目录即失效。")
    return 0


# ---------- preflight ----------
def stage_static(kit):
    ver = sglang_version(kit.root)
    problems = []
    if ver != SGLANG_VERSION:
        problems.append(f"sglang 版本是 {ver or '读不到'}，这个包是给 {SGLANG_VERSION}（镜像 …{IMAGE[-40:]}）做的")
    states = {rel: kit.state(rel) for rel in kit.files}
    bad = blockers(states)
    print(f"[1/5] 静态核对  sglang：{kit.root}（version {ver or '?'}）")
    report_states(kit, states)
    if bad:
        problems.append(f"{len(bad)} 个文件和这个镜像对不上（见上表）")
    for rel in kit.files:
        path = os.path.join(FILES_DIR, rel)
        with open(path, encoding="utf-8") as f:
            try:
                compile(f.read(), path, "exec")
            except SyntaxError as e:
                problems.append(f"files/{rel} 有语法错误：{e}")
    return problems, states


def run(cmd, env, cwd, timeout=1800):
    try:
        p = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", f"超时（{timeout}s）"
    return p.returncode, p.stdout, p.stderr


def tail(text, n=12):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join("      " + ln[:200] for ln in lines[-n:])


def probe_modules(env, cwd, probes):
    """导入探针。先在一个进程里按顺序导入全部（模块名, 要有的属性名）；合在一起导不进的，再各自单独起进程导一遍，
    分清是“本身导不进”还是“和别的模块一起导入时才失败”（两种都算问题）。返回 [(模块, "alone" | "together" | "crashed", 输出)]。"""
    script = "PROBES_HERE = %r\n" % (probes,) + PROBE_ALL
    rc, out, err = run([sys.executable, "-c", script], env, cwd, 900)
    if rc == 0 and "probes-done %d/%d" % (len(probes), len(probes)) in out:
        return []
    lines = out.splitlines()
    bad = [ln.split()[1] for ln in lines if ln.startswith("FAIL ")]
    if not bad:
        # 进程没走到最后就退了（超时、段错误之类）：没有逐个模块的结果，全部单独起进程再查一遍
        bad = [mod for mod, _ in probes]
    failed = []
    for mod, names in probes:
        if mod not in bad:
            continue
        code = f"import importlib\nm = importlib.import_module({mod!r})\n" + "".join(f"getattr(m, {n!r})\n" for n in names)
        rc2, out2, err2 = run([sys.executable, "-c", code], env, cwd, 600)
        if rc2 != 0:
            failed.append((mod, "alone", err2 or out2))
            continue
        if "probes-done" not in out:
            continue
        # 单独能导入、合在一起才失败的：把合在一起那次的输出里属于这个模块的那一段拿出来
        sect, keep = [], False
        for ln in lines:
            if ln.startswith(("ok ", "FAIL ", "probes-done")):
                keep = ln.startswith("FAIL ") and ln.split()[1] == mod
            elif keep:
                sect.append(ln)
        failed.append((mod, "together", "\n".join(sect)))
    if not failed and rc != 0:
        failed.append(("全部模块", "crashed", (err or out)[-2000:]))
    return failed


def stage_runtime(kit, quick):
    """在覆盖层上做导入探针 / 上游单测 / GPU 内核自检。全程不写安装目录。"""
    problems = []
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONWARNINGS"] = "ignore"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    work = tempfile.mkdtemp(prefix="qwen4port-preflight-")
    try:
        build_overlay(kit.root, work)
        env["PYTHONPATH"] = work
        print("[2/5] 已生成临时覆盖层（体检用完即删，安装目录不动）")
        # 2) 逐个导入 + 接口
        print("[3/5] 导入探针")
        rc, out, err = run([sys.executable, "-c", PROBE_SCRIPT], env, work, 600)
        if rc != 0 or "probe-ok" not in out:
            problems.append("导入探针失败（torch 导不进来就先 source /opt/dtk/env.sh，并在 /tmp 下跑）")
            print(tail(err or out))
        else:
            failed = probe_modules(env, work, PROBES)
            why = {"alone": "单独起进程也导不进", "together": "单独起进程能导入，和别的模块一起导入时才失败",
                   "crashed": "每个模块单独起进程都能导入，合在一个进程里导入时进程异常退出（超时或崩了）"}
            for mod, kind, text in failed:
                problems.append(f"导入 {mod} 失败（{why[kind]}）")
                print(f"      {mod}：{why[kind]}\n" + tail(text, 8))
            print(f"      {len(PROBES) - len(failed)}/{len(PROBES)} 个模块都能导入，qwen4 解析器已登记")
        if quick:
            print("[4/5] 上游单测      --quick 跳过")
            print("[5/5] 内核自检  --quick 跳过")
            return problems
        # 3) 上游单测
        print("[4/5] 上游单测（Qwen4 配置 / 工具调用 / 内容格式）")
        # 跳过的那个上游单测断言了 FunctionCallParser.owns_tool_format()：上游新版才有这个接口，海光版没有
        rc, out, err = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k",
                            "not test_auto_tool_choice_without_strict_tools_installs_no_grammar",
                            "configs", "function_call", "parser"], env, TESTS_DIR, 1200)
        summary = [ln for ln in out.splitlines() if " passed" in ln or " failed" in ln or "error" in ln.lower()]
        print(tail("\n".join(summary) or out + err, 4))
        if rc != 0:
            problems.append("上游单测没全过")
        # 4) GPU 内核
        print("[5/5] 内核自检（QSA 稀疏注意力 + indexer 打分 + hc_mix 混合 + K/V FP4 舍入 + MoE 解码路径 + 少行数 MoE 整块融合 + indexer 融合内核 + indexer 解码打分 + 小批量 lm_head 向量内核 + 小批量线性层向量内核 + top-k / top-p 采样融合 + 稀疏注意力解码内核 + PLE 短卷积的 prefill 内核 + 索引器 top-k 的排序 / 并列定序 + 慢图改道的判定，要编译 triton / tilelang，要占一下卡；19 个自检脚本各起一个进程）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/attention/qsa/sparse_attn.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "qsa_gfx928_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 20))
        if rc == 1:
            problems.append("gfx928 上 QSA 内核自检没过")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/attention/qsa/mqa.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "qsa_idx_fast_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 20))
        if rc == 1:
            problems.append("QSA indexer 打分的 Triton 路径自检没过")
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "qsa_idx_dec_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 20))
        if rc == 1:
            problems.append("QSA indexer 解码打分的 Triton 路径自检没过（和 tilelang 版不逐位相同，或编了不止一份）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_mix_triton.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hc_mix_det_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 40))
        if rc == 1:
            problems.append("hc_mix 内核自检没过（精度或逐位复现）")
        sha = sha256_file(os.path.join(FILES_DIR, "kernels/ops/quantization/fp4_fake_quant.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "kv_fp4_fast_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 20))
        if rc == 1:
            problems.append("K/V FP4 舍入的 Triton 路径自检没过（和 torch 版不逐位相同）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py")) + " " + sha256_file(
            os.path.join(FILES_DIR, "srt/layers/moe/moe_runner/triton_utils/fused_moe.py"))
        a, f = sha.split()
        rc, out, err = run(
            [sys.executable, os.path.join(TESTS_DIR, "moe_dec_fast_test.py"), "--expect-sha-align", a, "--expect-sha-fm", f],
            env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("MoE 解码路径（精简版 moe_align + Triton 激活内核）自检没过")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hcu_small_moe.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hcu_small_moe_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("少行数 MoE 整块融合自检没过（精度或逐位复现）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_mix_triton.py"))
        sha_hc = sha256_file(os.path.join(FILES_DIR, "srt/layers/hyperconnection.py"))
        rc, out, err = run(
            [sys.executable, os.path.join(TESTS_DIR, "hc_norm_gate_test.py"), "--expect-sha", sha, "--expect-sha-hc", sha_hc],
            env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("hyper-connection 归一化 + 门控内核自检没过（精度或认领的规矩）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/attention/qsa/qsa_indexer.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "qsa_index_fused_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("indexer 融合内核（归一化 + RoPE + 写缓存）自检没过（和原路径对不上，或 cuda graph 里不一样）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/logits_processor.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "lm_head_vec_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("小批量 lm_head 向量内核自检没过（精度、分派、cuda graph 或开关）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/quantization/unquant.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "linear_vec_test.py"), "--expect-sha", sha], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("小批量线性层向量内核自检没过（精度、分派、cuda graph 或开关）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_topk_sample.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "topk_sample_test.py"), "--expect-sha", sha], env, work, 1800)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("top-k / top-p / min-p 采样融合内核自检没过（保留集合、抽样、接线或 top_ks_cpu 的维护）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_sparse_decode.py"))
        sha_sa = sha256_file(os.path.join(FILES_DIR, "srt/layers/attention/qsa/sparse_attn.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hc_sparse_decode_test.py"), "--expect-sha", sha, "--expect-sha-qsa", sha_sa], env, work, 1800)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("稀疏注意力解码内核自检没过（对原内核的精度、分段规则、cuda graph、接线、开关，或 V 按 token 连续时的压实）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_ple_conv.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hc_ple_conv_test.py"), "--expect-sha", sha], env, work, 1800)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("PLE 短卷积 prefill 内核自检没过（和原路径不逐位相同、不该接的情形没退回原路径、接线或开关）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/layers/hc_sparse_prefill.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hc_sparse_prefill_test.py"), "--expect-sha", sha], env, work, 2400)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("稀疏注意力 prefill 内核自检没过（对 fp32 参考的精度、重复项、下标排法、阈值、接线或开关）")
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "topk_tie_test.py")], env, work, 1200)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 20))
        if rc == 1:
            problems.append("索引器 top-k 排序 / 并列定序自检没过（和参考不逐个相同，或连调 30 遍不一样）")
        sha = sha256_file(os.path.join(FILES_DIR, "srt/model_executor/runner/decode_cuda_graph_runner.py"))
        rc, out, err = run([sys.executable, os.path.join(TESTS_DIR, "hc_graph_routing_test.py"), "--expect-sha", sha], env, work, 600)
        if rc == 2:
            problems.append("内核自检环境不对")
        print(tail(out + err, 12))
        if rc == 1:
            problems.append("慢图改道自检没过（判慢图、改道表或接线）")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return problems


def cmd_preflight(kit, args):
    problems, _ = stage_static(kit)
    if not args.static_only:
        problems += stage_runtime(kit, args.quick)
    if problems:
        print(f"\n结论：{len(problems)} 个阻塞项")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n结论：没有阻塞项，可以 python3 port.py apply")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sglang-root", default=None, help="sglang 包目录（默认自动找）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("preflight", cmd_preflight), ("apply", cmd_apply), ("status", cmd_status), ("revert", cmd_revert), ("overlay", cmd_overlay)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name == "preflight":
            p.add_argument("--quick", action="store_true", help="跳过上游单测和 GPU 内核自检")
            p.add_argument("--static-only", action="store_true", help="只做静态核对（不导入任何东西，没装 torch 也能跑）")
        if name in ("apply", "revert"):
            p.add_argument("--force", action="store_true", help="盖掉对不上的文件 / 丢弃打补丁之后的改动")
        if name == "overlay":
            p.add_argument("--overlay-dir", default=None, help=f"覆盖层目录（默认 {DEFAULT_OVERLAY}）")
    args = ap.parse_args(argv)
    try:
        root = find_sglang_root(args.sglang_root)
    except EnvError as e:
        print(f"环境错误：{e}")
        return 2
    kit = Kit(root)
    return args.fn(kit, args)


if __name__ == "__main__":
    sys.exit(main())
