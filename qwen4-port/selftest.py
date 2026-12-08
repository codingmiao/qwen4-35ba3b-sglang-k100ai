#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qwen4-port 的本机自测：不需要 DCU、不需要装 sglang。

它用包里的 base/（镜像原文件）在临时目录里搭一个假的"已安装 sglang"，然后把 port.py 的
命令各跑一遍：核对、替换、幂等、还原、对不上时拒写、改过之后拒还原、环境错误。
只测 port.py 的逻辑；补丁在真机上能不能跑要靠容器里的 `python3 port.py preflight`。

    python3 -I selftest.py        # 退出码 0 = 全过
"""
from __future__ import annotations

import ast
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.join(HERE, "port.py")
# 备份不落在包的 state/ 里（那里可能放着真备份），而是自测专用的临时目录
STATE = tempfile.mkdtemp(prefix="qwen4port-selftest-state-")
os.environ["QWEN4PORT_STATE_DIR"] = STATE
FILES, BASE = os.path.join(HERE, "files"), os.path.join(HERE, "base")
NEW_FILES = [
    "kernels/ops/quantization/fp4_fake_quant.py", "srt/function_call/qwen4_detector.py",
    "srt/layers/hcu_small_moe.py", "srt/layers/hc_topk_sample.py", "srt/layers/hc_sparse_decode.py",
    "srt/layers/hc_ple_conv.py",
]
PATCHED_EXISTING = "srt/configs/qwen4_exp.py"
SPARSE = "srt/layers/attention/qsa/sparse_attn.py"

sys.path.insert(0, HERE)
import port as port_mod  # noqa: E402  （只用它的常量 / 文件清单）

N_FILES = len(port_mod.kit_files())
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  —— {detail}" if detail and not cond else ""))
    return bool(cond)


def run(*args, cwd=None):
    """--sglang-root 是全局参数，要放在子命令前面。"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if len(args) > 1 and args[0] in ("--force", "--quick", "--static-only"):
        raise AssertionError("参数顺序不对")
    argv = list(args)
    if "--sglang-root" in argv:
        i = argv.index("--sglang-root")
        argv[0:0] = [argv.pop(i), argv.pop(i)]
    p = subprocess.run([sys.executable, "-I", PORT, *argv], capture_output=True, text=True, env=env, cwd=cwd or tempfile.gettempdir())
    return p.returncode, p.stdout + p.stderr


def sha(path):
    return port_mod.sha256_file(path)


def make_tree():
    """假的已安装 sglang：只有版本信息和 base/ 里的原文件。"""
    site = tempfile.mkdtemp(prefix="qwen4port-selftest-")
    root = os.path.join(site, "sglang")
    os.makedirs(os.path.join(root, "srt"))
    with open(os.path.join(root, "__init__.py"), "w") as f:
        f.write("__version__ = '0.5.18'\n")
    with open(os.path.join(root, "version.py"), "w") as f:
        f.write("__version__ = '0.5.18'\n")
    # 一个不相干的文件，用来确认移植包不会碰别的东西
    os.makedirs(os.path.join(root, "srt", "managers"))
    with open(os.path.join(root, "srt", "managers", "other.py"), "w") as f:
        f.write("X = 1\n")
    for root_dir, _, names in os.walk(BASE):
        for name in names:
            src = os.path.join(root_dir, name)
            dst = os.path.join(root, os.path.relpath(src, BASE))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    return site, root


def state_of(root):
    return {rel: port_mod.Kit(root).state(rel) for rel in port_mod.kit_files()}


def matches(root, kind_dir):
    ""f"root 里的这 {N_FILES} 个文件：kind_dir 里有的必须逐字节相同，kind_dir 里没有的必须不存在。"""
    want = port_mod.kit_files()
    for rel in want:
        a, b = os.path.join(root, rel), os.path.join(kind_dir, rel)
        if not os.path.exists(b):
            if os.path.exists(a):
                return False
        elif not os.path.exists(a) or not filecmp.cmp(a, b, shallow=False):
            return False
    return True


def section(title):
    print(f"\n== {title}")


def main():
    print(f"qwen4-port 自测：{N_FILES} 个文件，Python {sys.version.split()[0]}")
    section("包自身")
    N_NEW = len(NEW_FILES)
    check("files/ 里有新增文件和替换文件各至少一个", N_NEW == 6 and N_FILES > N_NEW)
    check("base/ + files/ 的文件清单对得上（files/ = base/ + 新增）",
          sorted(os.path.relpath(os.path.join(r, n), BASE) for r, _, ns in os.walk(BASE) for n in ns)
          == sorted(p for p in port_mod.kit_files() if p not in NEW_FILES))
    ok = True
    for rel in port_mod.kit_files():
        path = os.path.join(FILES, rel)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        try:
            ast.parse(src, feature_version=(3, 10))  # 容器是 Python 3.10
        except SyntaxError as e:
            ok = check(f"files/{rel} 能按 3.10 语法解析", False, str(e))
            continue
        base = os.path.join(BASE, rel)
        if os.path.exists(base) and filecmp.cmp(path, base, shallow=False):
            ok = check(f"files/{rel} 和 base/ 不一样", False)
    check("files/ 全部能按 Python 3.10 语法解析，且和各自的原文件不同", ok)
    check("上游单测和内核自检都在", all(os.path.exists(os.path.join(HERE, "tests", p)) for p in (
        "configs/test_qwen4_config.py", "function_call/test_qwen4_detector.py",
        "parser/test_qwen4_content_format.py", "qsa_gfx928_test.py", "hc_mix_det_test.py",
        "hcu_small_moe_test.py", "hc_norm_gate_test.py", "qsa_index_fused_test.py", "lm_head_vec_test.py", "linear_vec_test.py", "topk_sample_test.py",
        "hc_sparse_decode_test.py", "topk_tie_test.py", "hc_row_shard_test.py", "hc_ple_conv_test.py")))
    check("version.py 里声明的版本和镜像一致", port_mod.SGLANG_VERSION in port_mod.IMAGE)
    # 第 32 个文件：scheduler.py 只比镜像原文件多一个 _make_abort_req（纯新增，别的行一个字都不能动）
    N_HELPER = 9  # 多出来的行数（定义 + 注释 + 两个空行）
    sch_b = open(os.path.join(BASE, "srt/managers/scheduler.py"), encoding="utf-8").read().splitlines()
    sch_src = open(os.path.join(FILES, "srt/managers/scheduler.py"), encoding="utf-8").read()
    sch_f = sch_src.splitlines()
    i = next((k for k, (a, b) in enumerate(zip(sch_b, sch_f)) if a != b), min(len(sch_b), len(sch_f)))
    check(f"scheduler.py 只比原文件多一段（前面逐行相同，后面去掉多出来的 {N_HELPER} 行以后也相同）",
          len(sch_f) == len(sch_b) + N_HELPER and sch_f[:i] == sch_b[:i] and sch_f[i + N_HELPER:] == sch_b[i:], str(i))
    sch = "\n".join(sch_f[i:i + N_HELPER])
    check("多出来的是 _make_abort_req 的定义（rid + finished_reason），定义在两处调用之前",
          sch.startswith("def _make_abort_req(request: Req") and "AbortReq(rid=request.rid, finished_reason=finished_reason)" in sch
          and "\n".join(sch_f[:i]).count("_make_abort_req(") == 0 and "\n".join(sch_f[i + N_HELPER:]).count("_make_abort_req(") == 2, sch[:200])
    # 这个函数用到的名字（参数注解、返回值注解、函数体）必须都是这个文件模块级已经绑定的（导入 / 定义 / 赋值），
    # 不然 import 的时候就是 NameError、服务起不来（第一版写了没导入的 FinishReasonDict，就是这么挂的）
    tree = ast.parse(sch_src)
    bound = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.Try, ast.If, ast.For, ast.With)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    bound.add(sub.id)
                elif isinstance(sub, ast.alias):
                    bound.add(sub.asname or sub.name.split(".")[0])
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_make_abort_req")
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - {a.arg for a in fn.args.args}
    check("_make_abort_req 用到的名字都是 scheduler.py 模块级绑定过的", used <= bound, str(sorted(used - bound)))

    # 第 33 个文件：fast_topk.py = 镜像原文件 + 四段纯新增（import、排查钩子和后处理内核、文档串、调用点），别的行一个字都不能动
    import difflib
    ftk_b = open(os.path.join(BASE, "kernels/ops/elementwise/fast_topk.py"), encoding="utf-8").read().splitlines(keepends=True)
    ftk_f = open(os.path.join(FILES, "kernels/ops/elementwise/fast_topk.py"), encoding="utf-8").read().splitlines(keepends=True)
    ops = [o for o in difflib.SequenceMatcher(None, ftk_b, ftk_f, autojunk=False).get_opcodes() if o[0] != "equal"]
    cut = [(ftk_b[o[1]:o[2]], ftk_f[o[3]:o[4]]) for o in ops]
    replaced = [c for c in cut if c[0]]
    check("fast_topk.py 相对原文件只有 5 处改动：4 处纯新增 + 文档串那一行（新行以原来那行的文字开头）",
          [(len(a), len(b)) for a, b in cut[:2]] == [(0, 3), (0, 2)] and [(len(a), len(b)) for a, b in cut[3:]] == [(1, 4), (0, 4)]
          and len(cut) == 5 and len(cut[2][0]) == 0 and len(cut[2][1]) >= 100 and len(replaced) == 1
          and replaced[0][1][0].rstrip(",\n") == replaced[0][0][0].rstrip(".\n").rstrip(), str([(len(a), len(b)) for a, b in cut]))
    ftk_src = "".join(ftk_f)
    i = ftk_src.index("    module.fast_topk(score, row_starts, indices, lengths)\n")
    check("调用点在镜像内核后面接了后处理（开关 _TOPK_SORT，默认开），再才是日志和 return",
          ftk_src[i:].startswith("    module.fast_topk(score, row_starts, indices, lengths)\n    if _TOPK_SORT:\n        indices = _hc_sort_rows(score, row_starts, lengths, indices)\n")
          and 'os.environ.get("SGLANG_HC_TOPK_SORT", "1")' in ftk_src, ftk_src[i:i + 260])
    tree = ast.parse(ftk_src)
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    check("后处理内核和入口都在模块级（_hc_topk_fix_kernel、_hc_sort_rows），开关 _TOPK_SORT 是模块级赋值",
          {"_hc_topk_fix_kernel", "_hc_sort_rows", "_hc_topk_log"} <= names
          and any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_TOPK_SORT" for t in n.targets) for n in tree.body))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_hc_sort_rows")
    kcalls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func).startswith("_hc_topk_fix_kernel")]
    # 入口里不能有 .item() / .cpu() / .tolist() 这类同步：解码时它每步 10 次在图里跑
    syncs = [ast.unparse(n.func) for n in ast.walk(fn) for _ in [0] if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") in ("item", "cpu", "tolist", "numpy", "synchronize")]
    check("_hc_sort_rows 只启动一次 _hc_topk_fix_kernel，里面没有 .item() / .cpu() / .tolist() / synchronize（图里要能抓）",
          len(kcalls) == 1 and not syncs and sorted(ast.unparse(n.test) for n in ast.walk(fn) if isinstance(n, ast.If))
          == ["indices.shape[0] == 0", "k & k - 1"], str(syncs))
    check("新增文件算进 N_FILES 以后还是 28 个有原件 + 6 个新增", N_FILES == 34 and N_NEW == 6, f"{N_FILES} / {N_NEW}")
    # 按行分片（qwen4_exp.py）：默认开；五个读分片方案的地方 + 模型 forward 里建方案；MoE 那次 AllReduce 靠 mlp_reduce_scatter 标志跳过
    q4_src = open(os.path.join(FILES, "srt/models/qwen4_exp.py"), encoding="utf-8").read()
    check("按行分片的开关 SGLANG_HC_ROW_SHARD 默认开（1），行数门槛是 SGLANG_HC_ROW_SHARD_MIN_ROWS，四个钩子都接了",
          'os.environ.get("SGLANG_HC_ROW_SHARD", "1")' in q4_src and 'os.environ.get("SGLANG_HC_ROW_SHARD_MIN_ROWS", "2048")' in q4_src
          and q4_src.count("_hc_row_shard_get(forward_batch)") == 5 and "forward_batch.hc_row_shard = shard" in q4_src
          and "with get_forward().scoped(mlp_reduce_scatter=True):" in q4_src
          and "elif not forward_batch.forward_mode.is_idle():\n            hidden_states = attn_tp_all_reduce(hidden_states)" in q4_src)
    # PLE 短卷积的 prefill 内核（qwen4_exp.py）：forward 先试融合内核，返回 None 才走原来的路径；原来的 _short_conv 那一段不碰它
    ple_src = open(os.path.join(FILES, "srt/layers/hc_ple_conv.py"), encoding="utf-8").read()
    i_f = q4_src.index("output = self._fused_short_conv(gated_value, gated_value_normed, forward_batch, batch)")
    i_o = q4_src.index("conv_output = self._short_conv(", i_f)
    check("PLE 短卷积的开关 SGLANG_HC_PLE_CONV 默认开（true），只在 hcu 上；forward 里先试融合内核，返回 None 才走原来的路径",
          'get_bool_env_var("SGLANG_HC_PLE_CONV", "true")' in ple_src and "is_hcu() and get_bool_env_var" in ple_src
          and "if output is None:" in q4_src[i_f:i_o] and i_o - i_f < 140
          and "from sglang.srt.layers.hc_ple_conv import hc_ple_short_conv" in q4_src
          and "    def _fused_short_conv(" in q4_src)
    sc = "    def _short_conv("
    tail = q4_src[q4_src.index(sc):]
    check("融合内核只在 _fused_short_conv 里调一次，原来的 _short_conv 那一段不碰它",
          q4_src.count("hc_ple_short_conv(") == 1 and "hc_ple_short_conv" not in tail[: tail.index("    def _fused_short_conv(")]
          and q4_src.count("_fused_short_conv(") == 2)

    section("A. 干净的镜像：体检 → apply → 幂等 → status → revert")
    site, root = make_tree()
    rc, out = run("preflight", "--static-only", "--sglang-root", root)
    check(f"preflight --static-only 返回 0，{N_FILES - N_NEW} 个 PRISTINE + {N_NEW} 个 NEW_ABSENT",
          rc == 0 and out.count("PRISTINE") == N_FILES - N_NEW and out.count("NEW_ABSENT") == N_NEW, out)
    rc, out = run("apply", "--sglang-root", root)
    check("apply 返回 0", rc == 0, out)
    check(f"安装目录的 {N_FILES} 个文件和 files/ 逐字节相同", matches(root, FILES))
    check(f"{N_FILES - N_NEW} 个备份和 base/ 逐字节相同（新增文件没有备份）",
          sum(1 for r, _, ns in os.walk(os.path.join(STATE, "backup")) for _ in ns) == N_FILES - N_NEW
          and all(filecmp.cmp(os.path.join(STATE, "backup", rel), os.path.join(BASE, rel), shallow=False)
                  for rel in port_mod.kit_files() if rel not in NEW_FILES))
    before = {rel: os.stat(os.path.join(root, rel)).st_mtime_ns for rel in port_mod.kit_files()}
    rc, out = run("apply", "--sglang-root", root)
    check("再 apply 一次：返回 0 且一个文件都没重写", rc == 0 and "没有要写的" in out
          and before == {rel: os.stat(os.path.join(root, rel)).st_mtime_ns for rel in port_mod.kit_files()}, out)
    check("不相干的文件没被碰", open(os.path.join(root, "srt", "managers", "other.py")).read() == "X = 1\n")
    rc, out = run("status", "--sglang-root", root)
    check(f"status 返回 0，{N_FILES}/{N_FILES}", rc == 0 and f"{N_FILES}/{N_FILES}" in out, out)
    rc, out = run("preflight", "--static-only", "--sglang-root", root)
    check(f"打过补丁以后 preflight --static-only 仍然通过（{N_FILES} 个 PATCHED）", rc == 0 and out.count("PATCHED") >= N_FILES, out)
    rc, out = run("revert", "--sglang-root", root)
    check("revert 返回 0，安装目录和 base/ 逐字节相同、新增文件已删除",
          rc == 0 and matches(root, BASE) and not any(os.path.exists(os.path.join(root, n)) for n in NEW_FILES), out)
    check("revert 之后 state/backup/ 清空", not any(ns for _, _, ns in os.walk(os.path.join(STATE, "backup"))))
    rc, out = run("revert", "--sglang-root", root)
    check("没打补丁时 revert 返回 0（无事可做）", rc == 0, out)

    section("B. 打完补丁又被人改过：revert 拒绝，--force 才还原")
    run("apply", "--sglang-root", root)
    victim = os.path.join(root, PATCHED_EXISTING)
    with open(victim, "a", encoding="utf-8") as f:
        f.write("\n# 别人的改动\n")
    edited = open(victim, "rb").read()
    rc, out = run("status", "--sglang-root", root)
    check("status 返回 1 并标出 MODIFIED", rc == 1 and "MODIFIED" in out, out)
    rc, out = run("revert", "--sglang-root", root)
    check("revert 返回 1，被改过的文件原样没动", rc == 1 and open(victim, "rb").read() == edited, out)
    others = [r for r in port_mod.kit_files() if r != PATCHED_EXISTING]
    check(f"revert 是全有或全无：其余 {N_FILES - 1} 个文件也原样没动",
          all(filecmp.cmp(os.path.join(root, r), os.path.join(FILES, r), shallow=False) for r in others))
    rc, out = run("revert", "--force", "--sglang-root", root)
    check("revert --force 返回 0，全部还原成 base/", rc == 0 and matches(root, BASE) and not os.path.exists(os.path.join(STATE, "backup", PATCHED_EXISTING)), out)

    section("C. state/ 丢了也能还原")
    run("apply", "--sglang-root", root)
    shutil.rmtree(os.path.join(STATE, "backup"))
    rc, out = run("revert", "--sglang-root", root)
    check("删掉 state/backup 后 revert 返回 0，内容和 base/ 相同、新增文件已删",
          rc == 0 and matches(root, BASE) and not os.path.exists(os.path.join(root, NEW_FILES[1])), out)

    section("D. 打补丁之前镜像文件就被改过 / 对不上：拒写")
    with open(os.path.join(root, PATCHED_EXISTING), "a", encoding="utf-8") as f:
        f.write("# 先于移植包的改动\n")
    foreign = b"# somebody else's qwen4 detector\n"
    os.makedirs(os.path.dirname(os.path.join(root, NEW_FILES[1])), exist_ok=True)
    with open(os.path.join(root, NEW_FILES[1]), "wb") as f:
        f.write(foreign)
    rc, out = run("preflight", "--static-only", "--sglang-root", root)
    check("preflight 返回 1，报出 MODIFIED 和 FOREIGN_NEW 各 1 个", rc == 1 and out.count("MODIFIED") == 1
          and out.count("FOREIGN_NEW") == 1 and "2 个文件和这个镜像对不上" in out, out)
    rc, out = run("apply", "--sglang-root", root)
    check("apply 返回 1，一个文件都没写（全有或全无）", rc == 1
          and open(os.path.join(root, NEW_FILES[1]), "rb").read() == foreign
          and state_of(root)[SPARSE] == port_mod.PRISTINE, out)
    rc, out = run("apply", "--force", "--sglang-root", root)
    check(f"apply --force 返回 0，{N_FILES} 个都成了补丁版", rc == 0 and matches(root, FILES), out)
    check("--force 盖掉的两份别人的内容都在备份里",
          open(os.path.join(STATE, "backup", NEW_FILES[1]), "rb").read() == foreign
          and open(os.path.join(STATE, "backup", PATCHED_EXISTING), "rb").read() != open(os.path.join(BASE, PATCHED_EXISTING), "rb").read())
    rc, out = run("revert", "--sglang-root", root)
    check("revert 把那两份别人的内容原样放回去", rc == 0
          and open(os.path.join(root, NEW_FILES[1]), "rb").read() == foreign
          and open(os.path.join(root, PATCHED_EXISTING), "rb").read() != open(os.path.join(BASE, PATCHED_EXISTING), "rb").read(), out)

    section("E. 新增文件被改过：任何情况下都不删")
    shutil.copy2(os.path.join(BASE, PATCHED_EXISTING), os.path.join(root, PATCHED_EXISTING))  # 回到 D 之前
    os.unlink(os.path.join(root, NEW_FILES[1]))
    rc, out = run("apply", "--sglang-root", root)
    check("D 里那两份别人的内容拿掉以后，apply 不用 --force 就能过", rc == 0, out)
    with open(os.path.join(root, NEW_FILES[1]), "w") as f:
        f.write("# 改过的新增文件\n")
    rc, out = run("revert", "--force", "--sglang-root", root)
    check("revert --force 返回 1，改过的新增文件还在", rc == 1 and os.path.exists(os.path.join(root, NEW_FILES[1]))
          and state_of(root)[SPARSE] == port_mod.PATCHED, out)

    section("F. 镜像缺文件 / 版本不同 / 参数不对")
    site2, root2 = make_tree()
    os.unlink(os.path.join(root2, PATCHED_EXISTING))
    rc, out = run("preflight", "--static-only", "--sglang-root", root2)
    check("镜像里缺一个原文件：preflight 返回 1 并标出 MISSING", rc == 1 and "MISSING" in out, out)
    with open(os.path.join(root2, "version.py"), "w") as f:
        f.write("__version__ = '0.5.19'\n")
    rc, out = run("preflight", "--static-only", "--sglang-root", root2)
    check("版本变成 0.5.19：报版本不符", rc == 1 and "0.5.19" in out, out)
    bogus = os.path.join(site2, "not_sglang")
    os.makedirs(bogus)
    rc, out = run("status", "--sglang-root", bogus)
    check("--sglang-root 不是 sglang 目录：返回 2", rc == 2 and "环境错误" in out, out)
    rc, out = run("status")
    check("本机没装 sglang：返回 2", rc == 2 and "环境错误" in out, out)

    section("G. 覆盖层（不改安装目录）")
    site2, root2 = make_tree()
    os.unlink(os.path.join(root2, "srt", "managers", "other.py"))  # 一个空目录，看覆盖层里还在不在
    ovl = os.path.join(site2, "ovl")
    rc, out = run("overlay", "--sglang-root", root2, "--overlay-dir", ovl)
    target = os.path.join(ovl, "sglang")
    check("overlay 返回 0 并提示 PYTHONPATH", rc == 0 and f"PYTHONPATH={ovl}" in out, out)
    check(f"覆盖层里 {N_FILES} 个文件是真文件且等于 files/",
          all(not os.path.islink(os.path.join(target, r)) and filecmp.cmp(os.path.join(target, r), os.path.join(FILES, r), shallow=False)
              for r in port_mod.kit_files()))
    check("没被替换的文件和目录都是指向安装目录的符号链接",
          os.path.islink(os.path.join(target, "version.py")) and os.path.islink(os.path.join(target, "__init__.py"))
          )  # srt/managers 以前是这个检查里的「没被替换的目录」，现在里面有被替换的文件，是真目录；其余的项下面单独查
    # 覆盖层里除了「被替换的文件」和「它们的上级目录」，其余每一项都得是指向安装目录的符号链接
    real = set()
    for r in port_mod.kit_files():
        real.add(r)
        d = os.path.dirname(r)
        while d:
            real.add(d)
            d = os.path.dirname(d)
    stray = []
    for d, _, ns in os.walk(target):
        rel_d = os.path.relpath(d, target)
        for n in ns + ([n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n))]):
            rel = n if rel_d == "." else f"{rel_d}/{n}"
            if rel not in real and not os.path.islink(os.path.join(d, n)):
                stray.append(rel)
    check("覆盖层里没有被替换却是真文件 / 真目录的项（srt/managers 这种有被替换文件的目录除外）", not stray, str(stray[:5]))
    check("被替换文件的上级目录是真目录（不然会顺着链接写进安装目录）",
          not os.path.islink(os.path.join(target, "srt", "configs")) and os.path.isdir(os.path.join(target, "srt", "configs"))
          and not os.path.islink(os.path.join(target, "kernels", "ops", "quantization")))
    check("生成覆盖层没有改动安装目录", matches(root2, BASE) and not os.path.exists(os.path.join(root2, NEW_FILES[0])))
    rc, out = run("overlay", "--sglang-root", root2, "--overlay-dir", ovl)
    check("再生成一次覆盖层：返回 0（旧的先清掉）", rc == 0 and matches(root2, BASE), out)

    section("H. 旧的 .pyc 会被清掉")
    site3, root3 = make_tree()
    cache = os.path.join(root3, os.path.dirname(PATCHED_EXISTING), "__pycache__")
    os.makedirs(cache)
    stale = os.path.join(cache, "qwen4_exp.cpython-310.pyc")
    with open(stale, "wb") as f:
        f.write(b"stale")
    keep = os.path.join(cache, "model_config.cpython-310.pyc")
    with open(keep, "wb") as f:
        f.write(b"keep")
    run("apply", "--sglang-root", root3)
    check("apply 后被替换模块的 .pyc 没了，别的 .pyc 还在", not os.path.exists(stale) and os.path.exists(keep))

    for s_ in (site, site2, site3):
        shutil.rmtree(s_, ignore_errors=True)
    shutil.rmtree(STATE, ignore_errors=True)

    failed = [n for n, ok_ in RESULTS if not ok_]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过" + ("" if not failed else "；没过：\n  " + "\n  ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
