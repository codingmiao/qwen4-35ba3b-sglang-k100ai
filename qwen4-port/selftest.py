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
    "srt/layers/hc_ple_conv.py", "srt/layers/hc_sparse_prefill.py",
]
PATCHED_EXISTING = "srt/configs/qwen4_exp.py"
SPARSE = "srt/layers/attention/qsa/sparse_attn.py"

sys.path.insert(0, HERE)
import port as port_mod  # noqa: E402  （只用它的常量 / 文件清单）

N_FILES = len(port_mod.kit_files())
# 镜像原版 tokenizer_manager.py 的 abort_request 开头那一段（第 40 个文件把它去掉了；这个文件一共 3 处改动）
TM_GUARD = (
    "        if (\n"
    "            not abort_all\n"
    "            and get_serving().tokenizer_worker_num == 1\n"
    "            and rid not in self.rid_to_state\n"
    "        ):\n"
    "            return\n"
)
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
    check("files/ 里有新增文件和替换文件各至少一个", N_NEW == 7 and N_FILES > N_NEW)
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
        "hc_sparse_decode_test.py", "topk_tie_test.py", "hc_row_shard_test.py", "hc_ple_conv_test.py",
        "hc_sparse_prefill_test.py", "hc_graph_routing_test.py", "qsa_idx_dec_test.py")))
    check("version.py 里声明的版本和镜像一致", port_mod.SGLANG_VERSION in port_mod.IMAGE)
    # mqa.py = 镜像原文件 + prefill 打分的 Triton 版 + 解码打分的 Triton 版 + 各自的接线，没有删除。
    # （12-10 整理解码那一段时把 prefill 那一段一起删掉了：卡上只测了解码、没测到，同步到网关以后调度进程起不来。）
    import difflib
    mqa_b = open(os.path.join(BASE, "srt/layers/attention/qsa/mqa.py"), encoding="utf-8").read().splitlines()
    mqa_src = open(os.path.join(FILES, "srt/layers/attention/qsa/mqa.py"), encoding="utf-8").read()
    mqa_ops = [op for op in difflib.SequenceMatcher(None, mqa_b, mqa_src.splitlines(), autojunk=False).get_opcodes() if op[0] != "equal"]
    check("mqa.py 相对镜像原文件只增不减，prefill 和解码两段打分内核都在",
          all(op[0] == "insert" for op in mqa_ops)
          and all(n in mqa_src for n in ("def _use_triton_qsa_mqa_prefill(", "def triton_qsa_mqa_prefill(",
                                          "def _triton_qsa_mqa_decode_kernel(", "def _use_triton_qsa_mqa_decode(")),
          str([(op[0], op[1], op[2], op[3], op[4]) for op in mqa_ops]))
    # 第 32 个文件：scheduler.py = 镜像原文件 + 两处（_make_abort_req 的定义；abort_request 里 beam_coordinator 那一行的保护），别的行一个字都不能动
    N_HELPER = 9  # 第一处：纯新增的行数（定义 + 注释 + 两个空行）
    N_GUARD = 8   # 第二处：原来的一行换成 8 行（注释 + getattr 保护 + 一行日志）
    import difflib
    sch_b = open(os.path.join(BASE, "srt/managers/scheduler.py"), encoding="utf-8").read().splitlines()
    sch_src = open(os.path.join(FILES, "srt/managers/scheduler.py"), encoding="utf-8").read()
    sch_f = sch_src.splitlines()
    ops = [op for op in difflib.SequenceMatcher(None, sch_b, sch_f, autojunk=False).get_opcodes() if op[0] != "equal"]
    check("scheduler.py 只比原文件多两处：一段纯新增（9 行）+ 一行换成 8 行，没有删除",
          [op[0] for op in ops] == ["insert", "replace"] and ops[0][1] == ops[0][2] and ops[0][4] - ops[0][3] == N_HELPER
          and ops[1][2] - ops[1][1] == 1 and ops[1][4] - ops[1][3] == N_GUARD,
          str([(op[0], op[1], op[2], op[3], op[4]) for op in ops]))
    i = ops[0][3]
    sch = "\n".join(sch_f[i:i + N_HELPER])
    check("第一段是 _make_abort_req 的定义（rid + finished_reason），定义在两处调用之前",
          sch.lstrip().startswith("def _make_abort_req(request: Req") and "AbortReq(rid=request.rid, finished_reason=finished_reason)" in sch
          and "\n".join(sch_f[:i]).count("_make_abort_req(") == 0 and "\n".join(sch_f[i + N_HELPER:]).count("_make_abort_req(") == 2, sch[:200])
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
    rep = sch_f[ops[1][3]:ops[1][4]]
    check("第二处在 abort_request 里：原来的 self.beam_coordinator.retire_group(req) 那一行换成 getattr 拿、不是 None 才 retire_group",
          sch_b[ops[1][1]] == "            self.beam_coordinator.retire_group(req)"
          and sch_b[ops[1][1] - 1].strip() == "self._release_aborted_request(req.rid)"
          and 'beam_coordinator = getattr(self, "beam_coordinator", None)' in "\n".join(rep)
          and "            if beam_coordinator is not None:" in rep
          and "self.beam_coordinator" not in sch_src and 'logger.info("[qwen4-port] abort of a queued request' in "\n".join(rep), "\n".join(rep))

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

    # qsa/sparse_attn.py：压实共用一个启动函数，V 的排布由传进去的步幅决定；池子开 SGLANG_USE_HND_KVCACHE 时后端走包里的入口
    sa_src = open(os.path.join(FILES, "srt/layers/attention/qsa/sparse_attn.py"), encoding="utf-8").read()
    be_src = open(os.path.join(FILES, "srt/layers/attention/qwen_sparse_attn_backend.py"), encoding="utf-8").read()
    tree = ast.parse(sa_src)
    hosts = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    consts = {t.id: v.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(v := n.value, ast.Constant)
              for t in n.targets if isinstance(t, ast.Name)}

    def launch_args(fn):
        call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) == "_compact_paged_kv")
        return [" ".join(ast.unparse(e) for e in x.elts) if isinstance(x, ast.Tuple) and all(isinstance(e, ast.Call) and getattr(e.func, "attr", "") == "stride" for e in x.elts)
                else ast.unparse(x) for x in call.args]

    exported = [e.value for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets)
                for e in n.value.elts]
    i_h = launch_args(hosts["qwen_sparse_kv_extraction_compact_hcu_fa_triton"])
    i_n = launch_args(hosts["qwen_sparse_kv_compact_hnd_triton"])
    check("镜像默认排布下的压实和原来一样：V 传的是 [页, 头, 维度, 页内位置] 的步幅、块 16、8 个 warp",
          any(x.startswith("v.stride(0) v.stride(1) v.stride(3) v.stride(2)") for x in i_h) and i_h[-4:] == ["16", "8", "k_scale", "v_scale"], " ".join(i_h[-9:]))
    check("V 按 token 连续时的压实传 [页, 头, 页内位置, 维度] 的步幅、只这一种配置（块 128、8 个 warp，所以只编一份），函数在 __all__ 里",
          any(x.startswith("v.stride(0) v.stride(1) v.stride(2) v.stride(3)") for x in i_n)
          and i_n[-3:-2] == ["_HND_COMPACT_NUM_WARPS"] and "_HND_COMPACT_BLOCK_TOPK" in " ".join(i_n)
          and consts.get("_HND_COMPACT_BLOCK_TOPK") == 128 and consts.get("_HND_COMPACT_NUM_WARPS") == 8
          and "qwen_sparse_kv_compact_hnd_triton" in exported, " ".join(i_n[-9:]))
    i_c = be_src.index("    def _compact_qsa_kv(")
    body = be_src[i_c:be_src.index("\n    def ", i_c + 10)]
    check("后端 _compact_qsa_kv：hnd 排布走包里的入口，且排在镜像通用内核的前面（它没有 page_size 参数、服务里从没编过）",
          body.index('if layout == "hnd":') < body.index("qwen_sparse_kv_extraction_compact_triton(")
          and "qwen_sparse_kv_compact_hnd_triton(" in body[body.index('if layout == "hnd":'):body.index("qwen_sparse_kv_extraction_compact_triton(")], "")
    check("文件数：40 个 = 33 个有镜像原文件 + 7 个新增", N_FILES == 40 and N_NEW == 7, f"{N_FILES} / {N_NEW}")
    # 接口适配的三个文件（2026-12-09，真实请求上测出来的）
    # 第 37 个 serving.py：镜像原文件 + 一段注释（纯新增）+ 一处替换（tool_reference 项转成一行文字）
    sv_b = open(os.path.join(BASE, "srt/entrypoints/anthropic/serving.py"), encoding="utf-8").read().splitlines(keepends=True)
    sv_f = open(os.path.join(FILES, "srt/entrypoints/anthropic/serving.py"), encoding="utf-8").read().splitlines(keepends=True)
    sops = [o for o in difflib.SequenceMatcher(None, sv_b, sv_f, autojunk=False).get_opcodes() if o[0] != "equal"]
    sv_src = "".join(sv_f)
    sv_b_src = "".join(sv_b)
    kinds = [o[0] for o in sops]
    check("serving.py 相对原文件只有 4 处改动：两段注释（纯新增）+ tool_reference 那一行换成一行文字 + message_delta 的 usage 带上输入",
          kinds == ["insert", "replace", "insert", "replace"] and all(sops[i][1] == sops[i][2] for i in (0, 2))
          and sops[1][2] - sops[1][1] == 1 and sops[3][2] - sops[3][1] == 1, str([(o[0], o[1], o[2], o[3], o[4]) for o in sops]))
    if kinds == ["insert", "replace", "insert", "replace"]:
        check("serving.py：tool_reference 项转成一行文字",
              "".join(sv_b[sops[1][1]:sops[1][2]]) == '                                {"type": "tool_reference", "name": ref_name}\n'
              and "".join(sv_f[sops[1][3]:sops[1][4]]) == '                                {"type": "text", "text": f"[tool: {ref_name}]"}\n')
        # message_delta 的 usage：原版 include_input=False（只有 output_tokens）；有的 API 网关统计用量只读 message_delta.usage
        check("serving.py：最后一个 message_delta 的 usage 也带 input_tokens / cache_read_input_tokens（原版只带 output_tokens）；message_start 不变",
              "".join(sv_b[sops[3][1]:sops[3][2]]) == "                    include_input=False,\n"
              and "".join(sv_f[sops[3][3]:sops[3][4]]) == "                    include_input=True,\n"
              and "message_delta 里把输入和缓存命中也带上" in "".join(sv_f[sops[2][3]:sops[2][4]])
              and sv_src.count("include_input=False,") == 0
              and sv_src.count("_message_start_event(") == sv_b_src.count("_message_start_event("))
    else:
        check("serving.py：tool_reference 项转成一行文字", False)
        check("serving.py：最后一个 message_delta 的 usage 也带输入", False)
    # 第 38 个 qwen_vl.py：只有纯新增（_neutralize_spurious_mm_tokens 和它在 process_mm_data_async 开头的调用）
    qv_b = open(os.path.join(BASE, "srt/multimodal/processors/qwen_vl.py"), encoding="utf-8").read().splitlines(keepends=True)
    qv_f = open(os.path.join(FILES, "srt/multimodal/processors/qwen_vl.py"), encoding="utf-8").read().splitlines(keepends=True)
    qops = [o for o in difflib.SequenceMatcher(None, qv_b, qv_f, autojunk=False).get_opcodes() if o[0] != "equal"]
    qv_src = "".join(qv_f)
    check("qwen_vl.py 相对原文件只有纯新增（_neutralize_spurious_mm_tokens + process_mm_data_async 开头的调用，只在 qwen4_exp 上接）",
          qops and all(o[0] == "insert" and o[1] == o[2] for o in qops) and "def _neutralize_spurious_mm_tokens(text):" in qv_src
          and 'if self.model_type == "qwen4_exp":\n            input_text = self._neutralize_spurious_mm_tokens(input_text)\n' in qv_src
          and "input_text = self._neutralize_spurious_mm_tokens(input_text)" not in "".join(qv_b),
          str([(o[0], o[1], o[2], o[3], o[4]) for o in qops]))
    qv_tree = ast.parse(qv_src)
    fn = next(n for n in ast.walk(qv_tree) if isinstance(n, ast.FunctionDef) and n.name == "_neutralize_spurious_mm_tokens")
    ns = {}
    import textwrap
    exec(compile(textwrap.dedent(ast.get_source_segment(qv_src, fn)), "<neutralize>", "exec"), ns)
    neu = getattr(ns["_neutralize_spurious_mm_tokens"], "__func__", ns["_neutralize_spurious_mm_tokens"])
    check("_neutralize_spurious_mm_tokens：正文里字面量的 image_pad / video_pad 里插一个零宽空格，模板自己的 <|vision_start|>…<|vision_end|> 占位不动，别的文本原样返回",
          neu("a <|image_pad|> b <|video_pad|>") == "a <|image\u200b_pad|> b <|video\u200b_pad|>"
          and neu("<|vision_start|><|image_pad|><|vision_end|>") == "<|vision_start|><|image_pad|><|vision_end|>"
          and neu("<|vision_start|><|video_pad|><|video_pad|><|vision_end|>") == "<|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
          and neu("x <|vision_start|><|image_pad|><|vision_end|> y <|image_pad|>") == "x <|vision_start|><|image_pad|><|vision_end|> y <|image\u200b_pad|>"
          and neu("普通文本") == "普通文本" and neu("") == "" and neu(None) is None,
          repr(neu("x <|vision_start|><|image_pad|><|vision_end|> y <|image_pad|>")))
    # 第 39 个 protocol.py：thinking.display 收任意字符串；交叉字段不合规改成丢字段，不再报错；effort / task_budget 不认识的丢掉
    pr_b = open(os.path.join(BASE, "srt/entrypoints/anthropic/protocol.py"), encoding="utf-8").read()
    pr_f = open(os.path.join(FILES, "srt/entrypoints/anthropic/protocol.py"), encoding="utf-8").read()
    pr_tree = ast.parse(pr_f)
    cls = {n.name: n for n in pr_tree.body if isinstance(n, ast.ClassDef)}
    def ann(cls_name, field):
        c = cls[cls_name]
        return next(ast.unparse(n.annotation) for n in c.body if isinstance(n, ast.AnnAssign) and n.target.id == field)
    def fn_src(cls_name, fn_name):
        return ast.get_source_segment(pr_f, next(n for n in cls[cls_name].body if isinstance(n, ast.FunctionDef) and n.name == fn_name))
    shape = fn_src("AnthropicThinkingParam", "_validate_thinking_shape")
    check("protocol.py：thinking.display 是 Optional[str]（原文件只收 summarized / omitted），type 还是那三个值",
          ann("AnthropicThinkingParam", "display") == "Optional[str]" and ann("AnthropicThinkingParam", "type") == 'Literal[\'enabled\', \'disabled\', \'adaptive\']'
          and 'Literal["summarized", "omitted"]' in pr_b)
    check("protocol.py：thinking 的交叉字段规矩不再 raise，改成丢字段（disabled 两个都丢、adaptive 丢 budget_tokens、enabled 的小于 1024 丢）",
          "raise" not in shape and "self.budget_tokens = None" in shape and "self.display = None" in shape
          and shape.count("self.budget_tokens = None") == 3 and "logger.warning" in shape)
    check("protocol.py：output_config.effort 是 Optional[str]（不认识的档丢掉），task_budget 在 pydantic 校验之前先查、不合规的丢掉",
          ann("AnthropicOutputConfig", "effort") == "Optional[str]"
          and "return None" in fn_src("AnthropicOutputConfig", "_known_effort") and '"xhigh"' in fn_src("AnthropicOutputConfig", "_known_effort")
          and 'mode=\'before\'' in " ".join(ast.unparse(d) for d in next(n for n in cls["AnthropicOutputConfig"].body if isinstance(n, ast.FunctionDef) and n.name == "_valid_task_budget").decorator_list)
          and "return None" in fn_src("AnthropicOutputConfig", "_valid_task_budget")
          and 'import logging' in pr_f and 'logger = logging.getLogger(__name__)' in pr_f)
    for rel in ("srt/entrypoints/anthropic/serving.py", "srt/multimodal/processors/qwen_vl.py", "srt/entrypoints/anthropic/protocol.py"):
        compile(open(os.path.join(FILES, rel), encoding="utf-8").read(), rel, "exec")
    check("三个接口文件都能编译", True, "")
    # 第 40 个 tokenizer_manager.py：abort_request 里"状态没了就不发取消"的那一段去掉（流式请求被客户端断开以后照常取消）
    tm_b = open(os.path.join(BASE, "srt/managers/tokenizer_manager.py"), encoding="utf-8").read()
    tm_f = open(os.path.join(FILES, "srt/managers/tokenizer_manager.py"), encoding="utf-8").read()
    tmops = [o for o in difflib.SequenceMatcher(None, tm_b.splitlines(keepends=True), tm_f.splitlines(keepends=True), autojunk=False).get_opcodes() if o[0] != "equal"]
    def _tm_piece(src, o, side):
        # side='b' 取被换掉的原文件那几行，'f' 取换上的几行（insert 只有 f 那一侧）
        return "".join(src.splitlines(keepends=True)[o[1 if side == "b" and o[0] != "insert" else 3]:o[2 if side == "b" and o[0] != "insert" else 4]])
    check("tokenizer_manager.py 相对原文件只有 3 处改动（按顺序）：generate_request 的异常处理里加了立刻取消、abort_request 开头那段 if 换成注释、"
          "\'state was deleted\' 每个 rid 只记一行",
          len(tmops) == 3 and [o[0] for o in tmops] == ["insert", "replace", "replace"]
          and _tm_piece(tm_f, tmops[0], "f").lstrip().startswith("# [qwen4-port]")
          and "self.abort_request(rid)" in _tm_piece(tm_f, tmops[0], "f") and "not isinstance(sys.exc_info()[1], Exception)" in _tm_piece(tm_f, tmops[0], "f")
          and _tm_piece(tm_b, tmops[1], "b") == TM_GUARD and _tm_piece(tm_f, tmops[1], "f").lstrip().startswith("# [qwen4-port]")
          and _tm_piece(tm_b, tmops[2], "b").lstrip().startswith("logger.error(") and _tm_piece(tm_f, tmops[2], "f").lstrip().startswith("# [qwen4-port]")
          and "_state_gone_logged" in _tm_piece(tm_f, tmops[2], "f") and "rid not in self.rid_to_state" not in tm_f,
          str([(o[0], o[1], o[2], o[3], o[4]) for o in tmops]))
    # 断开时立刻取消的那一段：在 _discard_pending_req_states 之后、raise 之前；只管 GenerateReqInput、只管不是 Exception 的异常
    tm_fn0 = next(n for n in ast.walk(ast.parse(tm_f)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "generate_request")
    tm_try = [n for n in tm_fn0.body if isinstance(n, ast.Try)][-1]
    tm_h = [ast.unparse(x) for x in tm_try.handlers[0].body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
    check("立刻取消的那一段：丢状态 → 发取消 → 重新抛出；普通 Exception 不发",
          tm_h[0] == "self._discard_pending_req_states(obj)" and tm_h[-1] == "raise" and len(tm_h) == 3
          and tm_h[1] == 'if isinstance(obj, GenerateReqInput) and (not isinstance(sys.exc_info()[1], Exception)):\n'
              '    for rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:\n        if rid:\n            self.abort_request(rid)',
          chr(10).join(tm_h)[:400])
    tm_fn = next(n for n in ast.walk(ast.parse(tm_f)) if isinstance(n, ast.FunctionDef) and n.name == "abort_request")
    tm_body = [ast.unparse(n) for n in tm_fn.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    check("abort_request 其余的部分没动：空 rid 的保护还在，之后就是 AbortReq + 发给调度进程",
          tm_body[0].startswith('if not abort_all and (not rid):') and "Ignore abort_request with empty rid" in tm_body[0]
          and any("AbortReq(rid=rid, abort_all=abort_all)" in x for x in tm_body)
          and any("_dispatch_to_scheduler" in x for x in tm_body) and not any("return" in x.split(chr(10))[0] and "rid_to_state" in x for x in tm_body),
          chr(10).join(tm_body)[:500])
    compile(tm_f, "srt/managers/tokenizer_manager.py", "exec")
    check("tokenizer_manager.py 能编译", True, "")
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
    # 稀疏注意力的 prefill 内核（hc_sparse_prefill.py + qwen_sparse_attn_backend.py）：默认开、只在 hcu 上；阈值；两条 prefill 路径都先试它
    sp_src = open(os.path.join(FILES, "srt/layers/hc_sparse_prefill.py"), encoding="utf-8").read()
    bk_src = open(os.path.join(FILES, "srt/layers/attention/qwen_sparse_attn_backend.py"), encoding="utf-8").read()
    check("稀疏注意力 prefill 内核的开关 SGLANG_HC_SPARSE_PREFILL 默认开（true）、排查模式 SGLANG_HC_SPARSE_PREFILL_CHECK 默认关，只在 hcu 上；阈值是 MIN_ROWS 1024 / MIN_SEQ 32768",
          'is_hcu() and get_bool_env_var("SGLANG_HC_SPARSE_PREFILL", "true")' in sp_src
          and 'is_hcu() and get_bool_env_var("SGLANG_HC_SPARSE_PREFILL_CHECK", "false")' in sp_src
          and "MIN_ROWS = 1024" in sp_src and "MIN_SEQ = 32768" in sp_src
          and "if rows < MIN_ROWS and not (rows >= MIN_ROWS // 2 and longest >= MIN_SEQ):" in sp_src
          and "if not HC_SPARSE_PREFILL_ENABLED:" in sp_src and "or nreq < 1 or nreq > 64" in sp_src)
    i_np = bk_src.index("if not any(prefix_lens):")
    i_v = bk_src.index("            else:\n                # 移植包：行数够多时走 hc_sparse_prefill.py，返回 None 再用厂商内核")
    check("后端 forward_extend 的两条路（没有前缀的 Triton 内核、有前缀的厂商内核）都先试 hc_sparse_prefill，返回 None 才走原来的；解码 / target-verify 的路径不碰它",
          "from sglang.srt.layers.hc_sparse_prefill import (" in bk_src and "    def _hc_sparse_prefill_or(" in bk_src
          and bk_src.count("self._hc_sparse_prefill_or(") == 2
          and "self._hc_sparse_prefill_or(" in bk_src[i_np:] and "self._hc_sparse_prefill_or(" in bk_src[i_v:i_v + 900]
          and "sparse_gqa_fwd_interface_triton(" in bk_src[bk_src.index("    def _hc_sparse_prefill_or("):]
          and "if HC_SPARSE_PREFILL_CHECK and output is not None:" in bk_src
          and "        if output is None:\n            output = run_original()" in bk_src
          and bk_src.index("    def forward_extend(") > bk_src.index("    def _hc_sparse_prefill_or(")
          and bk_src.count("hc_sparse_prefill(") == 1)
    check("稀疏注意力 prefill 内核只有一份编译：nreq 不参与 Triton 的特征、块数向上取到 16 的整数倍、不是 16 字节对齐的下标表 / cu_seqlens 返回 None",
          '@triton.jit(do_not_specialize=["nreq"])\ndef _tile_prep(' in sp_src
          and "nblk = (longest + 63) // 64 * 16" in sp_src
          and "or indices.data_ptr() % 16 or cu_seqlens_q.data_ptr() % 16 or cu_seqlens_k.data_ptr() % 16" in sp_src)
    i_init = bk_src.index("    def __init__(self, runner=None) -> None:")
    check("后端初始化的最后调 hc_sparse_prefill_warmup()：两个内核在引擎启动时编好，服务开始后不再现编",
          "    hc_sparse_prefill_warmup,\n" in bk_src and "    hc_sparse_prefill_warmup()\n" in bk_src[i_init:bk_src.index("    def _kv_descales(")]
          and "def hc_sparse_prefill_warmup():" in sp_src and "_tile_prep.warmup(" in sp_src and "_tile_attn.warmup(" in sp_src
          and "_WARMED" in sp_src)

    # 解码的稀疏注意力直接按页表取数（hc_sparse_decode.py 的 hc_sparse_decode_paged）：开关默认开；后端在压实之前调，
    # 只认按 token 连续存的池子（hnd）、不是 fp8；返回 None 才走「压实 + hc_sparse_decode」
    sd_src = open(os.path.join(FILES, "srt/layers/hc_sparse_decode.py"), encoding="utf-8").read()
    i_fp = bk_src.index("    def _forward_paged_attention(")
    i_pc = bk_src.index("hc_sparse_decode_paged(", i_fp)
    i_cc = bk_src.index("        self._compact_qsa_kv(", i_fp)
    check("解码的稀疏注意力直接取数：开关 SGLANG_HC_SPARSE_DECODE_FUSED 默认开（true）；后端 _forward_paged_attention 在压实之前调 hc_sparse_decode_paged，"
          "条件是 HIP + 池子按 token 连续存 + 不是 fp8，返回 None 才走「压实 + hc_sparse_decode」",
          'FUSED_ENABLED = get_bool_env_var("SGLANG_HC_SPARSE_DECODE_FUSED", "true")' in sd_src
          and "def _dec_partial_paged(" in sd_src and "def hc_sparse_decode_paged(" in sd_src
          and "        if not FUSED_ENABLED:\n            return None\n" in sd_src
          and "import hc_sparse_decode, hc_sparse_decode_paged\n" in bk_src and bk_src.count("hc_sparse_decode_paged(") == 1
          and i_pc < i_cc and 'if is_hip() and layout == "hnd" and not is_fp8_kv_dtype(k_buffer.dtype):' in bk_src[i_fp:i_pc]
          and "if hc_output is not None:\n                return hc_output.reshape(q.shape[0], -1)" in bk_src[i_pc:i_cc]
          and "self.req_to_token_pool.req_to_token,\n" in bk_src[i_pc:i_cc] and "metadata.row_req_pool_indices\n" in bk_src[i_pc:i_cc])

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

    section("I. 导入探针（[3/5]）：用标准库模块和临时假包试，不需要 DCU")
    env_ = dict(os.environ)
    env_.pop("PYTHONPATH", None)
    fake = tempfile.mkdtemp(prefix="qwen4port-selftest-probe-")
    with open(os.path.join(fake, "m1.py"), "w") as f:
        f.write("X = 1\n")
    with open(os.path.join(fake, "m2.py"), "w") as f:
        f.write("import sys\nif 'm1' in sys.modules:\n    raise RuntimeError('together')\nY = 2\n")
    with open(os.path.join(fake, "m4.py"), "w") as f:
        f.write("import os, sys\nif 'm1' in sys.modules:\n    os._exit(3)\nZ = 4\n")
    sys.path.insert(0, fake)
    ok_ = [("json", ["dumps", "loads"]), ("collections", ["OrderedDict"])]
    r = port_mod.probe_modules(env_, fake, ok_)
    check("全部能导入、属性都在：没有问题项", r == [], r)
    r = port_mod.probe_modules(env_, fake, ok_ + [("os", ["nope"]), ("sys", ["maxsize"])])
    check("缺一个属性：只报这一个，后面的模块接着查（单独起进程也导不进）",
          [x[:2] for x in r] == [("os", "alone")] and "nope" in r[0][2], r)
    r = port_mod.probe_modules(env_, fake, [("m1", ["X"]), ("m2", ["Y"])])
    check("合在一起才失败的模块：单独起进程能导入 → 标成一起导入时才失败，并带上它那一段输出",
          [x[:2] for x in r] == [("m2", "together")] and "together" in r[0][2], r)
    r = port_mod.probe_modules(env_, fake, [("m4", ["Z"]), ("m2", ["Y"]), ("m1", ["X"])])
    check("换一个顺序三个都能导入", r == [], r)
    r = port_mod.probe_modules(env_, fake, [("m1", ["X"]), ("m4", ["Z"])])
    check("合在一个进程里导入时进程直接退出、每个模块单独都能导入 → 标成异常退出",
          [x[:2] for x in r] == [("全部模块", "crashed")], r)
    sys.path.remove(fake)
    shutil.rmtree(fake, ignore_errors=True)

    for s_ in (site, site2, site3):
        shutil.rmtree(s_, ignore_errors=True)
    shutil.rmtree(STATE, ignore_errors=True)

    failed = [n for n, ok_ in RESULTS if not ok_]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过" + ("" if not failed else "；没过：\n  " + "\n  ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
