"""Build a self-contained local index to the benchmark, plots and optional MP4 files."""
import argparse
from html import escape
import json
from pathlib import Path

from .recordings import profile_of, results, trace_path

CASES = {"startup": "启动", "small": "小幅 IK", "large": "大幅 IK", "xyz": "自由姿态平移",
         "line": "定姿直线", "pose_line": "变姿直线", "retarget": "连续目标", "roundtrip": "往返",
         "reverse": "换向", "limit": "接近限位", "singular": "接近奇异", "fine": "低速微动",
         "timed": "同时间轨迹及保持", "gravity": "重力保持", "crossing": "摩擦过零",
         "payload": "150 g 负载", "delay": "延迟与噪声"}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#152b45;font:16px/1.65 system-ui,sans-serif}
main{max-width:1230px;margin:auto;padding:2%}header,section{padding:22px 28px;border-radius:10px;margin:18px 0;background:white}
header{background:#132943;color:white}h1,h2,h3{line-height:1.3;margin:.5em 0}h1{font-size:clamp(23px,3.2vw,35px)}
h2{font-size:23px}p{max-width:84ch;margin:.6em 0}header p{color:#d6e6f6}header a{color:#94eee0}
a{color:#14569c;text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:8px 20px}
small{color:#526982}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
div.scroll{overflow:auto;margin:16px 0}td,th{text-align:right;padding:9px 12px;white-space:nowrap;border-bottom:1px solid #e3eaf3}
th{background:#eaf1f9;color:#294c79}td:first-child,th:first-child{text-align:left}
tr:hover td{background:#f1f7ff}tr.warn td{background:#fff2e9;color:#943e00}
video,img{max-width:100%;display:block;margin:12px auto}video{width:100%;background:#132943}
details{border-top:1px solid #e0e9f0;padding:10px 0}summary{cursor:pointer;font-weight:bold;color:#1d5894}
label{display:inline-block;margin-right:18px}select{padding:6px 12px;margin:3px;border-radius:5px;border:1px solid #8fa9c5}
aside{border-left:4px solid #008375;padding:6px 12px;background:#f0faf8;margin:12px 0}
@media(max-width:700px){header,section{padding:16px 12px;margin:10px 0}td,th{padding:6px}}
"""


def _fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.4g}"
    return escape(str(x))


def _table(headings, rows, *, attrs=""):
    header = "".join(f"<th>{escape(k)}</th>" for k in headings)
    body = "".join("<tr " + tag + ">" + "".join(f"<td>{v}</td>" for v in items) + "</tr>"
                   for tag, items in rows)
    return f'<div class="scroll"><table {attrs}><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _summary(report):
    rows = report["runs"]
    entries = []
    for profile in report["metadata"]["profiles"]:
        sample = [r for r in rows if profile_of(r) == profile]
        for group in dict.fromkeys(r["group"] for r in sample):
            chunk = [r for r in sample if r["group"] == group]

            def accepted(part):
                attempts = sum(r["requests"] for r in part)
                return f'{sum(r["accepted"] for r in part)}/{attempts}' if attempts else "—"

            stable = sum(bool(r.get("window_settled")) for r in chunk)
            numbers = [sum(r.get(field, 0) for r in chunk) for field in
                       ("limit_ticks", "command_limit_ticks", "decoded_limit_ticks", "collision_ticks", "saturation_ticks")]
            warning = stable < len(chunk) or any(numbers) or any(r["fault"] for r in chunk)
            entries.append(('class="warn"' if warning else "",
                            [escape(profile.upper()), escape(group), accepted([r for r in chunk if r["is_ik"]]),
                             accepted(chunk), f"{stable}/{len(chunk)}", *map(str, numbers)]))
    return _table(["模式", "方案", "含 IK 请求", "全部规划", "稳定满 1 s", "实位越限", "命令越限",
                   "解码越限", "碰撞帧", "饱和帧"], entries)


def _holdout(root):
    source = root / "validation.json"
    if not source.is_file():
        return ""
    items = []
    for arm, val in json.loads(source.read_text()).items():
        items.append(("", [arm.upper(), val["samples"], *[_fmt(val[k]["rmse_nm"]) for k in
                                                            ("nominal", "urdf", "two_stage")],
                           _fmt(val["max_regressor_error_nm"]), escape(val["quality"])]))
    return ('<section><h2>Hopcan 留出记录的力矩复算</h2><p>以下为历史数据的逐帧误差，单位 N·m。'
            '记录来自外部辨识工程，不能证明同一参数适合另一台机器。</p>' +
            _table(["机型", "帧", "标称 RMSE", "URDF RMSE", "两阶段 RMSE", "与回归式最大差", "激励评价"], items)
            + '<a href="validation.json">查看六轴误差和记录校验值</a></section>')


def _clock(root):
    path = root / "timing.json"
    if not path.is_file():
        return ""
    rows = []
    for p, clocks in json.loads(path.read_text()).items():
        row = [p.upper(), clocks["packets"], clocks["effective_rate_hz"]]
        row.extend(clocks["period"][k] for k in ("mean_ms", "std_ms", "p99_ms", "max_ms"))
        row.extend([clocks["callback"]["p99_ms"], clocks["over_1_5_periods"]])
        rows.append(("", list(map(_fmt, row))))
    return ('<section><h2>本机线程调度</h2><p>控制线程与重规划并发，使用本机单调时钟与内存传输。'
            '周期及回调耗时单位均为 ms。未计入真实总线、固件和电机回复时间。</p>' +
            _table(["模式", "包数", "有效 Hz", "周期均值", "标准差", "周期 P99", "最长周期", "回调 P99", ">1.5 周期"], rows)
            + '<a href="timing.json">查看时钟记录</a></section>')


def _filter(name, label, values):
    choices = '<option value="">全部</option>'
    choices += "".join(f'<option value="{escape(k)}">{escape(v)}</option>' for k, v in values.items())
    return f'<label>{label} <select id="{name}">{choices}</select></label>'


def _records(root, rows):
    controls = _filter("profile", "模式", {profile_of(r): profile_of(r).upper() for r in rows})
    controls += _filter("case", "场景", {r["case"]: CASES[r["case"]] for r in rows})
    controls += _filter("group", "方案", {r["group"]: r["group"] for r in rows})
    entries = []
    for row in rows:
        profile, case, group = profile_of(row), row["case"], row["group"]
        trace = trace_path(root, row)
        link = f'<a href="{escape(trace.name)}">下载 CSV.gz</a>' if trace.is_file() and row.get("samples") else "—"
        columns = ["final_mm", "final_deg", "common_rms_mm", "tracking_rms_mm", "peak_speed", "peak_acceleration",
                   "peak_jerk", "overshoot_mm", "settle_s", "jitter_pp_mm", "jitter_rms_mm", "line_max_mm"]
        flag = row.get("fault") or ("稳定" if row.get("window_settled") else "未稳定满 1 s")
        warn = (row.get("fault") or not row.get("window_settled") or any(row.get(k) for k in
                ("limit_ticks", "command_limit_ticks", "decoded_limit_ticks", "collision_ticks", "saturation_ticks")))
        attrs = f'data-profile="{escape(profile)}" data-case="{escape(case)}" data-group="{escape(group)}"'
        entries.append((attrs + (' class="warn"' if warn else ""),
                        [escape(profile.upper()), CASES[case], escape(group), link, escape(flag),
                         *[_fmt(row.get(k)) for k in columns]]))
    table = _table(["模式", "场景", "方案", "逐帧数据", "末窗", "终点 mm", "终角 °", "共同 RMS mm",
                    "跟踪 RMS mm", "峰速 rad/s", "峰加速度 rad/s²", "峰 jerk rad/s³", "超调 mm", "稳定 s",
                    "抖动峰峰 mm", "抖动 RMS mm", "直线偏差 mm"], entries, attrs='id="runs"')
    return controls + table + """
<script>
const selectors = Array.from(document.querySelectorAll('select'));
function filterRows(){
  for (const row of document.querySelectorAll('#runs tbody tr')){
    row.hidden = selectors.some(s => s.value && row.dataset[s.id] !== s.value);
  }
}
selectors.forEach(s => s.addEventListener('change', filterRows));
filterRows();
</script>"""


def _profile(root, name, metadata):
    parts = [f'<section id="{escape(name)}"><h2>{escape(name.upper())}</h2>']
    info = metadata["profiles"][name]
    plant = "辨识模型加质量、惯量和摩擦扰动" if info["plant"] == "perturbed_fit" else "官方标称模型及合成摩擦"
    parts.append(f'<p>TCP 为 {escape(info["tcp"])}，被控对象采用{plant}。</p>')
    path = root / f"{name}.mp4"
    if path.is_file():
        parts.append(f'<video controls preload="metadata" src="{path.name}"></video>')
        parts.append(f'<p><a href="{path.name}">打开 MP4</a>　彩线是实际末端轨迹，时间为仿真时钟，右上角标有回放速度。</p>')
    for filename, title in (("tcp", "末端 XYZ、共同参考误差、静止抖动"),
                            ("timed_joints", "同时间轨迹的六轴位置、速度、加速度与 jerk"),
                            ("torque", "六轴驱动力矩、前馈力矩和跟踪误差"),
                            ("large_joints", "大幅 IK 运动的六轴曲线"),
                            ("line", "直线偏差和运动中换目标")):
        plot = f"plots/{name}_{filename}.png"
        if (root / plot).is_file():
            parts.append(f'<details><summary>{title}</summary><a href="{plot}">'
                         f'<img loading="lazy" src="{plot}" alt="{title}"></a></details>')
    checks = metadata["safety"][name]
    ok = sum(bool(val["passed"]) for val in checks.values())
    lines = [("", [escape(key), "通过" if val["passed"] else "失败", _fmt(val["reason"])])
             for key, val in checks.items()]
    parts.append(f'<details><summary>拒绝目标与故障注入　{ok}/{len(checks)}</summary>' +
                 _table(["检查", "结果", "控制器记录"], lines) + "</details></section>")
    return "".join(parts)


def write_index(root, report):
    root = Path(root)
    metadata, rows = report["metadata"], report["runs"]
    sections = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>B601 运动验证</title><style>' + STYLE + '</style><main>',
                '<header><small style="color:#96eadb">reBotArm control_py　 /　OFFLINE</small>'
                '<h1>B601 运动与动力学验证</h1>'
                f'<p>共 {len(rows)} 组运动记录。Pinocchio {escape(metadata["pinocchio"])} · '
                f'MuJoCo {escape(metadata["mujoco"])} · Python {escape(metadata["python"])}。'
                '仅供离线评估，尚未在本机机械臂上验证。</p><nav>']
    for name in metadata["profiles"]:
        sections.append(f'<a href="#{escape(name)}">{escape(name.upper())}</a>')
    sections.append('<a href="#data">逐帧记录</a><a href="metrics.csv">指标 CSV</a>'
                    '<a href="results.json">完整 JSON</a>')
    for file, link in (("nominal/index.html", "标称模型复测"), ("quant500/index.html", "量化 500 Hz"),
                       ("quant250/index.html", "量化 250 Hz"), ("policy.json", "PPO 与 DLS"),
                       ("acceptance.json", "同轨迹验收示例"),
                       ("takeover.csv", "零偏接管对照"), ("tuning.json", "保持参数对照"),
                       ("stress.json", "工作空间抽样"), ("oldtimed.log", "旧版轨迹核对")):
        if (root / file).is_file():
            sections.append(f'<a href="{file}">{link}</a>')
    sections.append('</nav></header><section><h2>共同时间基准</h2>'
                    '<p>A 为原阶跃或离散轨迹回放，B 为启用平滑轨迹的标称 SDK，C 在 B 上使用辨识 URDF，'
                    'C2 另加载两阶段 NPZ。B+、C+ 显式提供 150 g 负载。DM 的 POS_VEL 无外部力矩通道。</p>'
                    '<aside>比较跟踪性能请看相同 2 秒位姿轨迹。大幅 IK 的原指令为瞬时阶跃，'
                    '新控制按速度、加速度与 jerk 边界规划，两者到位时间不同。</aside>')
    leads = sorted({round(r["posvel_lead_s"] * 1000., 3) for r in rows if r.get("posvel_lead_s")})
    if leads:
        values = "、".join(f"{v:g}" for v in leads)
        sections.append(f"<p>Bv 对 POS_VEL 的轨迹中段设定 {values} ms 提前量。"
                        "该选项默认关闭，只用来测试已知响应滞后。真实驱动的响应尚未测量。</p>")
    if any(r["options"].get("position_step") for r in rows):
        sections.append("<p>此批次包含反馈和 MIT 目标量化，具体步距见 JSON。驱动模型为数值假设。</p>")
    if (root / "plots/overview.png").is_file():
        sections.append('<a href="plots/overview.png"><img src="plots/overview.png" alt="同时间条件下的误差与峰值 jerk"></a>')
    sections.append(_summary(report))
    sections.append('<small>规划按请求计数，含 IK 的请求只有通过路径检查才算成功。末窗按运动组计数。'
                    '橙色行表示有顶限、碰撞、故障、饱和或末窗未稳定，详情见 JSON。越限为采样帧数。</small></section>')
    sections.extend(_profile(root, name, metadata) for name in metadata["profiles"])
    sections.extend((_clock(root), _holdout(root)))
    sections.append('<section id="data"><h2>逐帧数据与指标</h2><p>表格可水平滚动。共同 RMS 使用相同的时变目标，'
                    '跟踪 RMS 对照各自控制参考。抖动按最后一秒的均值计算，未稳定的行不可当作静止性能。'
                    '没有相应运动定义的指标留空。</p>')
    sections.append(_records(root, rows))
    sections.append('</section></main></html>')
    (root / "index.html").write_text("\n".join(sections), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601"))
    parser.add_argument("--index-only", action="store_true", help="Keep already generated plots")
    args = parser.parse_args()
    data = results(args.out)
    if not args.index_only:
        from .plots import generate
        generate(args.out, data)
    write_index(args.out, data)
    print(args.out / "index.html")


if __name__ == "__main__":
    main()
