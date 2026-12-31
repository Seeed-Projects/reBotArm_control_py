"""Render saved MuJoCo truth states side by side. Requires an OpenGL backend and ffmpeg."""
import argparse
import functools
import shutil
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor

from .model import make_plant
from .recordings import COLORS, LABELS, load_traces, results, vectors

WIDTH, HEIGHT, FPS = 1536, 864, 30
INK, MUTED, PAPER = "#12253d", "#445973", "#f6f8fb"
FONTS = Path("/usr/share/fonts/opentype/noto")
ZH = (FONTS / "NotoSansCJK-Regular.ttc").is_file() and (FONTS / "NotoSansCJK-Bold.ttc").is_file()


def _lang(zh, en):
    return zh if ZH else en


@functools.lru_cache(maxsize=24)
def _font(size, bold):
    if ZH:
        path = FONTS / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
        return ImageFont.truetype(str(path), size, index=2)
    from matplotlib import font_manager
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def _text(draw, xy, text, size=21, color=INK, bold=False, anchor="lm"):
    draw.text(xy, text, fill=color, font=_font(size, bold), anchor=anchor)


def _geom(scene, shape, sizes, pos, rgb, emission=0.):
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(geom, shape, np.asarray(sizes, float), np.asarray(pos, float),
                    np.eye(3).ravel(), np.array((*rgb, 1.), np.float32))
    geom.emission = emission
    geom.specular = 0.
    return geom


def _floor(scene):
    _geom(scene, mj.mjtGeom.mjGEOM_BOX, (10., 10., .001), (0., 0., -.0016), (.87, .89, .92), .25)
    for k in range(-9, 10):
        for i in range(2):
            p, s = [0., 0., -.00022], [1., 1., .0001]
            p[i], s[i] = k * .10, .00115
            _geom(scene, mj.mjtGeom.mjGEOM_BOX, s, p, (.68, .73, .81), .25)


def _trail(scene, xyz, index, color):
    rgb = np.asarray(ImageColor.getrgb(color)) / 255.
    step = max(1, (index + 70) // 70)
    for j in range(0, index, step):
        a, b = xyz[j], xyz[min(index, j + step)]
        if np.linalg.norm(b - a) > .00005:
            capsule = mj.mjtGeom.mjGEOM_CAPSULE
            geom = _geom(scene, capsule, (.002, .002, .002), a, rgb, .36)
            mj.mjv_connector(geom, capsule, .0021, a, b)
    _geom(scene, mj.mjtGeom.mjGEOM_SPHERE, (.006,) * 3, xyz[index], rgb, .36)


def _stage(model, data, renderer, cam, rec, index, color):
    data.qpos[:] = rec["q"][index]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    _floor(renderer.scene)
    _trail(renderer.scene, rec["tcp"], index, color)
    return Image.fromarray(renderer.render())


def _series(trace, case):
    if case == "timed":
        return trace["ideal_mm"]
    if case == "retarget":
        return np.max(np.abs(vectors(trace, "dq", 6)), axis=1)
    return trace["goal_mm"]


def _graph(draw, rec, x, w, index, color, end, maximum):
    x0, x1, y0, y1 = x + 20, x + w - 20, 688, 777
    t, value = rec["time_s"], rec["curve"]
    draw.line((x0, y1, x1, y1), fill="#aebed2", width=2)
    draw.line((x0, y0, x1, y0), fill="#dee5ec", width=1)
    xp = x0 + (x1 - x0) * t[:index+1] / end
    yp = y1 - (y1 - y0) * value[:index+1] / maximum
    if index:
        draw.line(list(zip(xp, yp)), fill=color, width=3)
    draw.ellipse((xp[-1]-5, yp[-1]-5, xp[-1]+5, yp[-1]+5), fill=color)
    _text(draw, (x0, 796), "0 s", 16, MUTED)
    _text(draw, (x1, 796), f"{end:.1f} s", 16, MUTED, anchor="rm")


def _frames(model, profile, case, traces, seconds, speed):
    title, metric, unit = {
        "large": (_lang("大幅 IK 运动", "Large IK move"), _lang("距目标", "Distance to goal"), "mm"),
        "timed": (_lang("同一条 2 s 位姿轨迹", "Shared 2 s pose trajectory"),
                  _lang("相对共同轨迹的误差", "Common path error"), "mm"),
        "retarget": (_lang("连续三次下发目标", "Three successive targets"),
                     _lang("关节最大绝对速度", "Max. joint speed"), "rad/s"),
    }[case]
    labels = {"A": "原控制", "B": "平滑控制", "C": "平滑控制 + 辨识 URDF", "Bv": "平滑控制 + 提前量"} if ZH else LABELS
    panel = WIDTH // len(traces)
    w = panel - 16
    h = 458
    model.vis.global_.offwidth = w
    model.vis.global_.offheight = h
    model.vis.quality.offsamples = 4
    model.vis.headlight.diffuse[:] = .70
    model.vis.headlight.ambient[:] = .46
    model.vis.headlight.specular[:] = .23
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.lookat[:] = (.125, -.06, .30)
    cam.distance = 1.12
    cam.elevation = -31
    cam.azimuth = {"large": 70, "timed": 45, "retarget": 226}[case]
    for tr in traces.values():
        tr.update(q=vectors(tr, "q", 6), tcp=vectors(tr, "tcp_m"), curve=_series(tr, case))
    maximum = max(float(tr["curve"][tr["time_s"] <= seconds].max()) for tr in traces.values())
    maximum = max(maximum * 1.05, .01)
    with mj.Renderer(model, width=w, height=h) as renderer:
        for frame in range(round(seconds * FPS / speed)):
            t = frame * speed / FPS
            screen = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
            draw = ImageDraw.Draw(screen)
            draw.rectangle((0, 0, WIDTH, 75), fill=INK)
            _text(draw, (24, 36), f"B601-{profile.upper().replace('-', '   /   ')}", 29, "white", True)
            _text(draw, (WIDTH // 2, 36), title, 29, "white", True, "mm")
            _text(draw, (WIDTH-28, 36), f"{t:4.2f} s     {speed:g}×", 24, "#bfecdf", True, "rm")
            for k, (group, tr) in enumerate(traces.items()):
                x, color = k * panel + 8, COLORS[group]
                index = int(np.argmin(np.abs(tr["time_s"] - t)))
                draw.rectangle((x, 86, x+w-1, 812), fill="white")
                draw.rectangle((x, 86, x+w-1, 91), fill=color)
                _text(draw, (x+18, 119), f"{group}    {labels[group]}", 24, color, True)
                screen.paste(_stage(model, data, renderer, cam, tr, index, color), (x, 148))
                _text(draw, (x+20, 643), metric, 19, MUTED)
                _text(draw, (x+w-20, 642), f"{tr['curve'][index]:.3f} {unit}", 28, color, True, "rm")
                _graph(draw, tr, x, w, index, color, seconds, maximum)
            _text(draw, (24, 837), _lang("MuJoCo 离线回放   ·   彩线为实际 TCP 轨迹   ·   地面网格 10 cm",
                                           "MuJoCo simulation   /   TCP trail   /   10 cm grid"), 18, MUTED)
            _text(draw, (WIDTH-26, 837), _lang("共用纵轴", "Shared scale") + f"    0 – {maximum:.2f} {unit}",
                  18, MUTED, anchor="rm")
            yield screen


def replay(directory, report, profile):
    """Encode exact samples at playback speed. No interpolation or camera motion."""
    encoder = shutil.which("ffmpeg")
    if not encoder:
        raise RuntimeError("Install ffmpeg with libx264 for video output")
    model = make_plant(report["metadata"]["profiles"][profile]["urdf"], visuals=True)
    video = directory / f"{profile}.mp4"
    partial = directory / f"{profile}.tmp.mp4"
    cmd = [encoder, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-vcodec", "libx264", "-crf", "17",
           "-pix_fmt", "yuv420p", "-threads", "3", "-movflags", "+faststart", str(partial)]
    count = 0
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for case, duration, speed in (("large", 2.4, .5), ("timed", 2.5, .5), ("retarget", 3.6, .75)):
                traces = load_traces(directory, report["runs"], profile, case, ("A", "B", "C", "Bv"))
                if not traces:
                    continue
                print(profile, case, ", ".join(traces), flush=True)
                for image in _frames(model, profile, case, traces, duration, speed):
                    proc.stdin.write(image.tobytes())
                    count += 1
            proc.stdin.close()
            if proc.wait() or not count:
                raise RuntimeError("No frames encoded. Generate the large, timed or retarget traces first.")
        partial.replace(video)
    finally:
        partial.unlink(missing_ok=True)
    print(video, count, "frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/b601"))
    parser.add_argument("--profiles", nargs="+", choices=["rs-mit", "dm-mit", "dm-posvel"])
    args = parser.parse_args()
    report = results(args.out)
    for profile in args.profiles or report["metadata"]["profiles"]:
        replay(args.out, report, profile)


if __name__ == "__main__":
    main()
