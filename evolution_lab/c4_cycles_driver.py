"""Runs INSIDE Blender: render one Quackles poster plate with a fixed Cycles config.

blender --background --python c4_cycles_driver.py -- QUACKLES_ROOT OUT_PNG SAMPLES DENOISER SEED [RES_W RES_H]
DENOISER: none | oidn.  Wraps blender/build_poster.py, overriding configure_cycles only.
"""
import importlib.util
import sys
import time

root, out_png, samples, denoiser, seed = sys.argv[sys.argv.index("--") + 1:][:5]
rest = sys.argv[sys.argv.index("--") + 6:]
res = (int(rest[0]), int(rest[1])) if len(rest) >= 2 else (430, 932)
samples, seed = int(samples), int(seed)

spec = importlib.util.spec_from_file_location("build_poster", f"{root}/blender/build_poster.py")
bp = importlib.util.module_from_spec(spec)
sys.argv = ["build_poster.py", "--"]  # build_poster.parse_args reads argv after '--'
spec.loader.exec_module(bp)

_orig = bp.configure_cycles


def configure(scene, _samples, _res):
    _orig(scene, samples, res)
    c = scene.cycles
    c.use_adaptive_sampling = False  # fixed sample count so arms are comparable
    c.seed = seed
    c.use_animated_seed = False
    c.use_denoising = denoiser == "oidn"
    if c.use_denoising:
        c.denoiser = "OPENIMAGEDENOISE"
    scene.render.threads_mode = "AUTO"
    print("C4_CYCLES_DEVICE", c.device, "samples", c.samples)  # probe: proves CPU pinning (build_poster.py:852 sets CPU)


bp.configure_cycles = configure
t0 = time.time()
bp.OUT = type(bp.OUT)(out_png).parent
bp.PUBLIC = bp.OUT / "public_unused"
sys.argv = ["build_poster.py", "--", "--plate", "white", "--samples", str(samples), "--res", str(res[0]), str(res[1]),
            "--save-blend"]
_t = {}
bp.bpy.app.handlers.render_init.append(lambda *_: _t.__setitem__("t0", time.time()))
bp.bpy.app.handlers.render_complete.append(lambda *_: print("C4_RENDER_SECONDS", round(time.time() - _t["t0"], 3)))
bp.main()
import shutil  # noqa: E402

shutil.move(str(bp.OUT / "frame-white.png"), out_png)
print("C4_DONE", out_png, round(time.time() - t0, 1))
