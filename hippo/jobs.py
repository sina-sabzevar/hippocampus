"""Run a named set of experiments one after another. Finished runs are skipped, interrupted runs resume.

Usage:
  python -m hippo.jobs gapmap    --data data.npz --out runs      # how big is each kind of shift
  python -m hippo.jobs shrink    --data data.npz --out runs      # simulated shrinkage and its controls
  python -m hippo.jobs generator --data data.npz --out runs      # two-stage generator, HarP never seen
  python -m hippo.jobs baselines --data data.npz --out runs      # BrainAug-style deformation; generator without protocol
Add --quick for a few-minute check of the whole chain with tiny settings (results are meaningless)."""
import argparse, os, subprocess, sys

TR = dict(harp="ds=='HarP' and sp=='train'", dryad="ds=='Dryad' and sp=='train'", cc359="ds=='CC359' and sp=='train'",
          cc359sie3="ds=='CC359' and sp=='train' and g=='siemens_3'", harpcn="ds=='HarP' and sp=='train' and g=='CN'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["gapmap", "shrink", "generator", "baselines"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [0] if a.quick else [int(s) for s in a.seeds.split(",")]
    seg_it = ["--iters", "30", "--ch", "8", "--bs", "2"] if a.quick else []
    gen_it = ["--iters", "30", "--base", "16", "--bs", "2"] if a.quick else []
    n_syn = "8" if a.quick else "600"; steps = "5" if a.quick else "50"
    P = lambda f: os.path.join(a.out, f)

    def run(mod, *args, makes=None):
        if makes and os.path.exists(makes):
            print("have", makes, flush=True); return
        cmd = [sys.executable, "-m", "hippo." + mod] + [str(x) for x in args]
        print("\n>>>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    def seg(name, train, *extra):
        for s in seeds:
            run("seg", "--data", a.data, "--out", a.out, "--name", f"{name}_s{s}", "--train", train, "--seed", s, *seg_it, *extra)

    if a.set == "gapmap":
        for k in TR: seg(k, TR[k])
    if a.set == "shrink":
        run("atrophy", "--data", a.data, "--select", TR["dryad"], "--k", 6, "--out", P("shrink_dryad.npz"), makes=P("shrink_dryad.npz"))
        run("atrophy", "--data", a.data, "--select", TR["dryad"], "--k", 6, "--label_only", "--out", P("shrink_dryad_labelonly.npz"), makes=P("shrink_dryad_labelonly.npz"))
        run("atrophy", "--data", a.data, "--select", TR["harpcn"], "--k", 4, "--hi", 0.7, "--out", P("shrink_harpcn.npz"), makes=P("shrink_harpcn.npz"))
        seg("dryad", TR["dryad"]); seg("harpcn", TR["harpcn"])
        seg("dryad_scale", TR["dryad"], "--scale_lo", 0.84)
        seg("dryad_shrink", TR["dryad"], "--extra", P("shrink_dryad.npz"))
        seg("dryad_labelonly", TR["dryad"], "--extra", P("shrink_dryad_labelonly.npz"))
        seg("harpcn_shrink", TR["harpcn"], "--extra", P("shrink_harpcn.npz"))
    if a.set == "generator":
        src = "ds in ('Dryad','CC359')"   # HarP and MSD are never shown to the generator
        run("train_gen", "--stage", "mask", "--data", a.data, "--out", a.out, "--name", "gen_mask_noharp", "--train", src, *gen_it)
        run("train_gen", "--stage", "image", "--data", a.data, "--out", a.out, "--name", "gen_image_noharp", "--train", src, *gen_it)
        run("sample", "--mask_ckpt", P("gen_mask_noharp.pt"), "--image_ckpt", P("gen_image_noharp.pt"), "--n", n_syn, "--steps", steps,
            "--protocol", "Dryad", "--volume", "2200,4200", "--styles", "Dryad", "--out", P("syn_shape.npz"), makes=P("syn_shape.npz"))
        run("sample", "--mask_ckpt", P("gen_mask_noharp.pt"), "--image_ckpt", P("gen_image_noharp.pt"), "--n", n_syn, "--steps", steps,
            "--protocol", "Dryad", "--styles", "Dryad", "--out", P("syn_freeshape.npz"), makes=P("syn_freeshape.npz"))
        run("sample", "--image_ckpt", P("gen_image_noharp.pt"), "--real_masks", TR["dryad"], "--data", a.data, "--n", n_syn, "--steps", steps,
            "--styles", "Dryad", "--out", P("syn_realmask.npz"), makes=P("syn_realmask.npz"))
        seg("dryad", TR["dryad"])
        seg("dryad_gen_shape", TR["dryad"], "--extra", P("syn_shape.npz"))          # full method: small volumes requested
        seg("dryad_gen_freeshape", TR["dryad"], "--extra", P("syn_freeshape.npz"))  # ablation: new shapes, volume not steered
        seg("dryad_gen_realmask", TR["dryad"], "--extra", P("syn_realmask.npz"))    # ablation: no mask stage (real masks)
    if a.set == "baselines":
        src = "ds in ('Dryad','CC359')"
        # 1. deformation-only augmentation in the style of BrainAug (no generative model)
        run("deform", "--data", a.data, "--select", TR["dryad"], "--k", 6, "--out", P("deform_dryad.npz"), makes=P("deform_dryad.npz"))
        run("deform", "--data", a.data, "--select", TR["dryad"], "--k", 6, "--shrink", "0.05,0.6", "--out", P("deform_dryad_shrink.npz"), makes=P("deform_dryad_shrink.npz"))
        seg("dryad", TR["dryad"])
        seg("dryad_deform", TR["dryad"], "--extra", P("deform_dryad.npz"))                # symmetric changes, paper defaults
        seg("dryad_deform_shrink", TR["dryad"], "--extra", P("deform_dryad_shrink.npz"))  # shrinkage only
        # 2. our generator with protocol conditioning switched off (volume is still steered); same image stage as the full method
        run("train_gen", "--stage", "mask", "--data", a.data, "--out", a.out, "--name", "gen_mask_noharp_noproto", "--train", src, "--no_protocol", *gen_it)
        run("train_gen", "--stage", "image", "--data", a.data, "--out", a.out, "--name", "gen_image_noharp", "--train", src, *gen_it)
        run("sample", "--mask_ckpt", P("gen_mask_noharp_noproto.pt"), "--image_ckpt", P("gen_image_noharp.pt"), "--n", n_syn, "--steps", steps,
            "--volume", "2200,4200", "--styles", "Dryad", "--out", P("syn_noproto.npz"), makes=P("syn_noproto.npz"))
        seg("dryad_gen_noproto", TR["dryad"], "--extra", P("syn_noproto.npz"))
    print("\nset", a.set, "finished")


if __name__ == "__main__":
    main()
