#!/bin/bash
# Every prediction behind the post's numbers, charts and videos: one depthbench.run line per run, with
# the options it had, grouped by set. Generated from the folders of the runs the post used.
#
# Lines marked 48 GB ran on a rented RTX A6000 (large_models/README.md): leave them out on a smaller card,
# or the script stops at them. The five models that need environments of their own are not here but in
# large_models/. Score with `python -m depthbench.evaluate --watch --once` while or after these run. A run
# whose predictions or scores exist is skipped, so the script can be stopped and started again. Several
# sets need a lot of disk and GPU time: run the sections you need.
set -euo pipefail

# spring-50: Spring, the first 50 frames of its 37 training scenes: accuracy, edges, stability, metric scale
python -m depthbench.run da3-g frames-8 spring-50
python -m depthbench.run da3-g image spring-50
python -m depthbench.run da3-g video spring-50   # 48 GB
python -m depthbench.run da3-l image spring-50
python -m depthbench.run da3-l video spring-50
python -m depthbench.run da3-metric-l image spring-50 --known-k
python -m depthbench.run da3-mono-l image spring-50
python -m depthbench.run dav2-l image spring-50
python -m depthbench.run dav2-s image spring-50
python -m depthbench.run depthpro image spring-50
python -m depthbench.run distill-any-depth-l image spring-50
python -m depthbench.run dp2-b image spring-50
python -m depthbench.run dp2-b video spring-50
python -m depthbench.run dp2-h image spring-50
python -m depthbench.run dp2-h video spring-50   # 48 GB
python -m depthbench.run dp2-l image spring-50
python -m depthbench.run dp2-l stream spring-50
python -m depthbench.run dp2-l video spring-50
python -m depthbench.run dp2-s image spring-50
python -m depthbench.run dp2-s video spring-50
python -m depthbench.run dpt-large image spring-50
python -m depthbench.run lotus image spring-50
python -m depthbench.run marigold image spring-50
python -m depthbench.run moge2-l image spring-50
python -m depthbench.run moge3-l image spring-50
python -m depthbench.run pi3x frames-16 spring-50
python -m depthbench.run pi3x image spring-50
python -m depthbench.run pi3x video spring-50   # 48 GB
python -m depthbench.run ppd image spring-50
python -m depthbench.run unidepth-v2-l image spring-50
python -m depthbench.run vda-l video spring-50
python -m depthbench.run vggt image spring-50
python -m depthbench.run vggt video spring-50
python -m depthbench.run vggt-omega-416 image spring-50
python -m depthbench.run vggt-omega-416 video spring-50

# spring-sweep: 48 frames of six Spring scenes: frame-count sweeps, order, perturbations, taps, cut attention, refinement steps
python -m depthbench.run da3-l frames-16 spring-sweep
python -m depthbench.run da3-l frames-2 spring-sweep
python -m depthbench.run da3-l frames-32 spring-sweep
python -m depthbench.run da3-l frames-4 spring-sweep
python -m depthbench.run da3-l frames-8 spring-sweep
python -m depthbench.run da3-l image spring-sweep
python -m depthbench.run da3-l video spring-sweep
python -m depthbench.run da3-l video spring-sweep --order reversed
python -m depthbench.run da3-l video spring-sweep --order shuffled
python -m depthbench.run da3-l video spring-sweep --opt drop_tap=0 --tag tap0
python -m depthbench.run da3-l video spring-sweep --opt drop_tap=1 --tag tap1
python -m depthbench.run da3-l video spring-sweep --opt drop_tap=2 --tag tap2
python -m depthbench.run da3-l video spring-sweep --opt drop_tap=3 --tag tap3
python -m depthbench.run da3-mono-l image spring-sweep
python -m depthbench.run da3-mono-l image spring-sweep --perturb blur
python -m depthbench.run da3-mono-l image spring-sweep --perturb crop
python -m depthbench.run da3-mono-l image spring-sweep --perturb dark
python -m depthbench.run da3-mono-l image spring-sweep --perturb gray
python -m depthbench.run da3-mono-l image spring-sweep --perturb hflip
python -m depthbench.run da3-mono-l image spring-sweep --perturb jpeg20
python -m depthbench.run da3-mono-l image spring-sweep --perturb noise
python -m depthbench.run da3-mono-l image spring-sweep --perturb res360
python -m depthbench.run da3-mono-l image spring-sweep --perturb res540
python -m depthbench.run da3-mono-l image spring-sweep --perturb res720
python -m depthbench.run da3-mono-l image spring-sweep --perturb vflip
python -m depthbench.run dav2-l image spring-sweep
python -m depthbench.run dav2-l image spring-sweep --perturb blur
python -m depthbench.run dav2-l image spring-sweep --perturb crop
python -m depthbench.run dav2-l image spring-sweep --perturb dark
python -m depthbench.run dav2-l image spring-sweep --perturb gray
python -m depthbench.run dav2-l image spring-sweep --perturb hflip
python -m depthbench.run dav2-l image spring-sweep --perturb jpeg20
python -m depthbench.run dav2-l image spring-sweep --perturb noise
python -m depthbench.run dav2-l image spring-sweep --perturb res360
python -m depthbench.run dav2-l image spring-sweep --perturb res540
python -m depthbench.run dav2-l image spring-sweep --perturb res720
python -m depthbench.run dav2-l image spring-sweep --perturb vflip
python -m depthbench.run dav2-l image spring-sweep --opt drop_tap=0 --tag tap0
python -m depthbench.run dav2-l image spring-sweep --opt drop_tap=1 --tag tap1
python -m depthbench.run dav2-l image spring-sweep --opt drop_tap=2 --tag tap2
python -m depthbench.run dav2-l image spring-sweep --opt drop_tap=3 --tag tap3
python -m depthbench.run depthpro image spring-sweep
python -m depthbench.run depthpro image spring-sweep --perturb blur
python -m depthbench.run depthpro image spring-sweep --perturb crop
python -m depthbench.run depthpro image spring-sweep --perturb dark
python -m depthbench.run depthpro image spring-sweep --perturb gray
python -m depthbench.run depthpro image spring-sweep --perturb hflip
python -m depthbench.run depthpro image spring-sweep --perturb jpeg20
python -m depthbench.run depthpro image spring-sweep --perturb noise
python -m depthbench.run depthpro image spring-sweep --perturb res360
python -m depthbench.run depthpro image spring-sweep --perturb res540
python -m depthbench.run depthpro image spring-sweep --perturb res720
python -m depthbench.run depthpro image spring-sweep --perturb vflip
python -m depthbench.run dp2-l frames-1 spring-sweep
python -m depthbench.run dp2-l frames-16 spring-sweep
python -m depthbench.run dp2-l frames-2 spring-sweep
python -m depthbench.run dp2-l frames-32 spring-sweep   # 48 GB
python -m depthbench.run dp2-l frames-4 spring-sweep
python -m depthbench.run dp2-l frames-8 spring-sweep
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=1 drop_seed=0 --tag drop100s0
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=0 --tag drop20s0
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=1 --tag drop20s1
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=2 --tag drop20s2
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=0 --tag drop40s0
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=1 --tag drop40s1
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=2 --tag drop40s2
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=0 --tag drop60s0
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=1 --tag drop60s1
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=2 --tag drop60s2
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=0 --tag drop80s0
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=1 --tag drop80s1
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=2 --tag drop80s2
python -m depthbench.run dp2-l image spring-sweep
python -m depthbench.run dp2-l image spring-sweep --perturb blur
python -m depthbench.run dp2-l image spring-sweep --perturb crop
python -m depthbench.run dp2-l image spring-sweep --perturb dark
python -m depthbench.run dp2-l image spring-sweep --perturb gray
python -m depthbench.run dp2-l image spring-sweep --perturb hflip
python -m depthbench.run dp2-l image spring-sweep --perturb jpeg20
python -m depthbench.run dp2-l image spring-sweep --perturb noise
python -m depthbench.run dp2-l image spring-sweep --perturb res360
python -m depthbench.run dp2-l image spring-sweep --perturb res540
python -m depthbench.run dp2-l image spring-sweep --perturb res720
python -m depthbench.run dp2-l image spring-sweep --perturb vflip
python -m depthbench.run dp2-l stream spring-sweep
python -m depthbench.run dp2-l video spring-sweep
python -m depthbench.run dp2-l video spring-sweep --order reversed
python -m depthbench.run dp2-l video spring-sweep --order shuffled
python -m depthbench.run dp2-l video spring-sweep --perturb blur
python -m depthbench.run dp2-l video spring-sweep --perturb crop
python -m depthbench.run dp2-l video spring-sweep --perturb dark
python -m depthbench.run dp2-l video spring-sweep --perturb gray
python -m depthbench.run dp2-l video spring-sweep --perturb hflip
python -m depthbench.run dp2-l video spring-sweep --perturb jpeg20
python -m depthbench.run dp2-l video spring-sweep --perturb noise
python -m depthbench.run dp2-l video spring-sweep --perturb res360
python -m depthbench.run dp2-l video spring-sweep --perturb res540
python -m depthbench.run dp2-l video spring-sweep --perturb res720
python -m depthbench.run dp2-l video spring-sweep --perturb vflip
python -m depthbench.run dp2-l video spring-sweep --opt drop_tap=0 --tag tap0
python -m depthbench.run dp2-l video spring-sweep --opt drop_tap=1 --tag tap1
python -m depthbench.run dp2-l video spring-sweep --opt drop_tap=2 --tag tap2
python -m depthbench.run dp2-l video spring-sweep --opt drop_tap=3 --tag tap3
python -m depthbench.run marigold image spring-sweep
python -m depthbench.run marigold image spring-sweep --opt steps=10 ensemble=1 --tag s10e1
python -m depthbench.run marigold image spring-sweep --opt steps=1 ensemble=1 --tag s1e1
python -m depthbench.run marigold image spring-sweep --opt steps=2 ensemble=1 --tag s2e1
python -m depthbench.run marigold image spring-sweep --opt steps=4 ensemble=1 --tag s4e1
python -m depthbench.run moge2-l image spring-sweep
python -m depthbench.run moge2-l image spring-sweep --perturb blur
python -m depthbench.run moge2-l image spring-sweep --perturb crop
python -m depthbench.run moge2-l image spring-sweep --perturb dark
python -m depthbench.run moge2-l image spring-sweep --perturb gray
python -m depthbench.run moge2-l image spring-sweep --perturb hflip
python -m depthbench.run moge2-l image spring-sweep --perturb jpeg20
python -m depthbench.run moge2-l image spring-sweep --perturb noise
python -m depthbench.run moge2-l image spring-sweep --perturb res360
python -m depthbench.run moge2-l image spring-sweep --perturb res540
python -m depthbench.run moge2-l image spring-sweep --perturb res720
python -m depthbench.run moge2-l image spring-sweep --perturb vflip
python -m depthbench.run moge3-l image spring-sweep --opt steps=0 --tag steps0
python -m depthbench.run moge3-l image spring-sweep --opt steps=1 --tag steps1
python -m depthbench.run moge3-l image spring-sweep --opt steps=2 --tag steps2
python -m depthbench.run moge3-l image spring-sweep --opt steps=3 --tag steps3
python -m depthbench.run unidepth-v2-l image spring-sweep
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb blur
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb crop
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb dark
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb gray
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb hflip
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb jpeg20
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb noise
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb res360
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb res540
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb res720
python -m depthbench.run unidepth-v2-l image spring-sweep --perturb vflip
python -m depthbench.run vda-l video spring-sweep
python -m depthbench.run vda-l video spring-sweep --perturb blur
python -m depthbench.run vda-l video spring-sweep --perturb crop
python -m depthbench.run vda-l video spring-sweep --perturb dark
python -m depthbench.run vda-l video spring-sweep --perturb gray
python -m depthbench.run vda-l video spring-sweep --perturb hflip
python -m depthbench.run vda-l video spring-sweep --perturb jpeg20
python -m depthbench.run vda-l video spring-sweep --perturb noise
python -m depthbench.run vda-l video spring-sweep --perturb res360
python -m depthbench.run vda-l video spring-sweep --perturb res540
python -m depthbench.run vda-l video spring-sweep --perturb res720
python -m depthbench.run vda-l video spring-sweep --perturb vflip
python -m depthbench.run vggt frames-16 spring-sweep
python -m depthbench.run vggt frames-2 spring-sweep
python -m depthbench.run vggt frames-32 spring-sweep
python -m depthbench.run vggt frames-4 spring-sweep
python -m depthbench.run vggt frames-8 spring-sweep
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=1 drop_seed=0 --tag drop100s0
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=0 --tag drop20s0
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=1 --tag drop20s1
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.2 drop_seed=2 --tag drop20s2
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=0 --tag drop40s0
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=1 --tag drop40s1
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=2 --tag drop40s2
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=0 --tag drop60s0
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=1 --tag drop60s1
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.6 drop_seed=2 --tag drop60s2
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=0 --tag drop80s0
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=1 --tag drop80s1
python -m depthbench.run vggt frames-8 spring-sweep --opt drop_cross=0.8 drop_seed=2 --tag drop80s2
python -m depthbench.run vggt image spring-sweep
python -m depthbench.run vggt video spring-sweep
python -m depthbench.run vggt video spring-sweep --order reversed
python -m depthbench.run vggt video spring-sweep --order shuffled
python -m depthbench.run vggt video spring-sweep --perturb blur
python -m depthbench.run vggt video spring-sweep --perturb crop
python -m depthbench.run vggt video spring-sweep --perturb dark
python -m depthbench.run vggt video spring-sweep --perturb gray
python -m depthbench.run vggt video spring-sweep --perturb hflip
python -m depthbench.run vggt video spring-sweep --perturb jpeg20
python -m depthbench.run vggt video spring-sweep --perturb noise
python -m depthbench.run vggt video spring-sweep --perturb res360
python -m depthbench.run vggt video spring-sweep --perturb res540
python -m depthbench.run vggt video spring-sweep --perturb res720
python -m depthbench.run vggt video spring-sweep --perturb vflip
python -m depthbench.run vggt video spring-sweep --opt drop_tap=0 --tag tap0
python -m depthbench.run vggt video spring-sweep --opt drop_tap=1 --tag tap1
python -m depthbench.run vggt video spring-sweep --opt drop_tap=2 --tag tap2
python -m depthbench.run vggt video spring-sweep --opt drop_tap=3 --tag tap3
python -m depthbench.run vggt-omega-416 frames-16 spring-sweep
python -m depthbench.run vggt-omega-416 frames-2 spring-sweep
python -m depthbench.run vggt-omega-416 frames-32 spring-sweep
python -m depthbench.run vggt-omega-416 frames-4 spring-sweep
python -m depthbench.run vggt-omega-416 frames-8 spring-sweep
python -m depthbench.run vggt-omega-416 image spring-sweep
python -m depthbench.run vggt-omega-416 video spring-sweep
python -m depthbench.run vggt-omega-416 video spring-sweep --order reversed
python -m depthbench.run vggt-omega-416 video spring-sweep --order shuffled

# sintel-clean: Sintel, clean pass (the protocol's)
python -m depthbench.run da3-g frames-8 sintel-clean
python -m depthbench.run da3-g image sintel-clean
python -m depthbench.run da3-g video sintel-clean   # 48 GB
python -m depthbench.run da3-l image sintel-clean
python -m depthbench.run da3-l video sintel-clean
python -m depthbench.run da3-metric-l image sintel-clean --known-k
python -m depthbench.run da3-mono-l image sintel-clean
python -m depthbench.run dav2-l image sintel-clean
python -m depthbench.run dav2-s image sintel-clean
python -m depthbench.run depthpro image sintel-clean
python -m depthbench.run distill-any-depth-l image sintel-clean
python -m depthbench.run dp2-b image sintel-clean
python -m depthbench.run dp2-b video sintel-clean
python -m depthbench.run dp2-h image sintel-clean
python -m depthbench.run dp2-h video sintel-clean
python -m depthbench.run dp2-l image sintel-clean
python -m depthbench.run dp2-l stream sintel-clean
python -m depthbench.run dp2-l video sintel-clean
python -m depthbench.run dp2-s image sintel-clean
python -m depthbench.run dp2-s video sintel-clean
python -m depthbench.run dpt-large image sintel-clean
python -m depthbench.run lotus image sintel-clean
python -m depthbench.run marigold image sintel-clean
python -m depthbench.run moge2-l image sintel-clean
python -m depthbench.run moge3-l image sintel-clean
python -m depthbench.run pi3x frames-16 sintel-clean
python -m depthbench.run pi3x image sintel-clean
python -m depthbench.run pi3x video sintel-clean   # 48 GB
python -m depthbench.run ppd image sintel-clean
python -m depthbench.run unidepth-v2-l image sintel-clean
python -m depthbench.run vda-l video sintel-clean
python -m depthbench.run vggt image sintel-clean
python -m depthbench.run vggt video sintel-clean
python -m depthbench.run vggt-omega-416 image sintel-clean
python -m depthbench.run vggt-omega-416 video sintel-clean

# sintel: Sintel, final pass
python -m depthbench.run da3-g frames-8 sintel
python -m depthbench.run da3-g image sintel
python -m depthbench.run da3-l image sintel
python -m depthbench.run da3-l video sintel
python -m depthbench.run da3-metric-l image sintel --known-k
python -m depthbench.run da3-mono-l image sintel
python -m depthbench.run dav2-l image sintel
python -m depthbench.run dav2-s image sintel
python -m depthbench.run depthpro image sintel
python -m depthbench.run distill-any-depth-l image sintel
python -m depthbench.run dp2-b image sintel
python -m depthbench.run dp2-b video sintel
python -m depthbench.run dp2-h image sintel
python -m depthbench.run dp2-h video sintel
python -m depthbench.run dp2-l image sintel
python -m depthbench.run dp2-l stream sintel
python -m depthbench.run dp2-l video sintel
python -m depthbench.run dp2-s image sintel
python -m depthbench.run dp2-s video sintel
python -m depthbench.run dpt-large image sintel
python -m depthbench.run lotus image sintel
python -m depthbench.run marigold image sintel
python -m depthbench.run moge2-l image sintel
python -m depthbench.run moge3-l image sintel
python -m depthbench.run pi3x frames-16 sintel
python -m depthbench.run pi3x image sintel
python -m depthbench.run ppd image sintel
python -m depthbench.run unidepth-v2-l image sintel
python -m depthbench.run vda-l video sintel
python -m depthbench.run vggt image sintel
python -m depthbench.run vggt video sintel
python -m depthbench.run vggt-omega-416 image sintel
python -m depthbench.run vggt-omega-416 video sintel

# flsea-500: FLSea, 500 underwater frames with true depth
python -m depthbench.run da3-l image flsea-500
python -m depthbench.run da3-l image flsea-500 --perturb redstretch
python -m depthbench.run da3-l image flsea-500 --perturb wb
python -m depthbench.run da3-l video flsea-500
python -m depthbench.run da3-metric-l image flsea-500
python -m depthbench.run da3-metric-l image flsea-500 --perturb redstretch
python -m depthbench.run da3-metric-l image flsea-500 --perturb wb
python -m depthbench.run da3-mono-l image flsea-500
python -m depthbench.run da3-mono-l image flsea-500 --perturb redstretch
python -m depthbench.run da3-mono-l image flsea-500 --perturb wb
python -m depthbench.run dav2-l image flsea-500
python -m depthbench.run dav2-l image flsea-500 --perturb redstretch
python -m depthbench.run dav2-l image flsea-500 --perturb wb
python -m depthbench.run depthpro image flsea-500
python -m depthbench.run depthpro image flsea-500 --perturb redstretch
python -m depthbench.run depthpro image flsea-500 --perturb wb
python -m depthbench.run dp2-l image flsea-500
python -m depthbench.run dp2-l image flsea-500 --perturb redstretch
python -m depthbench.run dp2-l image flsea-500 --perturb wb
python -m depthbench.run dp2-l stream flsea-500
python -m depthbench.run dp2-l video flsea-500
python -m depthbench.run marigold image flsea-500
python -m depthbench.run moge2-l image flsea-500
python -m depthbench.run moge2-l image flsea-500 --perturb redstretch
python -m depthbench.run moge2-l image flsea-500 --perturb wb
python -m depthbench.run moge3-l image flsea-500
python -m depthbench.run moge3-l image flsea-500 --perturb redstretch
python -m depthbench.run moge3-l image flsea-500 --perturb wb
python -m depthbench.run unidepth-v2-l image flsea-500
python -m depthbench.run unidepth-v2-l image flsea-500 --perturb redstretch
python -m depthbench.run unidepth-v2-l image flsea-500 --perturb wb
python -m depthbench.run vda-l video flsea-500
python -m depthbench.run vggt image flsea-500
python -m depthbench.run vggt image flsea-500 --perturb redstretch
python -m depthbench.run vggt image flsea-500 --perturb wb
python -m depthbench.run vggt video flsea-500
python -m depthbench.run vggt-omega-416 image flsea-500
python -m depthbench.run vggt-omega-416 image flsea-500 --perturb redstretch
python -m depthbench.run vggt-omega-416 image flsea-500 --perturb wb
python -m depthbench.run vggt-omega-416 video flsea-500

# nyu: the Marigold authors' evaluation archives
python -m depthbench.run da3-l image nyu
python -m depthbench.run da3-metric-l image nyu
python -m depthbench.run da3-metric-l image nyu --known-k
python -m depthbench.run da3-mono-l image nyu
python -m depthbench.run dav2-l image nyu
python -m depthbench.run depthpro image nyu
python -m depthbench.run depthpro image nyu --known-k
python -m depthbench.run dp2-l image nyu
python -m depthbench.run dp2-l image nyu --known-k
python -m depthbench.run moge2-l image nyu
python -m depthbench.run moge2-l image nyu --known-k
python -m depthbench.run unidepth-v2-l image nyu
python -m depthbench.run unidepth-v2-l image nyu --known-k
python -m depthbench.run vggt image nyu
python -m depthbench.run vggt-omega-416 image nyu

python -m depthbench.run da3-l image kitti
python -m depthbench.run da3-metric-l image kitti
python -m depthbench.run da3-metric-l image kitti --known-k
python -m depthbench.run da3-mono-l image kitti
python -m depthbench.run dav2-l image kitti
python -m depthbench.run depthpro image kitti
python -m depthbench.run depthpro image kitti --known-k
python -m depthbench.run dp2-l image kitti
python -m depthbench.run dp2-l image kitti --known-k
python -m depthbench.run moge2-l image kitti
python -m depthbench.run moge2-l image kitti --known-k
python -m depthbench.run unidepth-v2-l image kitti
python -m depthbench.run unidepth-v2-l image kitti --known-k
python -m depthbench.run vggt image kitti
python -m depthbench.run vggt-omega-416 image kitti

python -m depthbench.run da3-l image diode
python -m depthbench.run da3-metric-l image diode
python -m depthbench.run da3-metric-l image diode --known-k
python -m depthbench.run da3-mono-l image diode
python -m depthbench.run dav2-l image diode
python -m depthbench.run depthpro image diode
python -m depthbench.run depthpro image diode --known-k
python -m depthbench.run dp2-l image diode
python -m depthbench.run dp2-l image diode --known-k
python -m depthbench.run moge2-l image diode
python -m depthbench.run moge2-l image diode --known-k
python -m depthbench.run unidepth-v2-l image diode
python -m depthbench.run unidepth-v2-l image diode --known-k
python -m depthbench.run vggt image diode
python -m depthbench.run vggt-omega-416 image diode

python -m depthbench.run da3-l image eth3d
python -m depthbench.run da3-metric-l image eth3d
python -m depthbench.run da3-mono-l image eth3d
python -m depthbench.run dav2-l image eth3d
python -m depthbench.run depthpro image eth3d
python -m depthbench.run dp2-l image eth3d
python -m depthbench.run moge2-l image eth3d
python -m depthbench.run unidepth-v2-l image eth3d
python -m depthbench.run vggt image eth3d
python -m depthbench.run vggt-omega-416 image eth3d

# nyu-lite: 100 images of each archive, for the slow rows
python -m depthbench.run marigold image nyu-lite
python -m depthbench.run moge3-l image nyu-lite
python -m depthbench.run moge3-l image nyu-lite --known-k

python -m depthbench.run marigold image kitti-lite
python -m depthbench.run moge3-l image kitti-lite
python -m depthbench.run moge3-l image kitti-lite --known-k

python -m depthbench.run marigold image diode-lite
python -m depthbench.run moge3-l image diode-lite
python -m depthbench.run moge3-l image diode-lite --known-k

python -m depthbench.run marigold image eth3d-lite
python -m depthbench.run moge3-l image eth3d-lite

# winch: the clip (no true depth): the videos and the agreement between models
python -m depthbench.run da3-g frames-8 winch
python -m depthbench.run da3-g image winch
python -m depthbench.run da3-l image winch
python -m depthbench.run da3-l video winch
python -m depthbench.run da3-l video winch --perturb wb
python -m depthbench.run da3-metric-l image winch
python -m depthbench.run da3-metric-l image winch --perturb wb
python -m depthbench.run da3-mono-l image winch
python -m depthbench.run da3-mono-l image winch --perturb wb
python -m depthbench.run dav2-l image winch
python -m depthbench.run dav2-l image winch --perturb wb
python -m depthbench.run dav2-s image winch
python -m depthbench.run depthpro image winch
python -m depthbench.run depthpro image winch --perturb wb
python -m depthbench.run distill-any-depth-l image winch
python -m depthbench.run dp2-b image winch
python -m depthbench.run dp2-b video winch
python -m depthbench.run dp2-h image winch
python -m depthbench.run dp2-l image winch
python -m depthbench.run dp2-l image winch --perturb wb
python -m depthbench.run dp2-l stream winch
python -m depthbench.run dp2-l video winch
python -m depthbench.run dp2-l video winch --perturb wb
python -m depthbench.run dp2-s image winch
python -m depthbench.run dp2-s video winch
python -m depthbench.run dpt-large image winch
python -m depthbench.run lotus image winch
python -m depthbench.run marigold image winch
python -m depthbench.run moge2-l image winch
python -m depthbench.run moge2-l image winch --perturb wb
python -m depthbench.run moge3-l image winch
python -m depthbench.run moge3-l image winch --perturb wb
python -m depthbench.run pi3x frames-16 winch
python -m depthbench.run pi3x frames-8 winch
python -m depthbench.run pi3x image winch
python -m depthbench.run ppd image winch
python -m depthbench.run unidepth-v2-l image winch
python -m depthbench.run unidepth-v2-l image winch --perturb wb
python -m depthbench.run vda-l video winch
python -m depthbench.run vda-l video winch --perturb wb
python -m depthbench.run vggt image winch
python -m depthbench.run vggt video winch
python -m depthbench.run vggt video winch --perturb wb
python -m depthbench.run vggt-omega frames-32 winch
python -m depthbench.run vggt-omega frames-32 winch --perturb wb
python -m depthbench.run vggt-omega image winch
python -m depthbench.run vggt-omega video winch
python -m depthbench.run vggt-omega video winch --perturb wb

# canyon: 60 FLSea frames with true depth (DEPTH_CLIP=canyon), where three rented-GPU models were scored
python -m depthbench.run da3-g frames-8 canyon
python -m depthbench.run da3-g image canyon
python -m depthbench.run da3-g video canyon   # 48 GB
python -m depthbench.run da3-l image canyon
python -m depthbench.run da3-l video canyon
python -m depthbench.run da3-l video canyon --perturb redstretch
python -m depthbench.run da3-l video canyon --perturb wb
python -m depthbench.run da3-metric-l image canyon
python -m depthbench.run da3-metric-l image canyon --perturb redstretch
python -m depthbench.run da3-metric-l image canyon --perturb wb
python -m depthbench.run da3-mono-l image canyon
python -m depthbench.run da3-mono-l image canyon --perturb redstretch
python -m depthbench.run da3-mono-l image canyon --perturb wb
python -m depthbench.run dav2-l image canyon
python -m depthbench.run dav2-l image canyon --perturb redstretch
python -m depthbench.run dav2-l image canyon --perturb wb
python -m depthbench.run dav2-s image canyon
python -m depthbench.run depthpro image canyon
python -m depthbench.run depthpro image canyon --perturb redstretch
python -m depthbench.run depthpro image canyon --perturb wb
python -m depthbench.run distill-any-depth-l image canyon
python -m depthbench.run dp2-b image canyon
python -m depthbench.run dp2-b video canyon
python -m depthbench.run dp2-h image canyon
python -m depthbench.run dp2-h video canyon
python -m depthbench.run dp2-l image canyon
python -m depthbench.run dp2-l image canyon --perturb redstretch
python -m depthbench.run dp2-l image canyon --perturb wb
python -m depthbench.run dp2-l stream canyon
python -m depthbench.run dp2-l video canyon
python -m depthbench.run dp2-l video canyon --perturb redstretch
python -m depthbench.run dp2-l video canyon --perturb wb
python -m depthbench.run dp2-s image canyon
python -m depthbench.run dp2-s video canyon
python -m depthbench.run dpt-large image canyon
python -m depthbench.run lotus image canyon
python -m depthbench.run marigold image canyon
python -m depthbench.run moge2-l image canyon
python -m depthbench.run moge2-l image canyon --perturb redstretch
python -m depthbench.run moge2-l image canyon --perturb wb
python -m depthbench.run moge3-l image canyon
python -m depthbench.run moge3-l image canyon --perturb redstretch
python -m depthbench.run moge3-l image canyon --perturb wb
python -m depthbench.run pi3x frames-16 canyon
python -m depthbench.run pi3x image canyon
python -m depthbench.run pi3x video canyon   # 48 GB
python -m depthbench.run ppd image canyon
python -m depthbench.run unidepth-v2-l image canyon
python -m depthbench.run unidepth-v2-l image canyon --perturb redstretch
python -m depthbench.run unidepth-v2-l image canyon --perturb wb
python -m depthbench.run vda-l video canyon
python -m depthbench.run vda-l video canyon --perturb redstretch
python -m depthbench.run vda-l video canyon --perturb wb
python -m depthbench.run vggt image canyon
python -m depthbench.run vggt video canyon
python -m depthbench.run vggt video canyon --perturb redstretch
python -m depthbench.run vggt video canyon --perturb wb
python -m depthbench.run vggt-omega image canyon
python -m depthbench.run vggt-omega video canyon
python -m depthbench.run vggt-omega video canyon --perturb redstretch
python -m depthbench.run vggt-omega video canyon --perturb wb
