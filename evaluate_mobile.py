"""
evaluate_mobile.py  -  run the frozen evaluate.py / tune.py on the phone pipeline (mobile_sim)

    python evaluate_mobile.py evaluate --run mobile_C --config configs/mobile.json
    python evaluate_mobile.py evaluate --run mobile_B --config configs/mobile.json --vectors fp32
    python evaluate_mobile.py tune --config configs/mobile.json --write
    python evaluate_mobile.py evaluate --split test --run mobile_E ...      # once, at the very end

evaluate.py and tune.py are not edited: they build "bi.Searcher(cfg)", and this wrapper points
that name at MobileSearcher before calling their main().
"""
import sys

import build_index as bi
from mobile_sim import MobileSearcher


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("evaluate", "tune"):
        raise SystemExit(__doc__)
    tool, args = sys.argv[1], sys.argv[2:]
    vectors = "int8"
    if "--vectors" in args:
        i = args.index("--vectors")
        vectors = args[i + 1]
        del args[i:i + 2]
    bi.Searcher = lambda cfg: MobileSearcher(cfg, vectors=vectors)
    sys.argv = [tool + ".py"] + args
    import evaluate, tune
    (evaluate if tool == "evaluate" else tune).main()


if __name__ == "__main__":
    main()
